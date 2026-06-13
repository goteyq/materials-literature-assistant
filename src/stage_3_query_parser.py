from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List


INTENT_PATTERNS: Dict[str, List[str]] = {
    "compare": [r"\bcompare\b", r"\bdifference\b", r"\bversus\b", r"\bvs\b", r"对比", r"区别", r"比较"],
    "list": [r"\bwhich\b", r"\bwhat\b", r"\blist\b", r"\bshow me\b", r"哪些", r"列出", r"有什么", r"哪几篇"],
    "summary": [r"\bsummary\b", r"\bsummarize\b", r"\boverview\b", r"总结", r"概述", r"归纳"],
}

HOST_PATTERNS = [
    (r"\bznal\s*ldh\b", "znal ldh"),
    (r"\bmgal\s*ldh\b", "mgal ldh"),
    (r"\bnial\s*ldh\b", "nial ldh"),
    (r"\bnife\s*ldh\b", "nife ldh"),
    (r"\bznal\b", "znal"),
    (r"\bmgal\b", "mgal"),
    (r"\bnial\b", "nial"),
    (r"\bnife\b", "nife"),
    (r"hydrotalcite", "hydrotalcite"),
    (r"\bldh\b", "ldh"),
]

FIELD_HINTS: Dict[str, List[str]] = {
    "host_material": ["ldh", "hydrotalcite", "host", "主体", "层状双氢氧化物", "宿主"],
    "guest_species": ["guest", "intercalant", "organic", "dye", "drug", "acid", "molecule", "客体", "有机物", "插层分子", "插层客体"],
    "synthesis_method": [
        "synthesis", "prepare", "preparation", "route", "method", "coprecipitation", "ion exchange",
        "reconstruction", "hydrothermal", "合成", "制备", "路线", "方法", "实验条件", "条件", "离子交换", "共沉淀", "重构",
    ],
    "intercalation_evidence": [
        "proof", "evidence", "successful", "success", "intercalation", "confirm", "confirmed",
        "证明", "证据", "是否成功", "插层成功", "成功",
    ],
    "basal_spacing_or_d003": [
        "basal spacing", "d003", "interlayer spacing", "gallery height", "xrd",
        "层间距", "基面间距", "晶面间距", "层板间距",
    ],
    "characterization_methods": [
        "characterization", "ftir", "xrd", "xps", "tem", "sem", "raman", "tga",
        "表征", "谱图", "测试方法", "表征方法",
    ],
    "performance_data": [
        "performance", "adsorption", "release", "capacity", "uptake", "overpotential", "stability",
        "性能", "吸附", "释放", "容量", "稳定性", "电化学",
    ],
    "mechanistic_interpretation": [
        "mechanism", "arrangement", "orientation", "packing", "interpretation", "interlayer arrangement",
        "机理", "排布", "取向", "层间排布", "构型", "解释",
    ],
}

FIELD_TO_EVIDENCE_ROLE = {
    "synthesis_method": "preparation_evidence",
    "intercalation_evidence": "structural_evidence",
    "basal_spacing_or_d003": "structural_evidence",
    "characterization_methods": "structural_evidence",
    "performance_data": "performance_evidence",
    "mechanistic_interpretation": "mechanistic_evidence",
}


@dataclass
class Stage3Query:
    raw_query: str
    normalized_query: str
    corrected_query: str
    intent: str
    answer_strategy: str = "evidence_grounded"
    target_hosts: List[str] = field(default_factory=list)
    target_fields: List[str] = field(default_factory=list)
    keyword_terms: List[str] = field(default_factory=list)
    evidence_priority: List[str] = field(default_factory=list)
    top_k_papers: int = 5
    top_k_chunks: int = 12


COMMON_QUERY_REPLACEMENTS = {
    "h20": "h2o",
    "interclated": "intercalated",
    "interclate": "intercalate",
    "interclation": "intercalation",
    "znal": "znal",
    "mgal": "mgal",
    "nial": "nial",
    "ldhs": "ldh",
}


def normalize_query(text: str) -> str:
    lowered = text.strip().lower()
    for wrong, right in COMMON_QUERY_REPLACEMENTS.items():
        lowered = re.sub(rf"\b{re.escape(wrong)}\b", right, lowered)
    lowered = re.sub(r"\s+", " ", lowered)
    return lowered


def build_corrected_query_text(user_query: str, normalized_query: str) -> str:
    host_rewrites = {
        "znal ldh": "ZnAl-LDH",
        "mgal ldh": "MgAl-LDH",
        "nial ldh": "NiAl-LDH",
        "nife ldh": "NiFe-LDH",
        "caal ldh": "CaAl-LDH",
        "ldh": "LDH",
        "h2o": "H2O",
    }
    corrected = normalized_query
    for wrong, right in host_rewrites.items():
        corrected = re.sub(rf"\b{re.escape(wrong)}\b", right, corrected, flags=re.IGNORECASE)
    if corrected.endswith("?") or corrected.endswith("？"):
        return corrected
    if user_query.strip().endswith(("?", "？")):
        return corrected + "?"
    return corrected


def detect_intent(normalized_query: str) -> str:
    for intent, patterns in INTENT_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, normalized_query, re.IGNORECASE):
                return intent
    return "summary"


def detect_answer_strategy(normalized_query: str) -> str:
    evidence_first_markers = [
        "according to the literature",
        "from the papers",
        "in the papers",
        "what do the papers say",
        "based on the literature",
        "from the dataset",
        "from the evidence",
        "which paper",
        "which papers",
        "doi",
        "citation",
        "characterization",
        "characterisation",
        "xrd",
        "ftir",
        "experimental condition",
        "experimental conditions",
        "synthesis method",
        "preparation route",
        "what methods are used",
        "commonly used to confirm",
    ]
    general_explanation_markers = [
        "what is ",
        "why ",
        "how does ",
        "how do ",
        "can ",
        "could ",
        "is it possible",
        "does ",
        "explain ",
        "difference between",
        "meaning of",
    ]
    if any(marker in normalized_query for marker in evidence_first_markers):
        return "evidence_grounded"
    if any(marker in normalized_query for marker in general_explanation_markers):
        return "hybrid_general_with_rag"
    return "hybrid_general_with_rag"


def detect_hosts(normalized_query: str) -> List[str]:
    matched: List[str] = []
    for pattern, label in HOST_PATTERNS:
        if re.search(pattern, normalized_query, re.IGNORECASE):
            matched.append(label)

    specific_hosts = [host for host in matched if host != "ldh"]
    if specific_hosts and "ldh" in matched:
        matched = specific_hosts + ["ldh"]
    return dedupe_preserve_order(matched)


def detect_target_fields(normalized_query: str) -> List[str]:
    matched: List[str] = []
    for field_name, hints in FIELD_HINTS.items():
        if any(hint in normalized_query for hint in hints):
            matched.append(field_name)

    if "表征" in normalized_query and "intercalation_evidence" not in matched:
        matched.append("intercalation_evidence")
    if "实验条件" in normalized_query or "条件" in normalized_query:
        if "synthesis_method" not in matched:
            matched.append("synthesis_method")
    if "层间排布" in normalized_query or "排布" in normalized_query:
        if "mechanistic_interpretation" not in matched:
            matched.append("mechanistic_interpretation")

    if not matched:
        matched = [
            "host_material",
            "guest_species",
            "synthesis_method",
            "intercalation_evidence",
            "performance_data",
            "mechanistic_interpretation",
        ]
    return dedupe_preserve_order(matched)


def extract_ascii_terms(normalized_query: str) -> List[str]:
    return dedupe_preserve_order(
        token
        for token in re.findall(r"[a-z0-9][a-z0-9\-\+\.]{1,}", normalized_query)
        if token not in {"what", "which", "show", "summary", "compare"}
    )


def extract_chinese_focus_terms(normalized_query: str) -> List[str]:
    known_terms = [
        "层间排布",
        "实验条件",
        "合成路线",
        "合成方法",
        "插层成功",
        "证明成功",
        "表征方法",
        "表征",
        "层间距",
        "基面间距",
        "机理",
        "性能",
        "客体",
        "有机物",
    ]
    return [term for term in known_terms if term in normalized_query]


def build_keyword_terms(normalized_query: str, target_hosts: List[str], target_fields: List[str]) -> List[str]:
    terms: List[str] = []
    terms.extend(target_hosts)
    terms.extend(extract_ascii_terms(normalized_query))
    terms.extend(extract_chinese_focus_terms(normalized_query))

    for field_name in target_fields:
        if field_name not in terms:
            terms.append(field_name)
        if field_name == "host_material":
            continue
        for hint in FIELD_HINTS.get(field_name, [])[:3]:
            if hint not in terms:
                terms.append(hint)

    return dedupe_preserve_order(terms)


def build_evidence_priority(target_fields: List[str]) -> List[str]:
    priority: List[str] = []
    for field_name in target_fields:
        role = FIELD_TO_EVIDENCE_ROLE.get(field_name)
        if role and role not in priority:
            priority.append(role)

    if not priority:
        priority = [
            "structural_evidence",
            "preparation_evidence",
            "performance_evidence",
            "mechanistic_evidence",
        ]
    return priority


def dedupe_preserve_order(values: List[str]) -> List[str]:
    seen = set()
    output: List[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def parse_stage3_query(user_query: str) -> Stage3Query:
    normalized_query = normalize_query(user_query)
    corrected_query = build_corrected_query_text(user_query, normalized_query)
    intent = detect_intent(normalized_query)
    answer_strategy = detect_answer_strategy(normalized_query)
    target_hosts = detect_hosts(normalized_query)
    target_fields = detect_target_fields(normalized_query)
    keyword_terms = build_keyword_terms(normalized_query, target_hosts, target_fields)
    evidence_priority = build_evidence_priority(target_fields)

    return Stage3Query(
        raw_query=user_query,
        normalized_query=normalized_query,
        corrected_query=corrected_query,
        intent=intent,
        answer_strategy=answer_strategy,
        target_hosts=target_hosts,
        target_fields=target_fields,
        keyword_terms=keyword_terms,
        evidence_priority=evidence_priority,
    )


def resolve_query_text(query: str, query_file: str) -> str:
    if query_file:
        return Path(query_file).read_text(encoding="utf-8").lstrip("\ufeff").strip()
    return query.lstrip("\ufeff")


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse a natural-language Stage 3 question into a structured retrieval request.")
    parser.add_argument("--query", default="", help="User question for Stage 3.")
    parser.add_argument("--query-file", default="", help="Optional UTF-8 text file containing the user question.")
    args = parser.parse_args()

    user_query = resolve_query_text(args.query, args.query_file)
    if not user_query:
        raise ValueError("A non-empty query or query-file is required.")

    parsed = parse_stage3_query(user_query)
    print(json.dumps(asdict(parsed), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
