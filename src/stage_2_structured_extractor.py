from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import requests
try:
    from src.llm_router import get_route
except ModuleNotFoundError:
    from llm_router import get_route


OUTPUT_FIELDS = [
    "record_id",
    "paper_id",
    "paper_title",
    "doi",
    "linked_chunk_ids",
    "host_material",
    "host_composition",
    "guest_species",
    "guest_role",
    "intercalation_route",
    "synthesis_method",
    "reagents",
    "molar_ratio",
    "pH",
    "temperature",
    "time",
    "solvent",
    "aging_or_hydrothermal_condition",
    "characterization_methods",
    "intercalation_success",
    "intercalation_evidence",
    "basal_spacing_or_d003",
    "guest_loading",
    "performance_data",
    "mechanistic_interpretation",
    "application_context",
    "key_claim",
    "confidence",
    "notes",
]

PREFERRED_SECTION_TYPES = {"methods", "results_discussion", "results", "discussion", "conclusion", "abstract"}
PREFERRED_CHUNK_ROLES = {
    "preparation_evidence",
    "structural_evidence",
    "performance_evidence",
    "mechanistic_evidence",
    "conclusion_evidence",
    "figure_caption",
    "table_caption",
}

GENERIC_HOST_LABELS = {
    "ldh",
    "layered double hydroxide",
    "layered double hydroxides",
    "layered double hydroxide (ldh)",
    "hydrotalcite",
    "hydrotalcite-like compound",
}

DIVALENT_METAL_TOKENS = ["Mg", "Zn", "Ni", "Cu", "Ca", "Co", "Mn"]
TRIVALENT_METAL_TOKENS = ["Al", "Fe", "Cr", "Ga", "Tb", "La"]


def load_chunks(chunks_path: Path) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    with chunks_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def group_chunks_by_paper(chunks: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for chunk in chunks:
        grouped.setdefault(chunk.get("paper_id", ""), []).append(chunk)
    return grouped


def select_full_context_chunks(
    chunks: Sequence[Dict[str, Any]],
    max_input_chars: int = 6500,
    max_chunks: int = 7,
) -> List[Dict[str, Any]]:
    prioritized = sorted(
        list(chunks),
        key=lambda chunk: (
            0 if chunk.get("section_type") in PREFERRED_SECTION_TYPES else 1,
            0 if chunk.get("chunk_role") in PREFERRED_CHUNK_ROLES else 1,
            chunk.get("page_start", 9999),
            chunk.get("chunk_id", ""),
        ),
    )

    selected: List[Dict[str, Any]] = []
    total_chars = 0
    for chunk in prioritized:
        text = str(chunk.get("chunk_text", "")).strip()
        if not text:
            continue
        if len(selected) >= max_chunks:
            break
        addition = len(text) + 220
        if selected and total_chars + addition > max_input_chars:
            break
        selected.append(chunk)
        total_chars += addition

    return selected or prioritized[: min(12, len(prioritized))]


def build_extraction_prompt(
    paper_id: str,
    paper_title: str,
    doi: str,
    chunks: Sequence[Dict[str, Any]],
    extraction_focus: str,
) -> str:
    chunk_blocks: List[str] = []
    for chunk in chunks:
        chunk_blocks.append(
            "\n".join(
                [
                    f"chunk_id: {chunk.get('chunk_id', '')}",
                    f"section_type: {chunk.get('section_type', '')}",
                    f"section_title: {chunk.get('section_title', '')}",
                    f"page_start: {chunk.get('page_start', '')}",
                    f"page_end: {chunk.get('page_end', '')}",
                    f"chunk_role: {chunk.get('chunk_role', '')}",
                    "text:",
                    str(chunk.get("chunk_text", "")).strip(),
                ]
            )
        )

    return (
        "You are extracting high-completeness structured materials evidence from one paper.\n"
        "Your primary goal is to support downstream host-guest precedent matching and prediction.\n"
        "Read the provided paper evidence as one connected evidence chain.\n"
        "Preserve cross-section context across methods, results, discussion, conclusion, and figure/table evidence, but keep the output concise.\n"
        "Return JSON only. Do not use markdown code fences. Do not add explanation before or after the JSON.\n"
        "Return exactly one valid JSON object with this schema:\n"
        "{\n"
        '  "record": {\n'
        '    "host_material": "string",\n'
        '    "host_composition": "string",\n'
        '    "guest_species": ["string"],\n'
        '    "guest_role": "string",\n'
        '    "intercalation_route": "string",\n'
        '    "synthesis_method": "string",\n'
        '    "reagents": ["string"],\n'
        '    "molar_ratio": "string",\n'
        '    "pH": "string",\n'
        '    "temperature": "string",\n'
        '    "time": "string",\n'
        '    "solvent": "string",\n'
        '    "aging_or_hydrothermal_condition": "string",\n'
        '    "characterization_methods": ["string"],\n'
        '    "intercalation_success": "success|failure|unclear",\n'
        '    "intercalation_evidence": "string",\n'
        '    "basal_spacing_or_d003": "string",\n'
        '    "guest_loading": "string",\n'
        '    "performance_data": "string",\n'
        '    "mechanistic_interpretation": "string",\n'
        '    "application_context": "string",\n'
        '    "key_claim": "string",\n'
        '    "confidence": 0.0,\n'
        '    "notes": "string",\n'
        '    "linked_chunk_ids": ["CHUNK_00001"]\n'
        "  }\n"
        "}\n\n"
        "Rules:\n"
        "- Build one stable paper-level record.\n"
        "- Prioritize information needed for host-guest prediction over application storytelling.\n"
        "- host_material must be the most specific experimental host label actually used for the intercalation case whenever the evidence provides it.\n"
        "- Do not leave host_material as generic LDH or layered double hydroxide if a specific composition such as ZnAl-LDH, MgAl-LDH, NiFe-LDH, Zn/Al-LDH, Mg/Al hydrotalcite, or nitrate-form LDH appears anywhere in the evidence.\n"
        "- host_composition should be the most specific compact composition string you can recover from the evidence, preferably a normalized form such as ZnAl-LDH, MgAl-LDH, NiFe-LDH, or CaAl-LDH.\n"
        "- If the paper contains multiple hosts or routes, choose the dominant experimental host-guest intercalation case and state the ambiguity briefly in notes instead of collapsing the host to a generic label.\n"
        "- Prefer experimental host composition, route, interlayer anion state, basal spacing change, and structural proof over application context.\n"
        "- Use the provided cross-section context as one connected evidence chain.\n"
        "- guest_species, reagents, and characterization_methods must be arrays.\n"
        "- linked_chunk_ids must list the chunk IDs that support the most important extracted claims.\n"
        "- Include 2 to 6 chunk IDs when possible.\n"
        "- If a field is missing from the evidence, use an empty string or empty array.\n"
        "- Do not invent values.\n"
        "- Avoid line breaks inside JSON string values whenever possible.\n"
        "- Keep string values short and plain.\n"
        "- Prefer exact numeric values over vague summaries whenever the evidence includes numbers.\n"
        "- intercalation_success must be success, failure, or unclear.\n"
        "- Use intercalation_evidence to summarize the key evidence chain in one concise field.\n"
        "- Use basal_spacing_or_d003 for the most important direct structural evidence such as d003 shift, basal spacing expansion, or final gallery spacing.\n"
        "- Use synthesis_method and intercalation_route to capture the route that actually generated the intercalated host, not only a broad application workflow.\n"
        "- Use performance_data to capture the most important quantitative result sentence or compact multi-value summary.\n"
        "- Use mechanistic_interpretation only when it directly helps explain intercalation behavior, arrangement, or route choice.\n"
        "- application_context is lower priority; leave it empty rather than sacrificing host, guest, route, or evidence completeness.\n"
        "- confidence must be between 0.30 and 0.95.\n"
        f"- Additional extraction focus from the user: {extraction_focus}\n\n"
        f"paper_id: {paper_id}\n"
        f"title: {paper_title}\n"
        f"doi: {doi}\n\n"
        "Connected paper evidence:\n"
        + "\n\n---\n\n".join(chunk_blocks)
    )


def build_retry_prompt(
    paper_id: str,
    paper_title: str,
    doi: str,
    chunks: Sequence[Dict[str, Any]],
    extraction_focus: str,
) -> str:
    chunk_blocks: List[str] = []
    for chunk in chunks:
        chunk_blocks.append(
            "\n".join(
                [
                    f"chunk_id: {chunk.get('chunk_id', '')}",
                    f"section_type: {chunk.get('section_type', '')}",
                    "text:",
                    str(chunk.get("chunk_text", "")).strip(),
                ]
            )
        )

    return (
        "Return one valid JSON object only.\n"
        "No markdown. No explanation. No comments. No code fence.\n"
        "Use this exact shape:\n"
        '{"record":{"host_material":"","host_composition":"","guest_species":[],"guest_role":"","intercalation_route":"","synthesis_method":"","reagents":[],"molar_ratio":"","pH":"","temperature":"","time":"","solvent":"","aging_or_hydrothermal_condition":"","characterization_methods":[],"intercalation_success":"unclear","intercalation_evidence":"","basal_spacing_or_d003":"","guest_loading":"","performance_data":"","mechanistic_interpretation":"","application_context":"","key_claim":"","confidence":0.5,"notes":"","linked_chunk_ids":[]}}\n'
        "Rules:\n"
        "- host_material must be specific, not generic, whenever the evidence gives a composition.\n"
        "- host_composition should contain the compact host composition if present anywhere in the evidence.\n"
        "- Prefer host, guest, route, direct intercalation evidence, and d-spacing evidence over application context.\n"
        "- linked_chunk_ids must be an array of chunk ids.\n"
        "- Arrays must stay arrays.\n"
        "- Missing values must be empty string or empty array.\n"
        "- confidence must be a number.\n"
        "- intercalation_success must be success, failure, or unclear.\n"
        f"- Additional extraction focus: {extraction_focus}\n"
        f"paper_id: {paper_id}\n"
        f"title: {paper_title}\n"
        f"doi: {doi}\n\n"
        "Evidence:\n"
        + "\n\n---\n\n".join(chunk_blocks)
    )


def request_ollama_raw_text(
    prompt: str,
    model: str,
    base_url: str,
    timeout_seconds: int,
) -> str:
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "prompt": prompt,
        "options": {
            "temperature": 0,
            "num_predict": 700,
        },
    }
    response = requests.post(
        f"{base_url.rstrip('/')}/api/generate",
        json=payload,
        timeout=(10, timeout_seconds),
    )
    response.raise_for_status()
    body = response.json()
    if "response" not in body:
        raise ValueError("Ollama response does not contain a response field.")
    return str(body["response"])


def request_ollama_json(
    prompt: str,
    model: str,
    base_url: str,
    timeout_seconds: int,
) -> Dict[str, Any]:
    raw_text = request_ollama_raw_text(
        prompt=prompt,
        model=model,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
    )
    cleaned = clean_json_response_text(raw_text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        repaired = try_repair_json_text(cleaned)
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            raise ValueError(f"json_parse_failed: {exc}") from exc


def clean_json_response_text(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"<think>.*?</think>", " ", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def extract_first_json_object(text: str) -> str:
    start = text.find("{")
    if start == -1:
        return text

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return text[start:]


def try_repair_json_text(text: str) -> str:
    repaired = text.strip()
    repaired = repaired.replace("\r\n", "\n").replace("\r", "\n")
    repaired = repaired.replace("\t", " ")
    repaired = extract_first_json_object(repaired)
    repaired = (
        repaired.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )
    repaired = repaired.replace("\n", " ")
    repaired = repaired.replace("\\_", "_")
    repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
    repaired = " ".join(repaired.split())
    return repaired


def extract_with_retry(
    paper_id: str,
    paper_title: str,
    doi: str,
    paper_chunks: Sequence[Dict[str, Any]],
    extraction_focus: str,
    model: str,
    base_url: str,
    timeout_seconds: int,
    max_input_chars: int,
    max_chunks: int,
) -> tuple[list[Dict[str, Any]], int]:
    selected_chunks = select_full_context_chunks(
        paper_chunks,
        max_input_chars=max_input_chars,
        max_chunks=max_chunks,
    )
    prompts = [
        build_extraction_prompt(
            paper_id=paper_id,
            paper_title=paper_title,
            doi=doi,
            chunks=selected_chunks,
            extraction_focus=extraction_focus,
        ),
        build_retry_prompt(
            paper_id=paper_id,
            paper_title=paper_title,
            doi=doi,
            chunks=selected_chunks,
            extraction_focus=extraction_focus,
        ),
    ]

    last_error: Exception | None = None
    for prompt in prompts:
        try:
            response_json = request_ollama_json(
                prompt=prompt,
                model=model,
                base_url=base_url,
                timeout_seconds=timeout_seconds,
            )
            raw_record = response_json.get("record", {})
            if not isinstance(raw_record, dict):
                raise ValueError("response.record is not an object")
            normalized_records = normalize_records(paper_id, paper_title, doi, [raw_record])
            return normalized_records, len(selected_chunks)
        except Exception as exc:
            last_error = exc

    if last_error is None:
        raise ValueError("extraction_failed_without_error")
    raise last_error


def looks_generic_host_label(value: Any) -> bool:
    normalized = stringify(value).strip().lower()
    return normalized in GENERIC_HOST_LABELS


def derive_host_composition(*values: Any) -> str:
    search_text = " ".join(stringify(value) for value in values if stringify(value))
    compact = re.sub(r"[^A-Za-z0-9]+", "", search_text)

    for divalent in DIVALENT_METAL_TOKENS:
        for trivalent in TRIVALENT_METAL_TOKENS:
            if re.search(rf"{divalent}\d*{trivalent}", compact, re.IGNORECASE):
                return f"{divalent}{trivalent}-LDH"

    lowered = search_text.lower()
    explicit_patterns = [
        (r"\bmg\s*[/\-]?\s*al\b", "MgAl-LDH"),
        (r"\bzn\s*[/\-]?\s*al\b", "ZnAl-LDH"),
        (r"\bni\s*[/\-]?\s*fe\b", "NiFe-LDH"),
        (r"\bni\s*[/\-]?\s*al\b", "NiAl-LDH"),
        (r"\bca\s*[/\-]?\s*al\b", "CaAl-LDH"),
        (r"\bcu\s*[/\-]?\s*cr\b", "CuCr-LDH"),
        (r"\bco\s*[/\-]?\s*al\b", "CoAl-LDH"),
        (r"\bmg\s*[/\-]?\s*fe\b", "MgFe-LDH"),
    ]
    for pattern, label in explicit_patterns:
        if re.search(pattern, lowered, re.IGNORECASE):
            return label
    return ""


def repair_host_fields(record: Dict[str, Any]) -> Dict[str, Any]:
    repaired = dict(record)
    host_material = stringify(repaired.get("host_material"))
    host_composition = stringify(repaired.get("host_composition"))
    route_text = stringify(repaired.get("intercalation_route"))
    evidence_text = stringify(repaired.get("intercalation_evidence"))
    key_claim = stringify(repaired.get("key_claim"))
    notes = stringify(repaired.get("notes"))

    derived_composition = derive_host_composition(
        host_composition,
        host_material,
        route_text,
        evidence_text,
        key_claim,
        notes,
    )
    if not host_composition and derived_composition:
        repaired["host_composition"] = derived_composition
        host_composition = derived_composition

    if looks_generic_host_label(host_material) and host_composition:
        repaired["host_material"] = host_composition
        note = "host_material_repaired_from_specific_host_composition"
        repaired["notes"] = f"{notes}; {note}".strip("; ").strip()
        host_material = host_composition

    if not host_material and host_composition:
        repaired["host_material"] = host_composition

    return repaired


def normalize_records(
    paper_id: str,
    paper_title: str,
    doi: str,
    raw_records: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for index, record in enumerate(raw_records, start=1):
        repaired_record = repair_host_fields(record)
        linked_chunk_ids = [
            chunk_id
            for chunk_id in ensure_list(repaired_record.get("linked_chunk_ids"))
            if chunk_id.startswith("CHUNK_")
        ]
        normalized.append(
            {
                "record_id": f"{paper_id}_REC_{index:02d}",
                "paper_id": paper_id,
                "paper_title": paper_title,
                "doi": doi,
                "linked_chunk_ids": linked_chunk_ids,
                "host_material": stringify(repaired_record.get("host_material")),
                "host_composition": stringify(repaired_record.get("host_composition")),
                "guest_species": ensure_list(repaired_record.get("guest_species")),
                "guest_role": stringify(repaired_record.get("guest_role")),
                "intercalation_route": stringify(repaired_record.get("intercalation_route")),
                "synthesis_method": stringify(repaired_record.get("synthesis_method")),
                "reagents": ensure_list(repaired_record.get("reagents")),
                "molar_ratio": stringify(repaired_record.get("molar_ratio")),
                "pH": stringify(repaired_record.get("pH")),
                "temperature": stringify(repaired_record.get("temperature")),
                "time": stringify(repaired_record.get("time")),
                "solvent": stringify(repaired_record.get("solvent")),
                "aging_or_hydrothermal_condition": stringify(repaired_record.get("aging_or_hydrothermal_condition")),
                "characterization_methods": ensure_list(repaired_record.get("characterization_methods")),
                "intercalation_success": normalize_intercalation_success(repaired_record.get("intercalation_success")),
                "intercalation_evidence": stringify(repaired_record.get("intercalation_evidence")),
                "basal_spacing_or_d003": stringify(repaired_record.get("basal_spacing_or_d003")),
                "guest_loading": stringify(repaired_record.get("guest_loading")),
                "performance_data": stringify(repaired_record.get("performance_data")),
                "mechanistic_interpretation": stringify(repaired_record.get("mechanistic_interpretation")),
                "application_context": stringify(repaired_record.get("application_context")),
                "key_claim": stringify(repaired_record.get("key_claim")),
                "confidence": normalize_confidence(repaired_record.get("confidence")),
                "notes": stringify(repaired_record.get("notes")),
            }
        )
    return normalized


def record_has_substance(record: Dict[str, Any]) -> bool:
    fields = [
        "host_material",
        "host_composition",
        "guest_species",
        "intercalation_evidence",
        "performance_data",
        "key_claim",
    ]
    for field in fields:
        value = record.get(field)
        if isinstance(value, list) and value:
            return True
        if stringify(value):
            return True
    return False


def fallback_minimal_record(
    paper_id: str,
    paper_title: str,
    doi: str,
    paper_chunks: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    linked_chunk_ids = [
        chunk.get("chunk_id", "")
        for chunk in paper_chunks[:3]
        if chunk.get("chunk_id")
    ]
    key_text = " ".join(str(chunk.get("chunk_text", "")).strip() for chunk in paper_chunks[:3])
    return {
        "record_id": f"{paper_id}_REC_01",
        "paper_id": paper_id,
        "paper_title": paper_title,
        "doi": doi,
        "linked_chunk_ids": linked_chunk_ids,
        "host_material": "",
        "host_composition": "",
        "guest_species": [],
        "guest_role": "",
        "intercalation_route": "",
        "synthesis_method": "",
        "reagents": [],
        "molar_ratio": "",
        "pH": "",
        "temperature": "",
        "time": "",
        "solvent": "",
        "aging_or_hydrothermal_condition": "",
        "characterization_methods": [],
        "intercalation_success": "unclear",
        "intercalation_evidence": key_text[:500].strip(),
        "basal_spacing_or_d003": "",
        "guest_loading": "",
        "performance_data": "",
        "mechanistic_interpretation": "",
        "application_context": "",
        "key_claim": "partial_extraction_only",
        "confidence": 0.3,
        "notes": "fallback_record_due_to_json_parse_failure",
    }


def ensure_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [stringify(item) for item in value if stringify(item)]
    text = stringify(value)
    return [text] if text else []


def stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def normalize_intercalation_success(value: Any) -> str:
    normalized = stringify(value).lower()
    if normalized in {"success", "successful", "yes", "true"}:
        return "success"
    if normalized in {"failure", "failed", "no", "false"}:
        return "failure"
    return "unclear"


def normalize_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.5
    return max(0.0, min(1.0, confidence))


def write_jsonl(records: Iterable[Dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return output_path


def write_csv(records: Sequence[Dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        for record in records:
            row = dict(record)
            row["linked_chunk_ids"] = "; ".join(row.get("linked_chunk_ids", []))
            row["guest_species"] = "; ".join(row.get("guest_species", []))
            row["reagents"] = "; ".join(row.get("reagents", []))
            row["characterization_methods"] = "; ".join(row.get("characterization_methods", []))
            writer.writerow({field: row.get(field, "") for field in OUTPUT_FIELDS})
    return output_path


def write_report(rows: Sequence[Dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "paper_id",
        "paper_title",
        "status",
        "selected_chunk_count",
        "record_count",
        "message",
    ]
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def main() -> int:
    default_route = get_route("stage2_structured_extraction")

    parser = argparse.ArgumentParser(description="Extract one high-completeness structured paper record from Stage 2 evidence chunks.")
    parser.add_argument(
        "--chunks",
        default="outputs/stage_2/extracted/evidence_chunks.jsonl",
        help="Path to evidence chunks JSONL.",
    )
    parser.add_argument(
        "--jsonl-output",
        default="outputs/stage_2/extracted/structured_experiments.jsonl",
        help="Output JSONL path for structured records.",
    )
    parser.add_argument(
        "--csv-output",
        default="outputs/stage_2/extracted/materials_extracted_table.csv",
        help="Output CSV path for structured records.",
    )
    parser.add_argument(
        "--report-output",
        default="outputs/stage_2/extracted/extraction_report.csv",
        help="Output CSV path for extraction report.",
    )
    parser.add_argument("--model", default=default_route.model, help="Ollama model name.")
    parser.add_argument("--base-url", default=default_route.base_url, help="Ollama base URL.")
    parser.add_argument("--timeout-seconds", type=int, default=default_route.timeout_seconds, help="Read timeout for Ollama requests.")
    parser.add_argument("--max-input-chars", type=int, default=6500, help="Max evidence chars per paper.")
    parser.add_argument("--max-chunks", type=int, default=7, help="Max evidence chunks per paper.")
    parser.add_argument("--max-papers", type=int, default=0, help="Optional limit for test runs. 0 means all papers.")
    parser.add_argument(
        "--focus",
        default=(
            "Prioritize Stage 4 prediction readiness. Extract the most specific host composition actually used in the intercalation experiment, "
            "guest identity, route, synthesis conditions, interlayer anion state if available, direct structural proof of intercalation, "
            "basal spacing or d003 evidence, and only the mechanistic interpretation that helps explain intercalation behavior."
        ),
        help="Additional extraction focus for the LLM prompt.",
    )
    args = parser.parse_args()

    all_chunks = load_chunks(Path(args.chunks))
    grouped = group_chunks_by_paper(all_chunks)

    paper_ids = sorted(grouped)
    if args.max_papers and args.max_papers > 0:
        paper_ids = paper_ids[: args.max_papers]

    all_records: List[Dict[str, Any]] = []
    report_rows: List[Dict[str, Any]] = []

    for paper_id in paper_ids:
        paper_chunks = grouped[paper_id]
        paper_title = stringify(paper_chunks[0].get("paper_title")) if paper_chunks else ""
        doi = stringify(paper_chunks[0].get("doi")) if paper_chunks else ""

        try:
            normalized_records, selected_chunk_count = extract_with_retry(
                paper_id=paper_id,
                paper_title=paper_title,
                doi=doi,
                paper_chunks=paper_chunks,
                extraction_focus=args.focus,
                model=args.model,
                base_url=args.base_url,
                timeout_seconds=args.timeout_seconds,
                max_input_chars=args.max_input_chars,
                max_chunks=args.max_chunks,
            )
            normalized_records = [record for record in normalized_records if record_has_substance(record)]
            if not normalized_records:
                raise ValueError("empty_or_low_information_record")
            all_records.extend(normalized_records)
            report_rows.append(
                {
                    "paper_id": paper_id,
                    "paper_title": paper_title,
                    "status": "success",
                    "selected_chunk_count": selected_chunk_count,
                    "record_count": len(normalized_records),
                    "message": "",
                }
            )
            print(f"Extracted {len(normalized_records)} structured records for {paper_id}")
        except Exception as exc:
            fallback_chunks = select_full_context_chunks(
                paper_chunks,
                max_input_chars=args.max_input_chars,
                max_chunks=args.max_chunks,
            )
            fallback_record = fallback_minimal_record(
                paper_id=paper_id,
                paper_title=paper_title,
                doi=doi,
                paper_chunks=fallback_chunks,
            )
            all_records.append(fallback_record)
            report_rows.append(
                {
                    "paper_id": paper_id,
                    "paper_title": paper_title,
                    "status": "partial",
                    "selected_chunk_count": len(fallback_chunks),
                    "record_count": 1,
                    "message": str(exc),
                }
            )
            print(f"Partial extraction saved for {paper_id}: {exc}")

    jsonl_path = write_jsonl(all_records, Path(args.jsonl_output))
    csv_path = write_csv(all_records, Path(args.csv_output))
    report_path = write_report(report_rows, Path(args.report_output))

    print(f"Saved structured records JSONL to: {jsonl_path}")
    print(f"Saved structured records CSV to: {csv_path}")
    print(f"Saved extraction report to: {report_path}")
    print(f"Total extracted records: {len(all_records)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
