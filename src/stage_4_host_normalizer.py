from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

try:
    from src.text_cleaning import clean_text_for_display
except ModuleNotFoundError:
    from text_cleaning import clean_text_for_display


DEFAULT_INPUT_PATH = "outputs/stage_4/stage_4_candidate_records.jsonl"
DEFAULT_OUTPUT_PATH = "outputs/stage_4/stage_4_host_normalized_records.jsonl"
DEFAULT_REPORT_PATH = "outputs/stage_4/stage_4_host_normalizer_report.json"


DIVALENT_METALS = {"Mg", "Zn", "Ni", "Cu", "Ca", "Co", "Mn"}
TRIVALENT_METALS = {"Al", "Fe", "Cr", "Ga", "Tb", "La"}
INTERLAYER_ANION_PATTERNS = [
    (r"\bno3\b|nitrate", "NO3-"),
    (r"\bcl\b|chloride", "Cl-"),
    (r"\bco3\b|carbonate", "CO3^2-"),
    (r"\bso4\b|sulfate|sulphate", "SO4^2-"),
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return clean_text_for_display(str(value)).strip()


def normalize_for_search(*values: Any) -> str:
    text = " ".join(clean_text(value) for value in values if clean_text(value))
    text = text.replace("−", "-").replace("–", "-").replace("—", "-")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def compact_host_text(*values: Any) -> str:
    text = normalize_for_search(*values)
    return re.sub(r"[^A-Za-z0-9]+", "", text)


def unique_preserve_order(values: Iterable[str]) -> List[str]:
    seen = set()
    output: List[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def detect_host_family(search_text: str) -> str:
    lowered = search_text.lower()
    if "layered double hydroxide" in lowered or "ldh" in lowered or "hydrotalcite" in lowered:
        return "LDH"
    return ""


def find_metals(search_text: str) -> List[str]:
    compact = compact_host_text(search_text)
    patterns = ["Mg", "Zn", "Ni", "Fe", "Al", "Cr", "Cu", "Ca", "Co", "Mn", "Tb", "La"]
    hits: List[str] = []

    # First capture clearly delimited element symbols in host text.
    for token in patterns:
        pattern = rf"(?<![a-z]){token}(?![a-z])"
        for match in re.finditer(pattern, search_text, re.IGNORECASE):
            text = match.group(0)
            hits.append(text[0].upper() + text[1:].lower())

    # Then capture common compact LDH composition forms like ZnAl, Mg2Al, NiFe, CaAl.
    compact_patterns = [
        ("Mg", "Al"),
        ("Zn", "Al"),
        ("Ni", "Fe"),
        ("Ni", "Al"),
        ("Cu", "Cr"),
        ("Ca", "Al"),
        ("Co", "Al"),
        ("Zn", "Cr"),
        ("Cu", "Al"),
        ("Mg", "Fe"),
    ]
    for left, right in compact_patterns:
        if re.search(rf"{left}\d*{right}", compact, re.IGNORECASE):
            hits.extend([left, right])
    return unique_preserve_order(hits)


def split_metal_roles(metals: Sequence[str]) -> tuple[str, str, List[str]]:
    divalent = ""
    trivalent = ""
    extras: List[str] = []
    for metal in metals:
        if not divalent and metal in DIVALENT_METALS:
            divalent = metal
            continue
        if not trivalent and metal in TRIVALENT_METALS:
            trivalent = metal
            continue
        if metal not in extras:
            extras.append(metal)
    return divalent, trivalent, extras


def build_host_composition_label(divalent: str, trivalent: str, family: str) -> str:
    if divalent and trivalent and family == "LDH":
        return f"{divalent}{trivalent}-LDH"
    if divalent and trivalent:
        return f"{divalent}{trivalent}"
    return ""


def detect_interlayer_anion(search_text: str) -> str:
    lowered = search_text.lower()
    for pattern, label in INTERLAYER_ANION_PATTERNS:
        if re.search(pattern, lowered, re.IGNORECASE):
            return label
    return ""


def parse_ratio_number(text: str) -> float | None:
    cleaned = clean_text(text)
    if not cleaned:
        return None
    ratio_match = re.search(r"(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)", cleaned)
    if ratio_match:
        denominator = float(ratio_match.group(2))
        if denominator != 0:
            return round(float(ratio_match.group(1)) / denominator, 6)

    explicit_match = re.search(r"ratio[^0-9]*(\d+(?:\.\d+)?)\b", cleaned, re.IGNORECASE)
    if explicit_match and " or " not in cleaned.lower():
        return float(explicit_match.group(1))
    return None


def infer_host_identity_confidence(
    family: str,
    divalent: str,
    trivalent: str,
    normalized_label: str,
    has_host_specific_review_reason: bool,
) -> str:
    if family and divalent and trivalent and normalized_label and not has_host_specific_review_reason:
        return "high"
    if family and (divalent or trivalent):
        return "medium"
    return "low"


def append_reason(existing: str, new_reason: str) -> str:
    reasons = [item.strip() for item in existing.split(";") if item.strip()]
    if new_reason not in reasons:
        reasons.append(new_reason)
    return "; ".join(reasons)


def normalize_record(record: Dict[str, Any]) -> Dict[str, Any]:
    updated = dict(record)
    search_text = normalize_for_search(
        record.get("host_label_raw", ""),
        record.get("host_composition_normalized", ""),
        record.get("host_m2_m3_ratio_text", ""),
    )

    family = detect_host_family(search_text)
    metals = find_metals(search_text)
    divalent, trivalent, extras = split_metal_roles(metals)
    normalized_label = build_host_composition_label(divalent, trivalent, family)
    interlayer_anion = detect_interlayer_anion(search_text)
    ratio_numeric = parse_ratio_number(record.get("host_m2_m3_ratio_text", "")) or parse_ratio_number(record.get("host_composition_normalized", ""))

    extra_note = ""
    if extras:
        extra_note = "additional host metal(s): " + ", ".join(extras)

    review_reason = clean_text(record.get("manual_review_reason", ""))
    if family == "":
        review_reason = append_reason(review_reason, "host_family_not_detected")
    if not (divalent and trivalent):
        review_reason = append_reason(review_reason, "host_metal_roles_incomplete")
    if extras:
        review_reason = append_reason(review_reason, "host_contains_additional_metal_or_dopant")
    if clean_text(record.get("host_label_raw", "")).lower() == "layered double hydroxide (ldh)":
        review_reason = append_reason(review_reason, "host_label_generic_only")

    host_specific_review_reasons = [reason for reason in review_reason.split(";") if reason.strip().startswith("host_")]
    confidence = infer_host_identity_confidence(
        family=family,
        divalent=divalent,
        trivalent=trivalent,
        normalized_label=normalized_label,
        has_host_specific_review_reason=bool(host_specific_review_reasons),
    )

    updated["host_family_normalized"] = family
    updated["host_composition_normalized"] = normalized_label or clean_text(record.get("host_composition_normalized", ""))
    updated["divalent_metal"] = divalent
    updated["trivalent_metal"] = trivalent
    updated["host_m2_m3_ratio_numeric"] = ratio_numeric
    updated["host_initial_interlayer_anion"] = interlayer_anion
    updated["host_identity_confidence"] = confidence
    updated["host_descriptor_source"] = "derived_standardization" if normalized_label or family else clean_text(record.get("host_descriptor_source", "")) or "stage2_text"

    if extra_note:
        previous = clean_text(record.get("host_morphology_note", ""))
        updated["host_morphology_note"] = f"{previous}; {extra_note}".strip("; ").strip()

    updated["manual_review_reason"] = review_reason
    updated["manual_review_required"] = bool(review_reason)
    if review_reason:
        updated["record_status"] = "needs_review"

    return updated


def build_report(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    high = sum(1 for record in records if clean_text(record.get("host_identity_confidence", "")) == "high")
    medium = sum(1 for record in records if clean_text(record.get("host_identity_confidence", "")) == "medium")
    low = sum(1 for record in records if clean_text(record.get("host_identity_confidence", "")) == "low")
    with_anion = sum(1 for record in records if clean_text(record.get("host_initial_interlayer_anion", "")))
    normalized = sum(1 for record in records if clean_text(record.get("host_family_normalized", "")) and clean_text(record.get("host_composition_normalized", "")).endswith("-LDH"))
    return {
        "row_count": total,
        "high_confidence_hosts": high,
        "medium_confidence_hosts": medium,
        "low_confidence_hosts": low,
        "normalized_ldh_labels": normalized,
        "rows_with_detected_initial_interlayer_anion": with_anion,
        "manual_review_required_count": sum(1 for record in records if record.get("manual_review_required")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Normalize host identity fields for Stage 4 candidate host-guest records.")
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help="Input JSONL path for Stage 4 candidate rows.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="Output JSONL path for host-normalized Stage 4 rows.")
    parser.add_argument("--report", default=DEFAULT_REPORT_PATH, help="Output JSON report path.")
    args = parser.parse_args()

    input_records = load_jsonl(Path(args.input))
    output_records = [normalize_record(record) for record in input_records]
    write_jsonl(Path(args.output), output_records)

    report = build_report(output_records)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"output": args.output, "report": args.report, **report}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
