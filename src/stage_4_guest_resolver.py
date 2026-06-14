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


DEFAULT_INPUT_PATH = "outputs/stage_4/stage_4_host_normalized_records.jsonl"
DEFAULT_OUTPUT_PATH = "outputs/stage_4/stage_4_guest_resolved_records.jsonl"
DEFAULT_REVIEW_QUEUE_PATH = "outputs/stage_4/stage_4_guest_resolution_review_queue.jsonl"
DEFAULT_REPORT_PATH = "outputs/stage_4/stage_4_guest_resolver_report.json"

COUNTERION_PREFIXES = (
    "sodium ",
    "potassium ",
    "lithium ",
    "ammonium ",
)

DIRECT_NAME_MAP = {
    "h2o": "water",
    "h20": "water",
    "water": "water",
    "ethnol": "ethanol",
    "ethanol": "ethanol",
    "ethyl alcohol": "ethanol",
    "methanol": "methanol",
    "benzoate anions": "benzoate",
    "benzoate": "benzoate",
    "nitrate": "nitrate",
    "carbonate": "carbonate",
    "cl": "chloride",
    "cl-": "chloride",
    "chloride": "chloride",
    "d-gluconate": "gluconate",
    "glutamate": "glutamate",
    "citrate": "citrate",
    "methyl orange": "methyl orange",
    "cefadroxil": "cefadroxil",
    "gliclazide": "gliclazide",
    "furosemide": "furosemide",
    "para-aminobenzoic acid": "para-aminobenzoic acid",
    "diclofenac": "diclofenac",
    "indomethacin": "indomethacin",
    "2-phenylbenzimidazolsulfonic acid": "2-phenylbenzimidazolsulfonic acid",
    "tiaprofenic acid": "tiaprofenic acid",
    "ketoprofen": "ketoprofen",
    "flurbiprofen": "flurbiprofen",
    "niflumic acid": "niflumic acid",
    "polyoxometalates": "polyoxometalates",
    "coumarin-3-carboxylate": "coumarin-3-carboxylate",
    "dodecyl sulfate": "dodecyl sulfate",
    "dodecyl sulfonate": "dodecyl sulfonate",
    "4-phenol sulfonate": "4-phenol sulfonate",
    "4-phenol carboxylate": "4-phenol carboxylate",
    "4-biphenylacetate": "4-biphenylacetate",
    "acetate": "acetate",
    "propionate": "propionate",
    "butyrate": "butyrate",
    "formate": "formate",
}

INORGANIC_SIMPLE_ANIONS = {
    "chloride",
    "nitrate",
    "carbonate",
    "sulfate",
    "phosphate",
}

FORMAL_CHARGE_MAP = {
    "chloride": -1,
    "nitrate": -1,
    "carbonate": -2,
    "gluconate": -1,
    "benzoate": -1,
    "glutamate": -1,
    "citrate": -3,
    "4-biphenylacetate": -1,
    "acetate": -1,
    "propionate": -1,
    "butyrate": -1,
    "formate": -1,
    "dodecyl sulfate": -1,
    "dodecyl sulfonate": -1,
    "4-phenol sulfonate": -1,
    "4-phenol carboxylate": -1,
    "coumarin-3-carboxylate": -1,
}

GENERIC_FAMILY_HINTS = (
    "surfactants",
    "carboxylates",
    "anions",
    "cations",
    "polyoxometalates",
    "short-chain",
    "family",
)

UNCERTAINTY_HINTS = (
    "presumably",
    "or similar",
    "similar based on",
)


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


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def append_reason(existing: str, new_reason: str) -> str:
    reasons = [item.strip() for item in existing.split(";") if item.strip()]
    if new_reason not in reasons:
        reasons.append(new_reason)
    return "; ".join(reasons)


def extract_aliases(raw_label: str) -> List[str]:
    aliases: List[str] = []
    for token in re.findall(r"\(([^()]*)\)", raw_label):
        cleaned = clean_text(token)
        if not cleaned:
            continue
        if len(cleaned) <= 12 and re.fullmatch(r"[A-Za-z0-9\-\+]+", cleaned):
            aliases.append(cleaned)
    return aliases


def extract_formula(raw_label: str) -> str:
    formula_candidates = re.findall(r"\(([^()]*)\)", raw_label)
    for candidate in formula_candidates:
        cleaned = clean_text(candidate)
        if re.search(r"[A-Z][a-z]?\d", cleaned) and not re.fullmatch(r"[A-Za-z0-9\-\+]+", cleaned):
            return cleaned
        if re.search(r"[A-Z][a-z]?\d", cleaned):
            return cleaned
    inline_formula = re.search(r"\b([A-Z][a-z]?\d(?:[A-Z][a-z]?\d*)*(?:\s*\d[+-])?)\b", raw_label)
    if inline_formula:
        return clean_text(inline_formula.group(1))
    return ""


def strip_parenthetical_parts(raw_label: str) -> str:
    return normalize_whitespace(re.sub(r"\([^)]*\)", " ", raw_label))


def normalize_spelling(text: str) -> str:
    lowered = text.lower()
    lowered = lowered.replace("sulphate", "sulfate")
    lowered = lowered.replace("sulphonate", "sulfonate")
    lowered = lowered.replace("anions", "anion")
    lowered = lowered.replace("cations", "cation")
    lowered = lowered.replace("terephthlate", "terephthalate")
    return normalize_whitespace(lowered)


def strip_counterion_prefix(text: str) -> str:
    normalized = text
    for prefix in COUNTERION_PREFIXES:
        if normalized.startswith(prefix):
            return normalized[len(prefix):].strip()
    return normalized


def normalize_guest_name(raw_label: str) -> str:
    no_parens = strip_parenthetical_parts(raw_label)
    normalized = normalize_spelling(no_parens)
    normalized = strip_counterion_prefix(normalized)
    normalized = normalized.replace("anion", "").strip()
    normalized = normalized.replace("cation", "").strip()
    normalized = normalize_whitespace(normalized.strip(",;: "))
    normalized = DIRECT_NAME_MAP.get(normalized, normalized)
    return normalized


def detect_uncertainty(raw_label: str) -> bool:
    lowered = raw_label.lower()
    return any(hint in lowered for hint in UNCERTAINTY_HINTS)


def detect_generic_family(normalized_name: str) -> bool:
    lowered = normalized_name.lower()
    if any(hint in lowered for hint in GENERIC_FAMILY_HINTS):
        return True
    if lowered in {"rbv-5r", "hps", "pom", "dds", "hbs", "hbc", "bpa", "nfc", "c3c"}:
        return True
    return False


def infer_formal_charge(raw_label: str, normalized_name: str, guest_formula: str) -> int | None:
    charge_source = guest_formula.strip()
    charge_match = None
    if charge_source:
        charge_match = re.search(r"(\d)\s*([+-])\s*$", charge_source)
    else:
        charge_match = re.search(r"[\s(](\d)\s*([+-])[\s)]*$", raw_label)
    if charge_match:
        magnitude = int(charge_match.group(1))
        sign = charge_match.group(2)
        return -magnitude if sign == "-" else magnitude

    symbol_match = re.fullmatch(r"\s*([A-Z][a-z]?)\s*([+-])\s*", raw_label)
    if symbol_match:
        return -1 if symbol_match.group(2) == "-" else 1

    return FORMAL_CHARGE_MAP.get(normalized_name)


def determine_resolution_status(
    normalized_name: str,
    raw_label: str,
    guest_formula: str,
) -> tuple[str, str, List[str]]:
    reasons: List[str] = []
    if not normalized_name:
        reasons.append("guest_name_not_resolved")
        return "unresolved", "low", reasons

    if detect_uncertainty(raw_label):
        reasons.append("guest_identity_contains_uncertainty_language")
        return "partially_resolved", "low", reasons

    if detect_generic_family(normalized_name):
        reasons.append("guest_identity_is_generic_or_abbreviated")
        return "partially_resolved", "medium", reasons

    if guest_formula:
        return "resolved", "high", reasons

    if normalized_name in DIRECT_NAME_MAP.values():
        return "resolved", "high", reasons

    return "partially_resolved", "medium", reasons


def classify_guest_project_fit(
    raw_label: str,
    normalized_name: str,
    structure_status: str,
    identity_confidence: str,
) -> tuple[str, List[str]]:
    reasons: List[str] = []
    lowered = normalized_name.lower()
    raw_lowered = raw_label.lower()

    if not normalized_name:
        reasons.append("guest_identity_missing_for_project_targeting")
        return "deferred_target_confirmation", reasons

    if lowered in INORGANIC_SIMPLE_ANIONS:
        reasons.append("guest_is_simple_inorganic_interlayer_anion_not_primary_project_target")
        return "background_non_target", reasons

    if "polyoxometalate" in lowered or lowered == "polyoxometalates":
        reasons.append("guest_is_inorganic_cluster_family_not_organic_guest_target")
        return "background_non_target", reasons

    if detect_generic_family(normalized_name):
        reasons.append("guest_identity_represents_family_or_abbreviation_not_clean_target_case")
        return "deferred_target_confirmation", reasons

    if structure_status == "unresolved":
        reasons.append("guest_structure_unresolved_for_target_prediction")
        return "deferred_target_confirmation", reasons

    if identity_confidence == "low":
        reasons.append("guest_identity_confidence_too_low_for_direct_target_use")
        return "deferred_target_confirmation", reasons

    reasons.append("guest_is_specific_non_generic_candidate_suitable_for_project_target_pool")
    return "target_organic_guest", reasons

def update_stage4_placement(
    record: Dict[str, Any],
    project_fit: str,
    fit_reasons: Sequence[str],
) -> tuple[str, bool, str, List[str]]:
    current_layer = clean_text(record.get("stage4_placement_layer", ""))
    current_reasons = list(record.get("stage4_placement_reasons", []) or [])
    merged_reasons = current_reasons + [reason for reason in fit_reasons if reason not in current_reasons]

    if project_fit == "background_non_target":
        return "context_only", False, "draft", merged_reasons

    if project_fit == "deferred_target_confirmation":
        return "deferred_curation", True, "needs_review", merged_reasons

    if project_fit == "target_organic_guest":
        if current_layer == "context_only":
            return "deferred_curation", True, "needs_review", merged_reasons
        if current_layer == "deferred_curation":
            return "deferred_curation", True, "needs_review", merged_reasons
        return "direct_prediction_ready", False, "draft", merged_reasons

    if current_layer == "direct_prediction_ready":
        return "direct_prediction_ready", False, "draft", merged_reasons

    return current_layer or "deferred_curation", bool(record.get("manual_review_required")), clean_text(record.get("record_status", "")) or "draft", merged_reasons


def resolve_record(record: Dict[str, Any]) -> Dict[str, Any]:
    updated = dict(record)
    raw_label = clean_text(record.get("guest_label_raw", ""))
    aliases = extract_aliases(raw_label)
    guest_formula = extract_formula(raw_label)
    normalized_name = normalize_guest_name(raw_label)
    formal_charge = infer_formal_charge(raw_label, normalized_name, guest_formula)
    structure_status, identity_confidence, guest_reasons = determine_resolution_status(
        normalized_name=normalized_name,
        raw_label=raw_label,
        guest_formula=guest_formula,
    )
    project_fit, fit_reasons = classify_guest_project_fit(
        raw_label=raw_label,
        normalized_name=normalized_name,
        structure_status=structure_status,
        identity_confidence=identity_confidence,
    )

    review_reason = clean_text(record.get("manual_review_reason", ""))
    for reason in guest_reasons:
        review_reason = append_reason(review_reason, reason)

    if clean_text(record.get("guest_charge_text", "")).lower().find("cation") != -1:
        review_reason = append_reason(review_reason, "guest_is_not_an_organic_anion_candidate")
        structure_status = "partially_resolved"
        identity_confidence = "low"

    if not raw_label:
        review_reason = append_reason(review_reason, "guest_label_missing")
        structure_status = "unresolved"
        identity_confidence = "low"

    updated["guest_name_normalized"] = normalized_name
    updated["guest_aliases"] = aliases
    updated["guest_formula"] = guest_formula
    updated["guest_formal_charge"] = formal_charge
    updated["guest_structure_status"] = structure_status
    updated["guest_identity_confidence"] = identity_confidence
    updated["guest_project_fit"] = project_fit
    updated["guest_project_fit_reasons"] = fit_reasons
    updated["guest_descriptor_source"] = "name_resolution" if normalized_name else clean_text(record.get("guest_descriptor_source", "")) or "manual_entry"

    placement_layer, manual_review_required, record_status, placement_reasons = update_stage4_placement(
        record=updated,
        project_fit=project_fit,
        fit_reasons=fit_reasons,
    )
    updated["stage4_placement_layer"] = placement_layer
    updated["stage4_placement_reasons"] = placement_reasons
    updated["stage4_prediction_candidate"] = placement_layer == "direct_prediction_ready"
    updated["stage4_context_retained"] = placement_layer == "context_only"

    updated["manual_review_reason"] = review_reason
    updated["manual_review_required"] = manual_review_required or bool(review_reason)
    if updated["manual_review_required"]:
        updated["record_status"] = "needs_review"
    else:
        updated["record_status"] = record_status

    if project_fit == "background_non_target":
        updated["training_row_eligible"] = False
        updated["training_exclusion_reason"] = "guest_not_in_primary_organic_target_scope"

    return updated


def build_report(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    resolved = sum(1 for record in records if clean_text(record.get("guest_structure_status", "")) == "resolved")
    partially = sum(1 for record in records if clean_text(record.get("guest_structure_status", "")) == "partially_resolved")
    unresolved = sum(1 for record in records if clean_text(record.get("guest_structure_status", "")) == "unresolved")
    high = sum(1 for record in records if clean_text(record.get("guest_identity_confidence", "")) == "high")
    medium = sum(1 for record in records if clean_text(record.get("guest_identity_confidence", "")) == "medium")
    low = sum(1 for record in records if clean_text(record.get("guest_identity_confidence", "")) == "low")
    with_formula = sum(1 for record in records if clean_text(record.get("guest_formula", "")))
    return {
        "row_count": len(records),
        "resolved_count": resolved,
        "partially_resolved_count": partially,
        "unresolved_count": unresolved,
        "high_confidence_count": high,
        "medium_confidence_count": medium,
        "low_confidence_count": low,
        "rows_with_formula": with_formula,
        "target_organic_guest_count": sum(1 for record in records if clean_text(record.get("guest_project_fit", "")) == "target_organic_guest"),
        "deferred_target_confirmation_count": sum(1 for record in records if clean_text(record.get("guest_project_fit", "")) == "deferred_target_confirmation"),
        "background_non_target_count": sum(1 for record in records if clean_text(record.get("guest_project_fit", "")) == "background_non_target"),
        "manual_review_required_count": sum(1 for record in records if record.get("manual_review_required")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Resolve guest identity fields for Stage 4 host-normalized records.")
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help="Input JSONL path for host-normalized Stage 4 rows.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="Output JSONL path for guest-resolved Stage 4 rows.")
    parser.add_argument("--review-queue", default=DEFAULT_REVIEW_QUEUE_PATH, help="Output JSONL path for guest-resolution review queue.")
    parser.add_argument("--report", default=DEFAULT_REPORT_PATH, help="Output JSON report path.")
    args = parser.parse_args()

    input_records = load_jsonl(Path(args.input))
    output_records = [resolve_record(record) for record in input_records]
    review_queue = [record for record in output_records if record.get("manual_review_required")]

    write_jsonl(Path(args.output), output_records)
    write_jsonl(Path(args.review_queue), review_queue)

    report = build_report(output_records)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "output": args.output,
                "review_queue": args.review_queue,
                "report": args.report,
                **report,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
