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


DEFAULT_INPUT_PATH = "outputs/stage_4/stage_4_descriptor_ready_records.jsonl"
DEFAULT_STAGE2_PATH = "outputs/stage_2/extracted/structured_experiments.jsonl"
DEFAULT_OUTPUT_PATH = "outputs/stage_4/stage_4_labeled_records.jsonl"
DEFAULT_REPORT_PATH = "outputs/stage_4/stage_4_labeler_report.json"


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


def append_reason(existing: str, new_reason: str) -> str:
    reasons = [item.strip() for item in clean_text(existing).split(";") if item.strip()]
    if new_reason and new_reason not in reasons:
        reasons.append(new_reason)
    return "; ".join(reasons)


def listify(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [clean_text(item) for item in value if clean_text(item)]
    cleaned = clean_text(value)
    return [cleaned] if cleaned else []


def build_stage2_lookup(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    lookup: Dict[str, Dict[str, Any]] = {}
    for record in records:
        paper_id = clean_text(record.get("paper_id", ""))
        if paper_id and paper_id not in lookup:
            lookup[paper_id] = record
    return lookup


def gather_context_text(stage4_record: Dict[str, Any], stage2_record: Dict[str, Any] | None) -> str:
    parts = [
        clean_text(stage4_record.get("supporting_quotes_summary", "")),
        clean_text(stage4_record.get("notes", "")),
        clean_text(stage4_record.get("route_label_raw", "")),
        clean_text(stage4_record.get("guest_label_raw", "")),
        clean_text(stage4_record.get("host_label_raw", "")),
    ]
    if stage2_record:
        parts.extend(
            [
                clean_text(stage2_record.get("intercalation_evidence", "")),
                clean_text(stage2_record.get("key_claim", "")),
                clean_text(stage2_record.get("notes", "")),
                clean_text(stage2_record.get("basal_spacing_or_d003", "")),
                clean_text(stage2_record.get("synthesis_method", "")),
            ]
        )
    return " | ".join(part for part in parts if part)


def has_any_token(text: str, tokens: Iterable[str]) -> bool:
    lowered = text.lower()
    return any(token.lower() in lowered for token in tokens)


def detect_evidence_modalities(stage4_record: Dict[str, Any], stage2_record: Dict[str, Any] | None) -> Dict[str, bool]:
    methods = " | ".join(listify((stage2_record or {}).get("characterization_methods", [])))
    context = f"{methods} | {gather_context_text(stage4_record, stage2_record)}"

    return {
        "xrd_evidence_present": has_any_token(context, ["xrd", "pxrd", "(003)", "basal spacing", "d-spacing", "diffraction"]),
        "ftir_evidence_present": has_any_token(context, ["ftir", "ft-ir", "infrared", "ir band", "coo- absorption"]),
        "elemental_analysis_evidence_present": has_any_token(
            context,
            ["chns", "elemental analysis", "atomic absorption", "aas", "icp", "edx", "element mapping"],
        ),
        "thermal_analysis_evidence_present": has_any_token(context, ["tga", "dtg", "dsc", "thermal analysis", "thermogravimetric"]),
        "microscopy_evidence_present": has_any_token(context, ["sem", "tem", "hrtem", "afm", "microscopy"]),
        "spectroscopy_other_evidence_present": has_any_token(
            context,
            ["raman", "uv-visible", "uv-vis", "xps", "nmr", "xanes", "exafs", "spectroscopy"],
        ),
    }


def parse_spacing_value(value: str) -> float | None:
    cleaned = clean_text(value)
    if not cleaned:
        return None
    match = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:å|a|angstrom|ang|nm)", cleaned, flags=re.IGNORECASE)
    if match:
        numeric = float(match.group(1))
        unit_match = re.search(r"(å|angstrom|ang|nm)\s*$", cleaned, flags=re.IGNORECASE)
        if unit_match and unit_match.group(1).lower() == "nm":
            return numeric
        return numeric / 10.0
    number_match = re.search(r"(-?\d+(?:\.\d+)?)", cleaned)
    if not number_match:
        return None
    numeric = float(number_match.group(1))
    if numeric >= 2.0:
        return numeric / 10.0
    return numeric


def infer_basal_spacing(stage4_record: Dict[str, Any], stage2_record: Dict[str, Any] | None) -> Dict[str, Any]:
    summary = gather_context_text(stage4_record, stage2_record)
    lowered = summary.lower()
    initial_value = None
    final_value = None

    range_match = re.search(
        r"from\s+(\d+(?:\.\d+)?)\s+to\s+(\d+(?:\.\d+)?)\s*(å|a|angstrom|ang|nm)",
        lowered,
        flags=re.IGNORECASE,
    )
    if range_match:
        factor = 1.0 if range_match.group(3).lower() == "nm" else 0.1
        initial_value = float(range_match.group(1)) * factor
        final_value = float(range_match.group(2)) * factor
    else:
        spacing_text = clean_text((stage2_record or {}).get("basal_spacing_or_d003", ""))
        final_value = parse_spacing_value(spacing_text)

    delta_value = None
    if initial_value is not None and final_value is not None:
        delta_value = final_value - initial_value

    return {
        "basal_spacing_change_reported": initial_value is not None or final_value is not None or has_any_token(
            summary,
            ["basal spacing", "d-spacing", "d003", "expanded", "gallery height"],
        ),
        "initial_basal_spacing_nm": initial_value,
        "final_basal_spacing_nm": final_value,
        "basal_spacing_delta_nm": delta_value,
    }


def infer_outcome_label(stage4_record: Dict[str, Any], stage2_record: Dict[str, Any] | None, modalities: Dict[str, bool]) -> tuple[str, str]:
    stage2_value = clean_text((stage2_record or {}).get("intercalation_success", "")).lower()
    context = gather_context_text(stage4_record, stage2_record).lower()

    if has_any_token(context, ["simulation", "simulated", "molecular dynamics", "md simulation", "computational study"]):
        return "no_clear_evidence", "rule_based_assignment"

    if stage2_value in {"success", "successful", "confirmed"}:
        return "success", "stage2_extraction"
    if stage2_value in {"uncertain", "inconclusive", "partial", "possible"}:
        return "uncertain", "stage2_extraction"
    if stage2_value in {"failure", "failed", "not successful", "negative"}:
        return "failure_reported", "stage2_extraction"

    if has_any_token(context, ["failed", "no intercalation", "did not intercalate", "adsorption only", "no basal spacing change"]):
        return "failure_reported", "rule_based_assignment"

    positive_signal = has_any_token(
        context,
        [
            "intercalat",
            "inserted",
            "expanded from",
            "basal spacing increased",
            "new coo- absorption band",
            "successful incorporation",
            "anion exchange",
        ],
    )
    evidence_count = sum(1 for value in modalities.values() if value)
    if positive_signal and evidence_count >= 1:
        return "success", "rule_based_assignment"
    if positive_signal:
        return "uncertain", "rule_based_assignment"
    return "no_clear_evidence", "rule_based_assignment"


def infer_evidence_strength(
    outcome_label: str,
    modalities: Dict[str, bool],
    spacing_fields: Dict[str, Any],
    stage4_record: Dict[str, Any],
    stage2_record: Dict[str, Any] | None,
) -> str:
    context = gather_context_text(stage4_record, stage2_record).lower()
    modality_count = sum(1 for value in modalities.values() if value)
    has_spacing = bool(spacing_fields.get("basal_spacing_change_reported"))

    if outcome_label == "failure_reported":
        return "moderate" if modality_count >= 1 else "weak"
    if outcome_label == "no_clear_evidence":
        return "weak"
    if modalities["xrd_evidence_present"] and has_spacing and modality_count >= 2:
        return "strong"
    if modalities["xrd_evidence_present"] and modality_count >= 1:
        return "moderate"
    if modality_count >= 2:
        return "moderate"
    if has_any_token(context, ["agreement with experimental data", "compared to existing experimental xrd data"]):
        return "weak"
    return "weak"


def build_evidence_summary(
    outcome_label: str,
    evidence_strength: str,
    modalities: Dict[str, bool],
    spacing_fields: Dict[str, Any],
) -> str:
    method_labels = []
    if modalities["xrd_evidence_present"]:
        method_labels.append("XRD")
    if modalities["ftir_evidence_present"]:
        method_labels.append("FTIR")
    if modalities["elemental_analysis_evidence_present"]:
        method_labels.append("elemental analysis")
    if modalities["thermal_analysis_evidence_present"]:
        method_labels.append("thermal analysis")
    if modalities["microscopy_evidence_present"]:
        method_labels.append("microscopy")
    if modalities["spectroscopy_other_evidence_present"]:
        method_labels.append("other spectroscopy")

    methods_text = ", ".join(method_labels) if method_labels else "limited characterization evidence"
    spacing_text = ""
    initial_value = spacing_fields.get("initial_basal_spacing_nm")
    final_value = spacing_fields.get("final_basal_spacing_nm")
    if initial_value is not None and final_value is not None:
        spacing_text = f"; basal spacing {initial_value:.3f} -> {final_value:.3f} nm"
    elif spacing_fields.get("basal_spacing_change_reported"):
        spacing_text = "; basal spacing change mentioned"

    return f"{outcome_label} supported by {methods_text}; evidence strength={evidence_strength}{spacing_text}"


def compute_success_score(outcome_label: str, evidence_strength: str) -> float:
    score_map = {
        ("success", "strong"): 1.0,
        ("success", "moderate"): 0.85,
        ("success", "weak"): 0.7,
        ("uncertain", "strong"): 0.6,
        ("uncertain", "moderate"): 0.5,
        ("uncertain", "weak"): 0.4,
        ("no_clear_evidence", "weak"): 0.2,
        ("failure_reported", "moderate"): 0.1,
        ("failure_reported", "weak"): 0.0,
    }
    return score_map.get((outcome_label, evidence_strength), 0.3)


def infer_orientation_note(stage4_record: Dict[str, Any], stage2_record: Dict[str, Any] | None) -> str:
    context = gather_context_text(stage4_record, stage2_record).lower()
    if "bilayer" in context:
        return "bilayer arrangement mentioned"
    if "monolayer" in context:
        return "monolayer arrangement mentioned"
    if "tilted" in context:
        return "tilted arrangement mentioned"
    if "arrangement" in context or "gallery" in context:
        return "interlayer arrangement discussed"
    return ""


def update_training_flags(record: Dict[str, Any]) -> None:
    eligible = (
        bool(record.get("descriptor_vector_ready"))
        and record.get("intercalation_outcome_label") == "success"
        and record.get("evidence_strength") in {"strong", "moderate"}
        and not record.get("manual_review_required")
        and clean_text(record.get("guest_structure_status", "")) != "unresolved"
        and clean_text(record.get("host_identity_confidence", "")) != "low"
    )
    record["similarity_index_ready"] = bool(record.get("descriptor_vector_ready"))
    record["training_row_eligible"] = eligible
    if eligible:
        record["training_exclusion_reason"] = ""
    elif not clean_text(record.get("training_exclusion_reason", "")):
        record["training_exclusion_reason"] = "stage4_label_quality_threshold_not_met"


def label_record(stage4_record: Dict[str, Any], stage2_record: Dict[str, Any] | None) -> Dict[str, Any]:
    updated = dict(stage4_record)
    review_reason = clean_text(updated.get("manual_review_reason", ""))

    modalities = detect_evidence_modalities(updated, stage2_record)
    spacing_fields = infer_basal_spacing(updated, stage2_record)
    outcome_label, label_source = infer_outcome_label(updated, stage2_record, modalities)
    evidence_strength = infer_evidence_strength(outcome_label, modalities, spacing_fields, updated, stage2_record)
    evidence_summary = build_evidence_summary(outcome_label, evidence_strength, modalities, spacing_fields)
    orientation_note = infer_orientation_note(updated, stage2_record)

    if outcome_label == "no_clear_evidence":
        review_reason = append_reason(review_reason, "outcome_lacks_direct_experimental_confirmation")
    if has_any_token(gather_context_text(updated, stage2_record), ["simulation", "simulated", "molecular dynamics", "md simulation"]):
        review_reason = append_reason(review_reason, "simulation_or_secondary_evidence_only")

    updated["intercalation_outcome_label"] = outcome_label
    updated["intercalation_success_score"] = compute_success_score(outcome_label, evidence_strength)
    updated.update(modalities)
    updated.update(spacing_fields)
    updated["orientation_or_arrangement_note"] = orientation_note
    updated["evidence_strength"] = evidence_strength
    updated["evidence_summary"] = evidence_summary
    updated["outcome_label_source"] = label_source

    updated["manual_review_reason"] = review_reason
    updated["manual_review_required"] = bool(review_reason)
    if updated["manual_review_required"]:
        updated["record_status"] = "needs_review"
    else:
        updated["record_status"] = "validated"

    update_training_flags(updated)
    return updated


def build_report(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "row_count": len(records),
        "success_count": sum(1 for record in records if record.get("intercalation_outcome_label") == "success"),
        "uncertain_count": sum(1 for record in records if record.get("intercalation_outcome_label") == "uncertain"),
        "no_clear_evidence_count": sum(1 for record in records if record.get("intercalation_outcome_label") == "no_clear_evidence"),
        "failure_reported_count": sum(1 for record in records if record.get("intercalation_outcome_label") == "failure_reported"),
        "strong_evidence_count": sum(1 for record in records if record.get("evidence_strength") == "strong"),
        "moderate_evidence_count": sum(1 for record in records if record.get("evidence_strength") == "moderate"),
        "weak_evidence_count": sum(1 for record in records if record.get("evidence_strength") == "weak"),
        "training_eligible_count": sum(1 for record in records if record.get("training_row_eligible")),
        "manual_review_required_count": sum(1 for record in records if record.get("manual_review_required")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Assign Stage 4 intercalation outcome labels and evidence strength.")
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help="Input JSONL path for descriptor-ready Stage 4 rows.")
    parser.add_argument("--stage2", default=DEFAULT_STAGE2_PATH, help="Stage 2 structured experiments JSONL path.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="Output JSONL path for labeled Stage 4 rows.")
    parser.add_argument("--report", default=DEFAULT_REPORT_PATH, help="Output JSON report path.")
    args = parser.parse_args()

    input_records = load_jsonl(Path(args.input))
    stage2_lookup = build_stage2_lookup(load_jsonl(Path(args.stage2)))

    output_records = [
        label_record(record, stage2_lookup.get(clean_text(record.get("paper_id", ""))))
        for record in input_records
    ]

    write_jsonl(Path(args.output), output_records)

    report = build_report(output_records)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "output": args.output,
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
