from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

try:
    from src.text_cleaning import clean_text_for_display
except ModuleNotFoundError:
    from text_cleaning import clean_text_for_display


DEFAULT_DIRECT_INPUT_PATH = "outputs/stage_4/stage_4_direct_prediction_records.jsonl"
DEFAULT_DEFERRED_INPUT_PATH = "outputs/stage_4/stage_4_deferred_curation_records.jsonl"
DEFAULT_PRIMARY_INDEX_PATH = "outputs/stage_4/stage_4_precedent_index_primary.json"
DEFAULT_SECONDARY_INDEX_PATH = "outputs/stage_4/stage_4_precedent_index_secondary.json"
DEFAULT_MANIFEST_PATH = "outputs/stage_4/stage_4_precedent_index_manifest.json"
DEFAULT_REPORT_PATH = "outputs/stage_4/stage_4_precedent_index_report.json"

FIXED_NUMERIC_FEATURES = [
    "host_identity_confidence_score",
    "host_ratio_for_model",
    "host_interlayer_anion_charge_magnitude",
    "guest_formal_charge",
    "guest_molecular_weight",
    "guest_tpsa",
    "guest_logp",
    "guest_hbond_donor_count",
    "guest_hbond_acceptor_count",
    "guest_rotatable_bond_count",
    "guest_ring_count",
    "guest_aromatic_ring_count",
    "guest_carboxylate_count",
    "guest_sulfonate_count",
    "guest_phosphate_count",
    "guest_hydroxyl_count",
    "guest_amine_count",
    "guest_amide_count",
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return clean_text_for_display(str(value)).strip()


def safe_float(value: Any) -> float:
    if value in (None, ""):
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def normalize_feature(feature_name: str, value: Any) -> float:
    numeric = safe_float(value)
    if feature_name == "host_identity_confidence_score":
        return clamp(numeric)
    if feature_name == "host_ratio_for_model":
        return clamp(numeric / 4.0)
    if feature_name == "host_interlayer_anion_charge_magnitude":
        return clamp(numeric / 3.0)
    if feature_name == "guest_formal_charge":
        return clamp((numeric + 4.0) / 8.0)
    if feature_name == "guest_molecular_weight":
        return clamp(numeric / 600.0)
    if feature_name == "guest_tpsa":
        return clamp(numeric / 250.0)
    if feature_name == "guest_logp":
        return clamp((numeric + 5.0) / 15.0)
    if feature_name in {
        "guest_hbond_donor_count",
        "guest_hbond_acceptor_count",
        "guest_amine_count",
        "guest_amide_count",
    }:
        return clamp(numeric / 10.0)
    if feature_name == "guest_rotatable_bond_count":
        return clamp(numeric / 15.0)
    if feature_name in {
        "guest_ring_count",
        "guest_aromatic_ring_count",
        "guest_carboxylate_count",
        "guest_sulfonate_count",
        "guest_phosphate_count",
        "guest_hydroxyl_count",
    }:
        return clamp(numeric / 8.0)
    return clamp(numeric)


def gather_categorical_feature_names(records: Sequence[Dict[str, Any]]) -> List[str]:
    feature_names: List[str] = []
    for record in records:
        for key in record.keys():
            if key.startswith("host_divalent_") or key.startswith("host_trivalent_") or key.startswith("host_anion_"):
                if key not in feature_names:
                    feature_names.append(key)
    return sorted(feature_names)


def build_feature_schema(records: Sequence[Dict[str, Any]]) -> List[str]:
    categorical = gather_categorical_feature_names(records)
    return categorical + FIXED_NUMERIC_FEATURES


def build_feature_vector(record: Dict[str, Any], feature_names: Sequence[str]) -> List[float]:
    vector: List[float] = []
    for feature_name in feature_names:
        if feature_name.startswith("host_divalent_") or feature_name.startswith("host_trivalent_") or feature_name.startswith("host_anion_"):
            vector.append(float(int(bool(record.get(feature_name, 0)))))
        else:
            vector.append(normalize_feature(feature_name, record.get(feature_name)))
    return vector


def compute_l2_norm(vector: Sequence[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def evidence_weight(record: Dict[str, Any], pool_name: str) -> float:
    base = 1.0 if pool_name == "primary" else 0.72
    evidence = clean_text(record.get("evidence_strength", ""))
    outcome = clean_text(record.get("intercalation_outcome_label", ""))

    if evidence == "strong":
        base += 0.12
    elif evidence == "weak":
        base -= 0.12

    if outcome == "success":
        base += 0.08
    elif outcome == "no_clear_evidence":
        base -= 0.18

    if record.get("manual_review_required"):
        base -= 0.1

    return round(clamp(base, 0.2, 1.2), 4)


def build_index_entry(record: Dict[str, Any], feature_names: Sequence[str], pool_name: str) -> Dict[str, Any]:
    vector = build_feature_vector(record, feature_names)
    return {
        "record_id": clean_text(record.get("record_id", "")),
        "pool": pool_name,
        "vector": vector,
        "vector_l2_norm": round(compute_l2_norm(vector), 8),
        "retrieval_quality_weight": evidence_weight(record, pool_name),
        "metadata": {
            "paper_id": clean_text(record.get("paper_id", "")),
            "paper_title": clean_text(record.get("paper_title", "")),
            "host_composition_normalized": clean_text(record.get("host_composition_normalized", "")),
            "host_metal_pair_key": clean_text(record.get("host_metal_pair_key", "")),
            "host_initial_interlayer_anion": clean_text(record.get("host_initial_interlayer_anion", "")),
            "guest_label_raw": clean_text(record.get("guest_label_raw", "")),
            "guest_name_normalized": clean_text(record.get("guest_name_normalized", "")),
            "route_label_raw": clean_text(record.get("route_label_raw", "")),
            "route_class": clean_text(record.get("route_class", "")),
            "condition_pH_text": clean_text(record.get("condition_pH_text", "")),
            "condition_temperature_text": clean_text(record.get("condition_temperature_text", "")),
            "condition_time_text": clean_text(record.get("condition_time_text", "")),
            "condition_solvent": clean_text(record.get("condition_solvent", "")),
            "condition_post_treatment": clean_text(record.get("condition_post_treatment", "")),
            "stage2_synthesis_method": clean_text(record.get("stage2_synthesis_method", "")),
            "intercalation_outcome_label": clean_text(record.get("intercalation_outcome_label", "")),
            "evidence_strength": clean_text(record.get("evidence_strength", "")),
            "evidence_summary": clean_text(record.get("evidence_summary", "")),
            "stage4_placement_layer": clean_text(record.get("stage4_placement_layer", "")),
            "guest_project_fit": clean_text(record.get("guest_project_fit", "")),
            "manual_review_required": bool(record.get("manual_review_required")),
        },
    }


def build_index_artifact(records: Sequence[Dict[str, Any]], feature_names: Sequence[str], pool_name: str) -> Dict[str, Any]:
    entries = [build_index_entry(record, feature_names, pool_name) for record in records]
    return {
        "schema_version": "stage4_precedent_index_v1",
        "pool": pool_name,
        "record_count": len(entries),
        "feature_names": list(feature_names),
        "entries": entries,
    }


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_report(primary_records: Sequence[Dict[str, Any]], secondary_records: Sequence[Dict[str, Any]], feature_names: Sequence[str]) -> Dict[str, Any]:
    return {
        "feature_count": len(feature_names),
        "primary_record_count": len(primary_records),
        "secondary_record_count": len(secondary_records),
        "primary_success_count": sum(1 for record in primary_records if clean_text(record.get("intercalation_outcome_label", "")) == "success"),
        "secondary_success_count": sum(1 for record in secondary_records if clean_text(record.get("intercalation_outcome_label", "")) == "success"),
        "primary_host_pairs": sorted(
            {clean_text(record.get("host_metal_pair_key", "")) for record in primary_records if clean_text(record.get("host_metal_pair_key", ""))}
        ),
        "secondary_host_pairs": sorted(
            {clean_text(record.get("host_metal_pair_key", "")) for record in secondary_records if clean_text(record.get("host_metal_pair_key", ""))}
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Stage 4 precedent index artifacts for primary and secondary precedent pools.")
    parser.add_argument("--direct-input", default=DEFAULT_DIRECT_INPUT_PATH, help="Input JSONL path for direct prediction-ready records.")
    parser.add_argument("--deferred-input", default=DEFAULT_DEFERRED_INPUT_PATH, help="Input JSONL path for deferred-curation records.")
    parser.add_argument("--primary-output", default=DEFAULT_PRIMARY_INDEX_PATH, help="Output JSON path for primary precedent index.")
    parser.add_argument("--secondary-output", default=DEFAULT_SECONDARY_INDEX_PATH, help="Output JSON path for secondary precedent index.")
    parser.add_argument("--manifest-output", default=DEFAULT_MANIFEST_PATH, help="Output JSON path for precedent index manifest.")
    parser.add_argument("--report", default=DEFAULT_REPORT_PATH, help="Output JSON report path.")
    args = parser.parse_args()

    primary_records = load_jsonl(Path(args.direct_input))
    secondary_records = load_jsonl(Path(args.deferred_input))
    feature_names = build_feature_schema(primary_records + secondary_records)

    primary_artifact = build_index_artifact(primary_records, feature_names, "primary")
    secondary_artifact = build_index_artifact(secondary_records, feature_names, "secondary")

    write_json(Path(args.primary_output), primary_artifact)
    write_json(Path(args.secondary_output), secondary_artifact)

    manifest = {
        "schema_version": "stage4_precedent_index_manifest_v1",
        "primary_index_path": args.primary_output,
        "secondary_index_path": args.secondary_output,
        "feature_names": feature_names,
        "primary_record_count": len(primary_records),
        "secondary_record_count": len(secondary_records),
    }
    write_json(Path(args.manifest_output), manifest)

    report = build_report(primary_records, secondary_records, feature_names)
    write_json(Path(args.report), report)

    print(
        json.dumps(
            {
                "primary_output": args.primary_output,
                "secondary_output": args.secondary_output,
                "manifest_output": args.manifest_output,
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
