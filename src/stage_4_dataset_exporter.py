from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

try:
    from src.text_cleaning import clean_text_for_display
except ModuleNotFoundError:
    from text_cleaning import clean_text_for_display


DEFAULT_INPUT_PATH = "outputs/stage_4/stage_4_host_featured_records.jsonl"
DEFAULT_CURATED_OUTPUT_PATH = "outputs/stage_4/stage_4_curated_records.jsonl"
DEFAULT_DIRECT_OUTPUT_PATH = "outputs/stage_4/stage_4_direct_prediction_records.jsonl"
DEFAULT_DEFERRED_OUTPUT_PATH = "outputs/stage_4/stage_4_deferred_curation_records.jsonl"
DEFAULT_CONTEXT_OUTPUT_PATH = "outputs/stage_4/stage_4_context_records.jsonl"
DEFAULT_DESCRIPTOR_TABLE_PATH = "outputs/stage_4/stage_4_descriptor_table.csv"
DEFAULT_REVIEW_QUEUE_PATH = "outputs/stage_4/stage_4_review_queue.jsonl"
DEFAULT_REPORT_PATH = "outputs/stage_4/stage_4_dataset_exporter_report.json"

PRIORITY_COLUMNS = [
    "record_id",
    "paper_id",
    "paper_title",
    "year",
    "doi",
    "journal",
    "host_label_raw",
    "host_composition_normalized",
    "host_metal_pair_key",
    "divalent_metal",
    "trivalent_metal",
    "host_initial_interlayer_anion",
    "host_ratio_for_model",
    "guest_label_raw",
    "guest_name_normalized",
    "guest_smiles",
    "guest_molecular_weight",
    "guest_tpsa",
    "guest_logp",
    "route_label_raw",
    "route_class",
    "intercalation_outcome_label",
    "intercalation_success_score",
    "evidence_strength",
    "evidence_summary",
    "descriptor_vector_ready",
    "host_feature_vector_ready",
    "similarity_index_ready",
    "training_row_eligible",
    "training_exclusion_reason",
    "manual_review_required",
    "manual_review_reason",
    "record_status",
    "supporting_chunk_ids",
    "supporting_section_types",
    "supporting_quotes_summary",
    "notes",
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


def list_to_cell(values: Any) -> str:
    if values is None:
        return ""
    if isinstance(values, list):
        cleaned = [clean_text(value) for value in values if clean_text(value)]
        return " | ".join(cleaned)
    return clean_text(values)


def flatten_value(value: Any) -> str | int | float:
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, list):
        return list_to_cell(value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return clean_text(value)


def is_curated_record(record: Dict[str, Any]) -> bool:
    return (
        infer_placement_layer(record) == "direct_prediction_ready"
        and not record.get("manual_review_required")
        and bool(record.get("descriptor_vector_ready"))
        and bool(record.get("host_feature_vector_ready"))
        and bool(clean_text(record.get("intercalation_outcome_label", "")))
        and bool(record.get("similarity_index_ready"))
    )


def infer_placement_layer(record: Dict[str, Any]) -> str:
    explicit = clean_text(record.get("stage4_placement_layer", ""))
    if explicit in {"direct_prediction_ready", "deferred_curation", "context_only"}:
        return explicit

    project_fit = clean_text(record.get("guest_project_fit", ""))
    if project_fit == "background_non_target":
        return "context_only"
    if project_fit == "deferred_target_confirmation":
        return "deferred_curation"
    if record.get("manual_review_required"):
        return "deferred_curation"
    return "direct_prediction_ready"


def enrich_export_metadata(record: Dict[str, Any], placement_layer: str) -> Dict[str, Any]:
    updated = dict(record)
    updated["stage4_placement_layer"] = placement_layer
    updated["stage4_prediction_candidate"] = placement_layer == "direct_prediction_ready"
    updated["stage4_context_retained"] = placement_layer == "context_only"
    updated["precedent_library_ready"] = placement_layer == "direct_prediction_ready" and is_curated_record(updated)
    return updated


def build_layered_exports(records: Sequence[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    direct_records: List[Dict[str, Any]] = []
    deferred_records: List[Dict[str, Any]] = []
    context_records: List[Dict[str, Any]] = []

    for record in records:
        placement_layer = infer_placement_layer(record)
        updated = enrich_export_metadata(record, placement_layer)

        if placement_layer == "direct_prediction_ready":
            direct_records.append(updated)
        elif placement_layer == "context_only":
            context_records.append(updated)
        else:
            deferred_records.append(updated)

    return direct_records, deferred_records, context_records


def build_review_queue(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [record for record in records if record.get("manual_review_required")]


def gather_columns(records: Sequence[Dict[str, Any]]) -> List[str]:
    all_keys = set()
    for record in records:
        all_keys.update(record.keys())
    remaining = sorted(key for key in all_keys if key not in PRIORITY_COLUMNS)
    ordered = [column for column in PRIORITY_COLUMNS if column in all_keys]
    ordered.extend(remaining)
    return ordered


def write_csv(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = gather_columns(records)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in records:
            writer.writerow({column: flatten_value(record.get(column)) for column in columns})


def build_report(
    all_records: Sequence[Dict[str, Any]],
    curated_records: Sequence[Dict[str, Any]],
    direct_records: Sequence[Dict[str, Any]],
    deferred_records: Sequence[Dict[str, Any]],
    context_records: Sequence[Dict[str, Any]],
    review_queue: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    curated_success = sum(1 for record in curated_records if clean_text(record.get("intercalation_outcome_label", "")) == "success")
    curated_strong = sum(1 for record in curated_records if clean_text(record.get("evidence_strength", "")) == "strong")
    return {
        "row_count": len(all_records),
        "curated_record_count": len(curated_records),
        "direct_prediction_record_count": len(direct_records),
        "deferred_curation_record_count": len(deferred_records),
        "context_record_count": len(context_records),
        "review_queue_count": len(review_queue),
        "descriptor_table_row_count": len(all_records),
        "curated_success_count": curated_success,
        "curated_strong_evidence_count": curated_strong,
        "training_eligible_count": sum(1 for record in all_records if record.get("training_row_eligible")),
        "precedent_library_ready_count": sum(1 for record in curated_records if record.get("precedent_library_ready")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Stage 4 curated records, descriptor CSV table, and review queue.")
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help="Input JSONL path for host-featured Stage 4 rows.")
    parser.add_argument("--curated-output", default=DEFAULT_CURATED_OUTPUT_PATH, help="Output JSONL path for curated Stage 4 rows.")
    parser.add_argument("--direct-output", default=DEFAULT_DIRECT_OUTPUT_PATH, help="Output JSONL path for direct prediction-ready Stage 4 rows.")
    parser.add_argument("--deferred-output", default=DEFAULT_DEFERRED_OUTPUT_PATH, help="Output JSONL path for deferred-curation Stage 4 rows.")
    parser.add_argument("--context-output", default=DEFAULT_CONTEXT_OUTPUT_PATH, help="Output JSONL path for context-only Stage 4 rows.")
    parser.add_argument("--descriptor-table", default=DEFAULT_DESCRIPTOR_TABLE_PATH, help="Output CSV path for flattened Stage 4 descriptor table.")
    parser.add_argument("--review-queue", default=DEFAULT_REVIEW_QUEUE_PATH, help="Output JSONL path for Stage 4 review queue.")
    parser.add_argument("--report", default=DEFAULT_REPORT_PATH, help="Output JSON report path.")
    args = parser.parse_args()

    input_records = load_jsonl(Path(args.input))
    direct_records, deferred_records, context_records = build_layered_exports(input_records)
    curated_records = [record for record in direct_records if record.get("precedent_library_ready")]
    review_queue = build_review_queue(direct_records + deferred_records + context_records)

    write_jsonl(Path(args.curated_output), curated_records)
    write_jsonl(Path(args.direct_output), direct_records)
    write_jsonl(Path(args.deferred_output), deferred_records)
    write_jsonl(Path(args.context_output), context_records)
    write_jsonl(Path(args.review_queue), review_queue)
    write_csv(Path(args.descriptor_table), input_records)

    report = build_report(input_records, curated_records, direct_records, deferred_records, context_records, review_queue)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "curated_output": args.curated_output,
                "direct_output": args.direct_output,
                "deferred_output": args.deferred_output,
                "context_output": args.context_output,
                "descriptor_table": args.descriptor_table,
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
