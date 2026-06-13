from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

try:
    from src.text_cleaning import clean_text_for_display
except ModuleNotFoundError:
    from text_cleaning import clean_text_for_display


DEFAULT_STRUCTURED_PATH = "outputs/stage_2/extracted/structured_experiments.jsonl"
DEFAULT_CHUNKS_PATH = "outputs/stage_2/extracted/evidence_chunks.jsonl"
DEFAULT_STAGE1_PATH = "outputs/stage_1/stage_1_filtered_records.json"
DEFAULT_OUTPUT_PATH = "outputs/stage_4/stage_4_candidate_records.jsonl"
DEFAULT_REPORT_PATH = "outputs/stage_4/stage_4_record_builder_report.json"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return clean_text_for_display(str(value)).strip()


def clean_list(values: Sequence[Any] | None) -> List[str]:
    output: List[str] = []
    for value in values or []:
        text = clean_text(value)
        if text:
            output.append(text)
    return output


def build_stage1_index(stage1_records: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    index: Dict[str, Dict[str, Any]] = {}
    for record in stage1_records:
        paper_id = clean_text(record.get("paper_id", ""))
        if paper_id:
            index[paper_id] = record
    return index


def build_chunk_indexes(
    chunk_records: Sequence[Dict[str, Any]],
) -> tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    by_chunk_id: Dict[str, Dict[str, Any]] = {}
    by_paper_id: Dict[str, List[Dict[str, Any]]] = {}
    for chunk in chunk_records:
        chunk_id = clean_text(chunk.get("chunk_id", ""))
        paper_id = clean_text(chunk.get("paper_id", ""))
        if chunk_id:
            by_chunk_id[chunk_id] = chunk
        if paper_id:
            by_paper_id.setdefault(paper_id, []).append(chunk)
    return by_chunk_id, by_paper_id


def looks_multi_entity(text: str) -> bool:
    lowered = text.lower()
    separators = [" and ", ";"]
    return any(separator in lowered for separator in separators)


def has_any_token(text: str, tokens: Sequence[str]) -> bool:
    lowered = clean_text(text).lower()
    return any(token.lower() in lowered for token in tokens)


def choose_supporting_chunk_ids(
    stage2_record: Dict[str, Any],
    chunks_by_id: Dict[str, Dict[str, Any]],
    chunks_by_paper: Dict[str, List[Dict[str, Any]]],
    limit: int = 6,
) -> List[str]:
    linked_ids = clean_list(stage2_record.get("linked_chunk_ids", []))
    if linked_ids:
        return linked_ids[:limit]

    paper_id = clean_text(stage2_record.get("paper_id", ""))
    candidates = list(chunks_by_paper.get(paper_id, []))
    if not candidates:
        return []

    role_priority = {
        "structural_evidence": 0,
        "preparation_evidence": 1,
        "mechanistic_evidence": 2,
        "performance_evidence": 3,
        "figure_caption": 4,
    }
    section_priority = {
        "results_discussion": 0,
        "results": 1,
        "discussion": 2,
        "methods": 3,
        "abstract": 4,
        "introduction": 5,
        "other": 6,
    }
    candidates.sort(
        key=lambda chunk: (
            role_priority.get(clean_text(chunk.get("chunk_role", "")), 9),
            section_priority.get(clean_text(chunk.get("section_type", "")), 9),
            chunk.get("page_start", 9999),
            clean_text(chunk.get("chunk_id", "")),
        )
    )
    return [clean_text(chunk.get("chunk_id", "")) for chunk in candidates[:limit] if clean_text(chunk.get("chunk_id", ""))]


def summarize_evidence(stage2_record: Dict[str, Any]) -> str:
    parts: List[str] = []
    for field_name in ("intercalation_evidence", "basal_spacing_or_d003", "synthesis_method", "mechanistic_interpretation"):
        text = clean_text(stage2_record.get(field_name, ""))
        if text:
            parts.append(text)
    return " | ".join(parts[:3])


def collect_section_types(chunk_ids: Sequence[str], chunks_by_id: Dict[str, Dict[str, Any]]) -> List[str]:
    seen = set()
    output: List[str] = []
    for chunk_id in chunk_ids:
        chunk = chunks_by_id.get(chunk_id)
        if not chunk:
            continue
        section_type = clean_text(chunk.get("section_type", ""))
        if section_type and section_type not in seen:
            seen.add(section_type)
            output.append(section_type)
    return output


def build_structural_flags(stage2_record: Dict[str, Any], guest_count: int, guest_label: str) -> List[str]:
    flags: List[str] = []
    host_material = clean_text(stage2_record.get("host_material", ""))
    host_composition = clean_text(stage2_record.get("host_composition", ""))
    route_label = clean_text(stage2_record.get("intercalation_route", ""))

    if guest_count > 1:
        flags.append("source_record_contains_multiple_guest_species")
    if not guest_label:
        flags.append("guest_label_missing_after_split")
    if looks_multi_entity(host_material) or looks_multi_entity(host_composition):
        flags.append("source_record_contains_multiple_or_ambiguous_hosts")
    if looks_multi_entity(route_label) or clean_text(stage2_record.get("synthesis_method", "")).count(";") >= 2:
        flags.append("source_record_contains_multiple_or_compound_routes")
    if clean_text(stage2_record.get("intercalation_success", "")).lower() not in {"success", "uncertain", "failure", ""}:
        flags.append("intercalation_outcome_text_nonstandard")
    return flags


def is_context_only_record(stage2_record: Dict[str, Any]) -> bool:
    joined = " | ".join(
        [
            clean_text(stage2_record.get("notes", "")),
            clean_text(stage2_record.get("synthesis_method", "")),
            clean_text(stage2_record.get("intercalation_route", "")),
            clean_text(stage2_record.get("intercalation_evidence", "")),
            clean_text(stage2_record.get("application_context", "")),
            clean_text(stage2_record.get("key_claim", "")),
        ]
    )
    if has_any_token(
        joined,
        [
            "simulation study",
            "molecular dynamics",
            "md simulation",
            "computational study",
            "representative model",
            "review section",
            "introductory review",
            "general nature of",
        ],
    ):
        return True
    return False


def classify_placement(
    stage2_record: Dict[str, Any],
    guest_count: int,
    guest_label: str,
    structural_flags: Sequence[str],
) -> tuple[str, List[str], bool, str]:
    reasons: List[str] = []

    if is_context_only_record(stage2_record):
        reasons.append("context_layer_retained_for_background_or_secondary_support")
        return "context_only", reasons, False, "draft"

    if not guest_label:
        reasons.append("missing_guest_identity_blocks_direct_prediction_use")
        return "deferred_curation", reasons, True, "needs_review"

    if guest_count > 1:
        reasons.append("multi_guest_paper_split_into_single_guest_rows_but_requires_case_confirmation")
    if "source_record_contains_multiple_or_ambiguous_hosts" in structural_flags:
        reasons.append("host_identity_still_refers_to_multiple_or_competing_host_cases")
    if "source_record_contains_multiple_or_compound_routes" in structural_flags:
        reasons.append("route_text_combines_multiple_preparation_paths")
    if "intercalation_outcome_text_nonstandard" in structural_flags:
        reasons.append("outcome_text_needs_later_normalization")

    if reasons:
        return "deferred_curation", reasons, True, "needs_review"

    return "direct_prediction_ready", ["single_case_candidate_ready_for_downstream_normalization"], False, "draft"


def map_outcome_label(value: str) -> str:
    lowered = clean_text(value).lower()
    if lowered == "success":
        return "success"
    if lowered in {"failure", "failed"}:
        return "failure_reported"
    if lowered == "uncertain":
        return "uncertain"
    return "no_clear_evidence"


def iter_stage4_rows(
    structured_records: Sequence[Dict[str, Any]],
    chunks_by_id: Dict[str, Dict[str, Any]],
    chunks_by_paper: Dict[str, List[Dict[str, Any]]],
    stage1_index: Dict[str, Dict[str, Any]],
) -> Iterable[Dict[str, Any]]:
    row_counter = 0
    for stage2_record in structured_records:
        paper_id = clean_text(stage2_record.get("paper_id", ""))
        paper_title = clean_text(stage2_record.get("paper_title", ""))
        stage1_record = stage1_index.get(paper_id, {})

        guest_species = clean_list(stage2_record.get("guest_species", []))
        if not guest_species:
            guest_species = [""]

        supporting_chunk_ids = choose_supporting_chunk_ids(stage2_record, chunks_by_id, chunks_by_paper)
        supporting_section_types = collect_section_types(supporting_chunk_ids, chunks_by_id)
        supporting_summary = summarize_evidence(stage2_record)

        for guest_label in guest_species:
            row_counter += 1
            structural_flags = build_structural_flags(stage2_record, len(guest_species), guest_label)
            placement_layer, placement_reasons, manual_review_required, record_status = classify_placement(
                stage2_record=stage2_record,
                guest_count=len(guest_species),
                guest_label=guest_label,
                structural_flags=structural_flags,
            )
            actual_review_reasons = structural_flags + placement_reasons if manual_review_required else []
            manual_review_reason = "; ".join(actual_review_reasons)

            yield {
                "record_id": f"HXG_{row_counter:06d}",
                "paper_id": paper_id,
                "record_version": "stage4_v1",
                "record_status": record_status,
                "paper_title": paper_title,
                "doi": clean_text(stage2_record.get("doi") or stage1_record.get("doi_normalized") or stage1_record.get("doi", "")),
                "journal": clean_text(stage1_record.get("journal", "")),
                "year": stage1_record.get("year"),
                "source_database": clean_text(stage1_record.get("source_database", "")),
                "source_record_id": clean_text(stage1_record.get("source_record_id", "")),
                "supporting_chunk_ids": supporting_chunk_ids,
                "supporting_section_types": supporting_section_types,
                "supporting_quotes_summary": supporting_summary,
                "stage4_placement_layer": placement_layer,
                "stage4_placement_reasons": placement_reasons,
                "stage4_prediction_candidate": placement_layer == "direct_prediction_ready",
                "stage4_context_retained": placement_layer == "context_only",
                "host_label_raw": clean_text(stage2_record.get("host_material", "")),
                "host_family_normalized": "",
                "host_composition_normalized": clean_text(stage2_record.get("host_composition", "")),
                "divalent_metal": "",
                "trivalent_metal": "",
                "host_m2_m3_ratio_text": clean_text(stage2_record.get("molar_ratio", "")),
                "host_m2_m3_ratio_numeric": None,
                "host_initial_interlayer_anion": "",
                "host_initial_basal_spacing_nm": None,
                "host_crystallinity_note": "",
                "host_morphology_note": "",
                "host_identity_confidence": "low",
                "host_descriptor_source": "stage2_text",
                "guest_label_raw": guest_label,
                "guest_name_normalized": "",
                "guest_aliases": [],
                "guest_formula": "",
                "guest_smiles": "",
                "guest_inchi_key": "",
                "guest_charge_text": clean_text(stage2_record.get("guest_role", "")),
                "guest_formal_charge": None,
                "guest_molecular_weight": None,
                "guest_heavy_atom_count": None,
                "guest_hbond_donor_count": None,
                "guest_hbond_acceptor_count": None,
                "guest_rotatable_bond_count": None,
                "guest_ring_count": None,
                "guest_aromatic_ring_count": None,
                "guest_tpsa": None,
                "guest_logp": None,
                "guest_carboxylate_count": None,
                "guest_sulfonate_count": None,
                "guest_phosphate_count": None,
                "guest_hydroxyl_count": None,
                "guest_amine_count": None,
                "guest_amide_count": None,
                "guest_max_length_angstrom": None,
                "guest_min_width_angstrom": None,
                "guest_estimated_volume": None,
                "guest_dipole_moment": None,
                "guest_partial_charge_summary": "",
                "guest_homo_lumo_gap_proxy": None,
                "guest_identity_confidence": "low" if guest_label else "low",
                "guest_structure_status": "unresolved",
                "guest_descriptor_level": "basic",
                "guest_descriptor_source": "manual_entry",
                "route_label_raw": clean_text(stage2_record.get("intercalation_route", "")),
                "route_class": "",
                "route_subtype": "",
                "condition_pH_text": clean_text(stage2_record.get("pH", "")),
                "condition_pH_numeric": None,
                "condition_temperature_text": clean_text(stage2_record.get("temperature", "")),
                "condition_temperature_c": None,
                "condition_time_text": clean_text(stage2_record.get("time", "")),
                "condition_time_hours": None,
                "condition_solvent": clean_text(stage2_record.get("solvent", "")),
                "condition_guest_loading_text": clean_text(stage2_record.get("guest_loading", "")),
                "condition_atmosphere": "",
                "condition_post_treatment": clean_text(stage2_record.get("aging_or_hydrothermal_condition", "")),
                "condition_extraction_confidence": "medium",
                "condition_missingness_note": "",
                "intercalation_outcome_label": map_outcome_label(clean_text(stage2_record.get("intercalation_success", ""))),
                "intercalation_success_score": None,
                "xrd_evidence_present": "xrd" in clean_text(" ".join(clean_list(stage2_record.get("characterization_methods", [])))).lower(),
                "ftir_evidence_present": "ft-ir" in clean_text(" ".join(clean_list(stage2_record.get("characterization_methods", [])))).lower() or "ftir" in clean_text(" ".join(clean_list(stage2_record.get("characterization_methods", [])))).lower(),
                "elemental_analysis_evidence_present": "elemental" in clean_text(" ".join(clean_list(stage2_record.get("characterization_methods", [])))).lower() or "chns" in clean_text(" ".join(clean_list(stage2_record.get("characterization_methods", [])))).lower(),
                "thermal_analysis_evidence_present": any(
                    token in clean_text(" ".join(clean_list(stage2_record.get("characterization_methods", [])))).lower()
                    for token in ("tga", "tg", "dtg", "thermal")
                ),
                "microscopy_evidence_present": any(
                    token in clean_text(" ".join(clean_list(stage2_record.get("characterization_methods", [])))).lower()
                    for token in ("sem", "tem", "hrtem", "afm")
                ),
                "spectroscopy_other_evidence_present": any(
                    token in clean_text(" ".join(clean_list(stage2_record.get("characterization_methods", [])))).lower()
                    for token in ("xps", "raman", "uv", "nmr")
                ),
                "basal_spacing_change_reported": bool(clean_text(stage2_record.get("basal_spacing_or_d003", ""))),
                "initial_basal_spacing_nm": None,
                "final_basal_spacing_nm": None,
                "basal_spacing_delta_nm": None,
                "orientation_or_arrangement_note": clean_text(stage2_record.get("mechanistic_interpretation", "")),
                "evidence_strength": "moderate" if clean_text(stage2_record.get("intercalation_evidence", "")) else "weak",
                "evidence_summary": clean_text(stage2_record.get("intercalation_evidence", "")),
                "outcome_label_source": "stage2_extraction",
                "descriptor_vector_ready": False,
                "similarity_index_ready": False,
                "training_row_eligible": False,
                "training_exclusion_reason": "stage4_record_builder_only_creates_candidate_rows",
                "manual_review_required": manual_review_required,
                "manual_review_reason": manual_review_reason,
                "notes": clean_text(stage2_record.get("notes", "")),
                "stage2_source_record_id": clean_text(stage2_record.get("record_id", "")),
                "stage2_linked_chunk_ids": clean_list(stage2_record.get("linked_chunk_ids", [])),
                "stage2_guest_species_all": guest_species,
                "stage2_characterization_methods": clean_list(stage2_record.get("characterization_methods", [])),
                "stage2_synthesis_method": clean_text(stage2_record.get("synthesis_method", "")),
                "stage2_intercalation_evidence": clean_text(stage2_record.get("intercalation_evidence", "")),
                "stage2_basal_spacing_or_d003": clean_text(stage2_record.get("basal_spacing_or_d003", "")),
                "stage2_confidence": stage2_record.get("confidence"),
            }


def write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_report(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    review_needed = sum(1 for record in records if record.get("manual_review_required"))
    multi_guest_rows = sum(1 for record in records if "source_record_contains_multiple_guest_species" in clean_text(record.get("manual_review_reason", "")))
    return {
        "candidate_row_count": len(records),
        "manual_review_required_count": review_needed,
        "multi_guest_review_rows": multi_guest_rows,
        "direct_prediction_ready_count": sum(1 for record in records if record.get("stage4_placement_layer") == "direct_prediction_ready"),
        "deferred_curation_count": sum(1 for record in records if record.get("stage4_placement_layer") == "deferred_curation"),
        "context_only_count": sum(1 for record in records if record.get("stage4_placement_layer") == "context_only"),
        "training_eligible_count": sum(1 for record in records if record.get("training_row_eligible")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Stage 4 candidate host-guest rows from Stage 2 structured extraction outputs.")
    parser.add_argument("--structured-jsonl", default=DEFAULT_STRUCTURED_PATH, help="Path to Stage 2 structured experiments JSONL.")
    parser.add_argument("--chunks-jsonl", default=DEFAULT_CHUNKS_PATH, help="Path to Stage 2 evidence chunks JSONL.")
    parser.add_argument("--stage1-json", default=DEFAULT_STAGE1_PATH, help="Optional Stage 1 filtered records JSON for provenance enrichment.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="Output JSONL path for Stage 4 candidate rows.")
    parser.add_argument("--report", default=DEFAULT_REPORT_PATH, help="Optional report JSON path.")
    args = parser.parse_args()

    structured_records = load_jsonl(Path(args.structured_jsonl))
    chunk_records = load_jsonl(Path(args.chunks_jsonl))
    stage1_records = []
    stage1_path = Path(args.stage1_json)
    if stage1_path.exists():
        loaded = load_json(stage1_path)
        if isinstance(loaded, list):
            stage1_records = loaded

    chunks_by_id, chunks_by_paper = build_chunk_indexes(chunk_records)
    stage1_index = build_stage1_index(stage1_records)

    candidate_rows = list(
        iter_stage4_rows(
            structured_records=structured_records,
            chunks_by_id=chunks_by_id,
            chunks_by_paper=chunks_by_paper,
            stage1_index=stage1_index,
        )
    )
    write_jsonl(Path(args.output), candidate_rows)

    report = build_report(candidate_rows)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"output": args.output, "report": args.report, **report}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
