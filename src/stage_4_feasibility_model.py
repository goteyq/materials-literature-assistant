from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

try:
    from src.stage_4_precedent_retriever import (
        build_result_payload,
        load_json,
        load_query_record,
        retrieve_similar_cases,
    )
except ModuleNotFoundError:
    from stage_4_precedent_retriever import (
        build_result_payload,
        load_json,
        load_query_record,
        retrieve_similar_cases,
    )


DEFAULT_MANIFEST_PATH = "outputs/stage_4/stage_4_precedent_index_manifest.json"
DEFAULT_PRIMARY_INDEX_PATH = "outputs/stage_4/stage_4_precedent_index_primary.json"
DEFAULT_SECONDARY_INDEX_PATH = "outputs/stage_4/stage_4_precedent_index_secondary.json"
DEFAULT_QUERY_SOURCE_PATH = "outputs/stage_4/stage_4_host_featured_records.jsonl"
DEFAULT_OUTPUT_PATH = "outputs/stage_4/stage_4_feasibility_result.json"


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def outcome_numeric(outcome_label: str) -> float:
    lowered = clean_text(outcome_label).lower()
    if lowered == "success":
        return 1.0
    if lowered == "uncertain":
        return 0.55
    if lowered == "failure_reported":
        return 0.05
    return 0.25


def evidence_numeric(evidence_strength: str) -> float:
    lowered = clean_text(evidence_strength).lower()
    if lowered == "strong":
        return 1.0
    if lowered == "moderate":
        return 0.72
    return 0.4


def guest_descriptor_completeness(query_record: Dict[str, Any]) -> float:
    fields = [
        "guest_molecular_weight",
        "guest_tpsa",
        "guest_logp",
        "guest_hbond_donor_count",
        "guest_hbond_acceptor_count",
        "guest_rotatable_bond_count",
        "guest_ring_count",
    ]
    available = 0
    for field in fields:
        if query_record.get(field) not in (None, ""):
            available += 1
    return available / len(fields)


def aggregate_similarity_support(similar_cases: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    if not similar_cases:
        return {
            "weighted_support": 0.0,
            "mean_similarity": 0.0,
            "top_similarity": 0.0,
            "agreement_ratio": 0.0,
        }

    weighted_numerator = 0.0
    weighted_denominator = 0.0
    success_weight = 0.0
    for case in similar_cases:
        similarity = float(case.get("similarity_score", 0.0))
        metadata = case.get("metadata", {})
        evidence_weight = evidence_numeric(metadata.get("evidence_strength", "weak"))
        outcome_weight = outcome_numeric(metadata.get("intercalation_outcome_label", "no_clear_evidence"))
        combined_weight = similarity * evidence_weight
        weighted_numerator += combined_weight * outcome_weight
        weighted_denominator += combined_weight
        if clean_text(metadata.get("intercalation_outcome_label", "")).lower() == "success":
            success_weight += combined_weight

    weighted_support = weighted_numerator / weighted_denominator if weighted_denominator else 0.0
    mean_similarity = sum(float(case.get("similarity_score", 0.0)) for case in similar_cases) / len(similar_cases)
    top_similarity = max(float(case.get("similarity_score", 0.0)) for case in similar_cases)
    agreement_ratio = success_weight / weighted_denominator if weighted_denominator else 0.0
    return {
        "weighted_support": weighted_support,
        "mean_similarity": mean_similarity,
        "top_similarity": top_similarity,
        "agreement_ratio": agreement_ratio,
    }


def compute_feasibility_score(query_record: Dict[str, Any], similar_cases: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    support = aggregate_similarity_support(similar_cases)
    descriptor_completeness = guest_descriptor_completeness(query_record)

    base_score = 0.65 * support["weighted_support"] + 0.2 * clamp(support["top_similarity"]) + 0.15 * descriptor_completeness
    coverage_penalty = 0.0
    if len(similar_cases) < 3:
        coverage_penalty += 0.08
    if support["mean_similarity"] < 0.6:
        coverage_penalty += 0.08
    if support["agreement_ratio"] < 0.55:
        coverage_penalty += 0.06

    final_score = clamp(base_score - coverage_penalty)
    confidence = clamp(
        0.45 * min(len(similar_cases), 5) / 5.0
        + 0.35 * clamp(support["mean_similarity"])
        + 0.20 * support["agreement_ratio"]
        - coverage_penalty / 2.0
    )
    return {
        "feasibility_score": round(final_score, 6),
        "feasibility_confidence": round(confidence, 6),
        "support_weighted_outcome": round(support["weighted_support"], 6),
        "support_mean_similarity": round(support["mean_similarity"], 6),
        "support_top_similarity": round(support["top_similarity"], 6),
        "support_agreement_ratio": round(support["agreement_ratio"], 6),
        "descriptor_completeness": round(descriptor_completeness, 6),
    }


def map_feasibility_label(score: float) -> str:
    if score >= 0.7:
        return "likely"
    if score >= 0.42:
        return "uncertain"
    return "unlikely"


def build_result(query_record: Dict[str, Any], similar_cases: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    retrieval_block = build_result_payload(query_record, similar_cases)
    score_block = compute_feasibility_score(query_record, similar_cases)
    return {
        **retrieval_block,
        "feasibility_score": score_block["feasibility_score"],
        "feasibility_label": map_feasibility_label(score_block["feasibility_score"]),
        "feasibility_confidence": score_block["feasibility_confidence"],
        "diagnostics": {
            "support_weighted_outcome": score_block["support_weighted_outcome"],
            "support_mean_similarity": score_block["support_mean_similarity"],
            "support_top_similarity": score_block["support_top_similarity"],
            "support_agreement_ratio": score_block["support_agreement_ratio"],
            "descriptor_completeness": score_block["descriptor_completeness"],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Estimate Stage 4 feasibility from precedent retrieval support.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST_PATH, help="Path to precedent index manifest JSON.")
    parser.add_argument("--primary-index", default=DEFAULT_PRIMARY_INDEX_PATH, help="Path to primary precedent index JSON.")
    parser.add_argument("--secondary-index", default=DEFAULT_SECONDARY_INDEX_PATH, help="Path to secondary precedent index JSON.")
    parser.add_argument("--query-source", default=DEFAULT_QUERY_SOURCE_PATH, help="Source JSONL path when using --query-record-id.")
    parser.add_argument("--query-record-id", default="", help="Existing Stage 4 record ID to use as feasibility query.")
    parser.add_argument("--query-json", default="", help="Path to a JSON file containing a record-like query payload.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of similar cases to use.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="Output JSON path for feasibility result.")
    args = parser.parse_args()

    manifest = load_json(Path(args.manifest))
    feature_names = manifest.get("feature_names", [])
    primary_index = load_json(Path(args.primary_index))
    secondary_index = load_json(Path(args.secondary_index))
    query_record = load_query_record(args)

    similar_cases = retrieve_similar_cases(
        query_record=query_record,
        feature_names=feature_names,
        primary_entries=primary_index.get("entries", []),
        secondary_entries=secondary_index.get("entries", []),
        top_k=args.top_k,
    )
    result = build_result(query_record, similar_cases)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "output": args.output,
                "feasibility_score": result["feasibility_score"],
                "feasibility_label": result["feasibility_label"],
                "feasibility_confidence": result["feasibility_confidence"],
                "similar_case_count": result["similar_case_count"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
