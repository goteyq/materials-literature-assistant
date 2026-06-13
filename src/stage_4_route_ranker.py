from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

try:
    from src.stage_4_feasibility_model import build_result as build_feasibility_result, clean_text
    from src.stage_4_precedent_retriever import load_json, load_query_record, retrieve_similar_cases
except ModuleNotFoundError:
    from stage_4_feasibility_model import build_result as build_feasibility_result, clean_text
    from stage_4_precedent_retriever import load_json, load_query_record, retrieve_similar_cases


DEFAULT_MANIFEST_PATH = "outputs/stage_4/stage_4_precedent_index_manifest.json"
DEFAULT_PRIMARY_INDEX_PATH = "outputs/stage_4/stage_4_precedent_index_primary.json"
DEFAULT_SECONDARY_INDEX_PATH = "outputs/stage_4/stage_4_precedent_index_secondary.json"
DEFAULT_QUERY_SOURCE_PATH = "outputs/stage_4/stage_4_host_featured_records.jsonl"
DEFAULT_OUTPUT_PATH = "outputs/stage_4/stage_4_route_ranking_result.json"


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def evidence_weight(evidence_strength: str) -> float:
    lowered = clean_text(evidence_strength).lower()
    if lowered == "strong":
        return 1.0
    if lowered == "moderate":
        return 0.72
    return 0.45


def normalize_route_label(metadata: Dict[str, Any]) -> str:
    route_class = clean_text(metadata.get("route_class", ""))
    route_label = clean_text(metadata.get("route_label_raw", ""))
    if route_class:
        return route_class
    if not route_label:
        return "unspecified"

    lowered = route_label.lower()
    if "ion exchange" in lowered or "anion exchange" in lowered:
        return "ion_exchange"
    if "reconstruction" in lowered or "memory effect" in lowered:
        return "reconstruction"
    if "co-precipitation" in lowered or "coprecipitation" in lowered:
        return "coprecipitation"
    if "hydrothermal" in lowered:
        return "hydrothermal_assisted"
    if "adsorption" in lowered:
        return "adsorption_or_surface_loading"
    return route_label


def rank_routes(feasibility_result: Dict[str, Any]) -> Dict[str, Any]:
    similar_cases = feasibility_result.get("similar_cases", [])
    feasibility_score = float(feasibility_result.get("feasibility_score", 0.0))

    route_buckets: Dict[str, Dict[str, Any]] = {}
    for case in similar_cases:
        metadata = case.get("metadata", {})
        route_key = normalize_route_label(metadata)
        similarity = float(case.get("similarity_score", 0.0))
        outcome = clean_text(metadata.get("intercalation_outcome_label", "")).lower()
        strength = evidence_weight(metadata.get("evidence_strength", "weak"))

        route_entry = route_buckets.setdefault(
            route_key,
            {
                "route_label": route_key,
                "weighted_score_sum": 0.0,
                "support_case_count": 0,
                "success_case_count": 0,
                "case_ids": [],
                "evidence_strengths": [],
            },
        )

        contribution = similarity * strength
        if outcome == "success":
            contribution *= 1.0
            route_entry["success_case_count"] += 1
        elif outcome == "no_clear_evidence":
            contribution *= 0.55
        elif outcome == "failure_reported":
            contribution *= 0.15
        else:
            contribution *= 0.7

        route_entry["weighted_score_sum"] += contribution
        route_entry["support_case_count"] += 1
        route_entry["case_ids"].append(clean_text(case.get("record_id", "")))
        route_entry["evidence_strengths"].append(clean_text(metadata.get("evidence_strength", "")))

    ranked_routes: List[Dict[str, Any]] = []
    for route_key, route_entry in route_buckets.items():
        support_case_count = route_entry["support_case_count"]
        success_ratio = route_entry["success_case_count"] / support_case_count if support_case_count else 0.0
        normalized_score = clamp(route_entry["weighted_score_sum"] / max(1.0, len(similar_cases)))
        if feasibility_score < 0.42:
            normalized_score *= 0.6
        elif feasibility_score < 0.7:
            normalized_score *= 0.82

        if success_ratio >= 0.8 and support_case_count >= 2:
            rationale = "supported by multiple similar successful precedents"
        elif success_ratio >= 0.5:
            rationale = "supported by at least one closely related successful precedent"
        else:
            rationale = "route appears in similar cases but with limited high-confidence support"

        ranked_routes.append(
            {
                "route_label": route_key,
                "route_score": round(normalized_score, 6),
                "support_case_count": support_case_count,
                "success_case_count": route_entry["success_case_count"],
                "success_ratio": round(success_ratio, 6),
                "supporting_case_ids": route_entry["case_ids"],
                "rationale": rationale,
            }
        )

    ranked_routes.sort(key=lambda item: (-item["route_score"], -item["support_case_count"], item["route_label"]))
    route_confidence = clamp(
        0.55 * float(feasibility_result.get("feasibility_confidence", 0.0))
        + 0.45 * (ranked_routes[0]["success_ratio"] if ranked_routes else 0.0)
    )
    return {
        "route_rankings": ranked_routes,
        "route_top_choice": ranked_routes[0]["route_label"] if ranked_routes else "",
        "route_confidence": round(route_confidence, 6),
    }


def build_result(feasibility_result: Dict[str, Any]) -> Dict[str, Any]:
    route_block = rank_routes(feasibility_result)
    return {**feasibility_result, **route_block}


def main() -> int:
    parser = argparse.ArgumentParser(description="Rank plausible Stage 4 synthesis routes from similar precedent support.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST_PATH, help="Path to precedent index manifest JSON.")
    parser.add_argument("--primary-index", default=DEFAULT_PRIMARY_INDEX_PATH, help="Path to primary precedent index JSON.")
    parser.add_argument("--secondary-index", default=DEFAULT_SECONDARY_INDEX_PATH, help="Path to secondary precedent index JSON.")
    parser.add_argument("--query-source", default=DEFAULT_QUERY_SOURCE_PATH, help="Source JSONL path when using --query-record-id.")
    parser.add_argument("--query-record-id", default="", help="Existing Stage 4 record ID to use as route-ranking query.")
    parser.add_argument("--query-json", default="", help="Path to a JSON file containing a record-like query payload.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of similar cases to use.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="Output JSON path for route ranking result.")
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
    feasibility_result = build_feasibility_result(query_record, similar_cases)
    result = build_result(feasibility_result)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "output": args.output,
                "route_top_choice": result["route_top_choice"],
                "route_confidence": result["route_confidence"],
                "ranked_route_count": len(result["route_rankings"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
