from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

try:
    from src.stage_4_precedent_index import build_feature_vector, clean_text, load_jsonl
except ModuleNotFoundError:
    from stage_4_precedent_index import build_feature_vector, clean_text, load_jsonl


DEFAULT_PRIMARY_INDEX_PATH = "outputs/stage_4/stage_4_precedent_index_primary.json"
DEFAULT_SECONDARY_INDEX_PATH = "outputs/stage_4/stage_4_precedent_index_secondary.json"
DEFAULT_MANIFEST_PATH = "outputs/stage_4/stage_4_precedent_index_manifest.json"
DEFAULT_QUERY_SOURCE_PATH = "outputs/stage_4/stage_4_host_featured_records.jsonl"
DEFAULT_OUTPUT_PATH = "outputs/stage_4/stage_4_precedent_retrieval_result.json"


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def compute_cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)


def find_query_record(record_id: str, source_records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    for record in source_records:
        if clean_text(record.get("record_id", "")) == record_id:
            return record
    raise ValueError(f"query_record_id_not_found: {record_id}")


def load_query_record(args: argparse.Namespace) -> Dict[str, Any]:
    if args.query_json:
        return load_json(Path(args.query_json))
    if args.query_record_id:
        source_records = load_jsonl(Path(args.query_source))
        return find_query_record(args.query_record_id, source_records)
    raise ValueError("Provide either --query-record-id or --query-json.")


def route_bonus(query_record: Dict[str, Any], candidate_metadata: Dict[str, Any]) -> float:
    query_route = clean_text(query_record.get("route_class", "")) or clean_text(query_record.get("route_label_raw", ""))
    candidate_route = clean_text(candidate_metadata.get("route_class", "")) or clean_text(candidate_metadata.get("route_label_raw", ""))
    if not query_route or not candidate_route:
        return 0.0
    if query_route.lower() == candidate_route.lower():
        return 0.04
    if query_route.lower() in candidate_route.lower() or candidate_route.lower() in query_route.lower():
        return 0.02
    return 0.0


def host_bonus(query_record: Dict[str, Any], candidate_metadata: Dict[str, Any]) -> float:
    query_pair = clean_text(query_record.get("host_metal_pair_key", ""))
    candidate_pair = clean_text(candidate_metadata.get("host_metal_pair_key", ""))
    if query_pair and candidate_pair and query_pair == candidate_pair:
        return 0.12
    query_host = clean_text(query_record.get("host_composition_normalized", ""))
    candidate_host = clean_text(candidate_metadata.get("host_composition_normalized", ""))
    if query_host and candidate_host and query_host == candidate_host:
        return 0.08
    return 0.0


def pool_multiplier(pool_name: str) -> float:
    return 1.0 if pool_name == "primary" else 0.9


def build_query_vector(query_record: Dict[str, Any], feature_names: Sequence[str]) -> List[float]:
    return build_feature_vector(query_record, feature_names)


def score_entry(query_record: Dict[str, Any], query_vector: Sequence[float], entry: Dict[str, Any]) -> Dict[str, Any]:
    cosine = compute_cosine_similarity(query_vector, entry.get("vector", []))
    metadata = entry.get("metadata", {})
    weighted = cosine * float(entry.get("retrieval_quality_weight", 1.0)) * pool_multiplier(clean_text(entry.get("pool", "")))
    total = weighted + host_bonus(query_record, metadata) + route_bonus(query_record, metadata)
    return {
        "record_id": clean_text(entry.get("record_id", "")),
        "pool": clean_text(entry.get("pool", "")),
        "similarity_score": round(total, 6),
        "cosine_similarity": round(cosine, 6),
        "retrieval_quality_weight": entry.get("retrieval_quality_weight", 1.0),
        "metadata": metadata,
    }


def retrieve_similar_cases(
    query_record: Dict[str, Any],
    feature_names: Sequence[str],
    primary_entries: Sequence[Dict[str, Any]],
    secondary_entries: Sequence[Dict[str, Any]],
    top_k: int,
) -> List[Dict[str, Any]]:
    query_vector = build_query_vector(query_record, feature_names)
    query_record_id = clean_text(query_record.get("record_id", ""))
    scored: List[Dict[str, Any]] = []
    for entry in list(primary_entries) + list(secondary_entries):
        if query_record_id and clean_text(entry.get("record_id", "")) == query_record_id:
            continue
        scored.append(score_entry(query_record, query_vector, entry))
    scored.sort(key=lambda item: (-item["similarity_score"], -item["cosine_similarity"], item["record_id"]))
    return scored[:top_k]


def build_result_payload(query_record: Dict[str, Any], similar_cases: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "query": {
            "record_id": clean_text(query_record.get("record_id", "")),
            "host_composition_normalized": clean_text(query_record.get("host_composition_normalized", "")),
            "host_metal_pair_key": clean_text(query_record.get("host_metal_pair_key", "")),
            "guest_label_raw": clean_text(query_record.get("guest_label_raw", "")),
            "guest_name_normalized": clean_text(query_record.get("guest_name_normalized", "")),
            "route_label_raw": clean_text(query_record.get("route_label_raw", "")),
            "stage4_placement_layer": clean_text(query_record.get("stage4_placement_layer", "")),
        },
        "similar_case_count": len(similar_cases),
        "similar_cases": similar_cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrieve similar Stage 4 precedent cases from primary and secondary precedent indexes.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST_PATH, help="Path to precedent index manifest JSON.")
    parser.add_argument("--primary-index", default=DEFAULT_PRIMARY_INDEX_PATH, help="Path to primary precedent index JSON.")
    parser.add_argument("--secondary-index", default=DEFAULT_SECONDARY_INDEX_PATH, help="Path to secondary precedent index JSON.")
    parser.add_argument("--query-source", default=DEFAULT_QUERY_SOURCE_PATH, help="Source JSONL path when using --query-record-id.")
    parser.add_argument("--query-record-id", default="", help="Existing Stage 4 record ID to use as retrieval query.")
    parser.add_argument("--query-json", default="", help="Path to a JSON file containing a record-like query payload.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of similar cases to return.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="Output JSON path for retrieval result.")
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
    result = build_result_payload(query_record, similar_cases)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"output": args.output, "similar_case_count": len(similar_cases)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
