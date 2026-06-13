from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


RESEARCH_PROFILE_SCHEMA: Dict[str, str] = {
    "research_goal": "string",
    "core_material_terms": "list[string]",
    "host_system_terms": "list[string]",
    "guest_terms": "list[string]",
    "process_terms": "list[string]",
    "target_result_terms": "list[string]",
    "application_terms": "list[string]",
    "must_include_terms": "list[string]",
    "optional_terms": "list[string]",
    "exclusion_terms": "list[string]",
    "preferred_year_start": "int",
    "preferred_year_end": "int",
    "candidate_pool_size": "int",
    "selected_archive_size": "int",
    "ranking_weights": "dict[str, float]",
}


def get_research_profile_schema() -> Dict[str, str]:
    return deepcopy(RESEARCH_PROFILE_SCHEMA)


def validate_research_profile(profile: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(profile, dict):
        raise TypeError("Research profile must be a dictionary.")

    missing_fields = [field for field in RESEARCH_PROFILE_SCHEMA if field not in profile]
    if missing_fields:
        raise ValueError(
            f"Research profile is missing required fields: {', '.join(missing_fields)}"
        )

    list_fields = [
        "core_material_terms",
        "host_system_terms",
        "guest_terms",
        "process_terms",
        "target_result_terms",
        "application_terms",
        "must_include_terms",
        "optional_terms",
        "exclusion_terms",
    ]

    for field in list_fields:
        value = profile[field]
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise TypeError(f"Field '{field}' must be a list of strings.")

    integer_fields = [
        "preferred_year_start",
        "preferred_year_end",
        "candidate_pool_size",
        "selected_archive_size",
    ]
    for field in integer_fields:
        if not isinstance(profile[field], int):
            raise TypeError(f"Field '{field}' must be an integer.")

    ranking_weights = profile["ranking_weights"]
    if not isinstance(ranking_weights, dict):
        raise TypeError("Field 'ranking_weights' must be a dictionary.")

    required_weight_fields = [
        "relevance",
        "paper_quality",
        "citation_impact",
        "freshness",
    ]
    for field in required_weight_fields:
        if field not in ranking_weights:
            raise ValueError(f"ranking_weights is missing '{field}'.")
        if not isinstance(ranking_weights[field], (int, float)):
            raise TypeError(f"ranking_weights['{field}'] must be a number.")

    return deepcopy(profile)


def generate_search_queries(profile: Dict[str, Any]) -> List[str]:
    validated_profile = validate_research_profile(profile)

    raw_queries = [
        _join_terms(
            [
                _first_or_empty(validated_profile["core_material_terms"]),
                _first_or_empty(validated_profile["guest_terms"]),
                _first_or_empty(validated_profile["process_terms"]),
            ]
        ),
        _join_terms(
            [
                _first_or_empty(validated_profile["host_system_terms"]),
                _first_or_empty(validated_profile["guest_terms"]),
                _first_or_empty(validated_profile["target_result_terms"]),
            ]
        ),
        _join_terms(
            [
                _second_or_empty(validated_profile["host_system_terms"]),
                _second_or_empty(validated_profile["process_terms"]),
                _second_or_empty(validated_profile["guest_terms"]),
            ]
        ),
    ]

    return [query for query in raw_queries if query]


def build_query_plan(
    user_request: str,
    profile: Dict[str, Any],
    queries: List[str],
) -> Dict[str, Any]:
    return {
        "stage": "stage_1",
        "user_request": user_request,
        "research_profile": validate_research_profile(profile),
        "queries": list(queries),
        "query_count": len(queries),
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "notes": [
            "This file stores the structured query plan for Stage 1.",
            "The research profile must come from an explicit upstream step.",
        ],
    }


def ensure_output_dir(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _first_or_empty(values: List[str]) -> str:
    return values[0] if values else ""


def _second_or_empty(values: List[str]) -> str:
    return values[1] if len(values) > 1 else ""


def _join_terms(values: List[str]) -> str:
    return " ".join(value.strip() for value in values if value and value.strip())
