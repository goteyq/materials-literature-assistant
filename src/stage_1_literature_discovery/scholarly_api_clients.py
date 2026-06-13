from __future__ import annotations

from typing import Any, Dict, Optional

import requests

OPENALEX_EXCLUDED_TYPES = [
    "review",
    "letter",
    "editorial",
    "commentary",
    "news",
]


def search_openalex(
    query: str,
    per_page: int = 10,
    mailto: Optional[str] = None,
    base_url: str = "https://api.openalex.org/works",
    timeout_seconds: int = 30,
) -> Dict[str, Any]:
    if not query or not query.strip():
        raise ValueError("query must not be empty.")

    excluded_type_filters = ",".join(
        f"type:!{document_type}" for document_type in OPENALEX_EXCLUDED_TYPES
    )
    params = {
        "search": query,
        "per-page": per_page,
        "filter": f"{excluded_type_filters},has_abstract:true",
    }
    if mailto:
        params["mailto"] = mailto

    response = requests.get(
        base_url,
        params=params,
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    return response.json()


def search_crossref(
    query: str,
    rows: int = 10,
    mailto: Optional[str] = None,
    base_url: str = "https://api.crossref.org/works",
    timeout_seconds: int = 30,
) -> Dict[str, Any]:
    if not query or not query.strip():
        raise ValueError("query must not be empty.")

    params = {
        "query.bibliographic": query,
        "rows": rows,
    }
    if mailto:
        params["mailto"] = mailto

    response = requests.get(
        base_url,
        params=params,
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    return response.json()
