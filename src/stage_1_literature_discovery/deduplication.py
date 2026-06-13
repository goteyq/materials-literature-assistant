from __future__ import annotations

from typing import Any, Dict, List


def normalize_doi(doi: str) -> str:
    if not doi:
        return ""

    normalized = doi.strip().lower()
    normalized = normalized.replace("https://doi.org/", "")
    normalized = normalized.replace("http://doi.org/", "")
    normalized = normalized.replace("doi:", "")
    return normalized.strip()


def deduplicate_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduplicated_records: List[Dict[str, Any]] = []
    seen_dois = set()

    for record in records:
        doi_normalized = normalize_doi(str(record.get("doi", "") or ""))
        record["doi_normalized"] = doi_normalized

        if doi_normalized:
            if doi_normalized in seen_dois:
                continue
            seen_dois.add(doi_normalized)

        deduplicated_records.append(record)

    return deduplicated_records
