from __future__ import annotations

from typing import Any, Dict, List


def select_top_archive(
    ranked_records: List[Dict[str, Any]],
    archive_size: int,
) -> List[Dict[str, Any]]:
    archive_records: List[Dict[str, Any]] = []

    for index, record in enumerate(ranked_records[:archive_size], start=1):
        archived_record = dict(record)
        archived_record["archive_rank"] = index
        archived_record["manual_decision"] = "keep"
        archived_record["user_note"] = ""
        archive_records.append(archived_record)

    return archive_records
