from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def normalize_openalex_record(record: Dict[str, Any]) -> Dict[str, Any]:
    doi = record.get("doi") or ""
    title = record.get("display_name") or record.get("title") or ""
    authors = ", ".join(_extract_openalex_authors(record.get("authorships", [])))
    abstract = _decode_openalex_abstract(record.get("abstract_inverted_index"))
    primary_location = record.get("primary_location") or {}
    source = primary_location.get("source") or {}
    open_access = record.get("open_access") or {}

    return {
        "paper_id": "",
        "title": title,
        "authors": authors,
        "document_type": record.get("type", "") or "",
        "journal": source.get("display_name", "") or "",
        "publisher": source.get("host_organization_name", "") or "",
        "impact_factor": None,
        "year": record.get("publication_year"),
        "publication_date": record.get("publication_date", "") or "",
        "doi": doi,
        "doi_normalized": _normalize_doi(doi),
        "abstract": abstract,
        "keywords": "",
        "source_url": record.get("id", "") or "",
        "open_access_url": open_access.get("oa_url", "") or "",
        "citation_count": record.get("cited_by_count"),
        "citation_source": "openalex",
        "source_database": "openalex",
        "source_record_id": record.get("id", "") or "",
        "retrieved_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "pdf_available": bool(open_access.get("oa_url")),
        "pdf_file_path": "",
        "pdf_status": "unknown",
        "notes": "",
    }


def _extract_openalex_authors(authorships: List[Dict[str, Any]]) -> List[str]:
    authors: List[str] = []
    for authorship in authorships:
        author = authorship.get("author") or {}
        display_name = author.get("display_name")
        if isinstance(display_name, str) and display_name.strip():
            authors.append(display_name.strip())
    return authors


def _decode_openalex_abstract(abstract_inverted_index: Optional[Dict[str, List[int]]]) -> str:
    if not abstract_inverted_index:
        return ""

    position_to_word: Dict[int, str] = {}
    for word, positions in abstract_inverted_index.items():
        for position in positions:
            position_to_word[position] = word

    ordered_positions = sorted(position_to_word.keys())
    return " ".join(position_to_word[position] for position in ordered_positions)


def _normalize_doi(doi: str) -> str:
    normalized = str(doi or "").strip().lower()
    normalized = normalized.replace("https://doi.org/", "")
    normalized = normalized.replace("http://doi.org/", "")
    normalized = normalized.replace("doi:", "")
    return normalized.strip()
