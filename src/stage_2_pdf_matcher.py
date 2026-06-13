from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import fitz
from rapidfuzz import fuzz


DOI_TOKEN_PATTERN = re.compile(r"10\.\d{4,9}[._/A-Za-z0-9-]+", re.IGNORECASE)
NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9]+")


def load_selected_archive(archive_path: Path) -> List[Dict[str, Any]]:
    return json.loads(archive_path.read_text(encoding="utf-8"))


def match_pdfs_to_archive(
    archive_records: List[Dict[str, Any]],
    pdf_dir: Path,
) -> List[Dict[str, Any]]:
    archive_index = _build_archive_index(archive_records)
    results: List[Dict[str, Any]] = []

    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        match = _match_single_pdf(pdf_path, archive_records, archive_index)
        results.append(match)

    return results


def export_match_report_csv(results: List[Dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "pdf_file_name",
        "matched_paper_id",
        "matched_title",
        "match_status",
        "match_method",
        "match_confidence",
        "matched_doi",
        "notes",
    ]
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow({key: result.get(key, "") for key in fieldnames})
    return output_path


def export_match_report_json(results: List[Dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def _build_archive_index(archive_records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    doi_to_record: Dict[str, Dict[str, Any]] = {}
    for record in archive_records:
        doi = _normalize_doi(str(record.get("doi_normalized") or record.get("doi") or ""))
        if doi:
            doi_to_record[doi] = record
    return doi_to_record


def _match_single_pdf(
    pdf_path: Path,
    archive_records: List[Dict[str, Any]],
    archive_index: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    stem = pdf_path.stem
    normalized_filename = _normalize_text(stem)
    direct_paper_id_match = next(
        (record for record in archive_records if str(record.get("paper_id", "")).strip().lower() == stem.lower()),
        None,
    )

    if direct_paper_id_match:
        return _build_result(
            pdf_path=pdf_path,
            record=direct_paper_id_match,
            status="matched",
            method="filename_paper_id",
            confidence=1.0,
            notes="Matched directly by standardized PAPER_XXXX file name.",
        )

    doi_match = _match_by_doi(stem, archive_index)
    if doi_match:
        return _build_result(
            pdf_path=pdf_path,
            record=doi_match,
            status="matched",
            method="filename_doi",
            confidence=1.0,
            notes="Matched by DOI pattern found in file name.",
        )

    title_match = _match_by_title_text(normalized_filename, archive_records)
    if title_match and title_match["confidence"] >= 0.72:
        return _build_result(
            pdf_path=pdf_path,
            record=title_match["record"],
            status="matched",
            method="filename_title_similarity",
            confidence=title_match["confidence"],
            notes="Matched by PDF file name similarity to archive title.",
        )

    first_page_text = _extract_first_page_text(pdf_path)
    normalized_first_page = _normalize_text(first_page_text)
    first_page_match = _match_by_title_text(normalized_first_page, archive_records)
    if first_page_match and first_page_match["confidence"] >= 0.78:
        return _build_result(
            pdf_path=pdf_path,
            record=first_page_match["record"],
            status="matched",
            method="first_page_title_similarity",
            confidence=first_page_match["confidence"],
            notes="Matched by similarity between first-page text and archive title.",
        )

    return {
        "pdf_file_name": pdf_path.name,
        "matched_paper_id": "",
        "matched_title": "",
        "match_status": "unmatched",
        "match_method": "",
        "match_confidence": 0.0,
        "matched_doi": "",
        "notes": "No confident DOI or title match found.",
    }


def _match_by_doi(filename_stem: str, archive_index: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    lowered = filename_stem.lower()
    candidate_tokens = DOI_TOKEN_PATTERN.findall(lowered)
    for token in candidate_tokens:
        normalized = _normalize_doi(token.replace("_", "/"))
        if normalized in archive_index:
            return archive_index[normalized]

    lowered_no_separators = lowered.replace("_", ".").replace("-", ".")
    for doi, record in archive_index.items():
        doi_fragments = [
            doi,
            doi.replace("/", "."),
            doi.replace("/", ""),
        ]
        if any(fragment and fragment.lower() in lowered_no_separators for fragment in doi_fragments):
            return record
    return None


def _match_by_title_text(text: str, archive_records: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not text:
        return None

    best_record: Optional[Dict[str, Any]] = None
    best_score = 0.0
    for record in archive_records:
        normalized_title = _normalize_text(str(record.get("title", "")))
        if not normalized_title:
            continue
        score = fuzz.token_set_ratio(text, normalized_title) / 100.0
        if score > best_score:
            best_score = score
            best_record = record

    if not best_record:
        return None

    return {"record": best_record, "confidence": round(best_score, 3)}


def _extract_first_page_text(pdf_path: Path) -> str:
    try:
        with fitz.open(pdf_path) as document:
            if document.page_count == 0:
                return ""
            return document.load_page(0).get_text("text")
    except Exception:
        return ""


def _build_result(
    pdf_path: Path,
    record: Dict[str, Any],
    status: str,
    method: str,
    confidence: float,
    notes: str,
) -> Dict[str, Any]:
    return {
        "pdf_file_name": pdf_path.name,
        "matched_paper_id": record.get("paper_id", ""),
        "matched_title": record.get("title", ""),
        "match_status": status,
        "match_method": method,
        "match_confidence": round(confidence, 3),
        "matched_doi": record.get("doi_normalized") or record.get("doi", ""),
        "notes": notes,
    }


def _normalize_doi(doi: str) -> str:
    normalized = doi.strip().lower()
    normalized = normalized.replace("https://doi.org/", "")
    normalized = normalized.replace("http://doi.org/", "")
    normalized = normalized.replace("doi:", "")
    return normalized.strip()


def _normalize_text(text: str) -> str:
    lowered = text.lower()
    lowered = NON_ALNUM_PATTERN.sub(" ", lowered)
    return " ".join(lowered.split())


def main() -> int:
    parser = argparse.ArgumentParser(description="Match local PDF files to Stage 1 paper ids.")
    parser.add_argument(
        "--archive",
        default="outputs/stage_1/stage_1_selected_archive.json",
        help="Path to the Stage 1 selected archive JSON.",
    )
    parser.add_argument(
        "--pdf-dir",
        default="PDF",
        help="Directory containing local PDF files.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/stage_2",
        help="Directory for match reports.",
    )
    args = parser.parse_args()

    archive_path = Path(args.archive)
    pdf_dir = Path(args.pdf_dir)
    output_dir = Path(args.output_dir)

    archive_records = load_selected_archive(archive_path)
    results = match_pdfs_to_archive(archive_records, pdf_dir)

    csv_path = export_match_report_csv(results, output_dir / "pdf_match_report.csv")
    json_path = export_match_report_json(results, output_dir / "pdf_match_report.json")

    matched_count = sum(1 for result in results if result["match_status"] == "matched")
    unmatched_count = len(results) - matched_count
    print(f"Saved PDF match CSV report to: {csv_path}")
    print(f"Saved PDF match JSON report to: {json_path}")
    print(f"Matched PDFs: {matched_count}")
    print(f"Unmatched PDFs: {unmatched_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
