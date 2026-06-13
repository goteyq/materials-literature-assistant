from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import fitz
try:
    from src.text_cleaning import clean_text_for_display
except ModuleNotFoundError:
    from text_cleaning import clean_text_for_display


SECTION_PATTERNS = [
    r"abstract",
    r"keywords?",
    r"introduction",
    r"experimental",
    r"materials and methods",
    r"methods",
    r"results and discussion",
    r"results",
    r"discussion",
    r"conclusion[s]?",
]
BODY_START_PATTERNS = [
    r"abstract",
    r"summary",
    r"keywords?",
    r"introduction",
]
BODY_STOP_PATTERNS = [
    r"acknowledg(?:e)?ments?",
    r"references",
    r"bibliography",
    r"declaration of conflicting interests?",
    r"conflicts? of interest",
    r"competing interests?",
    r"author contributions?",
    r"supporting information",
    r"supplementary (?:information|material|materials)",
    r"associated content",
    r"data availability",
    r"funding",
    r"appendix",
]
FIGURE_CAPTION_PATTERN = re.compile(r"^(figure|fig\.)\s*\d+[\.:]?\s*(.*)$", re.IGNORECASE)
TABLE_CAPTION_PATTERN = re.compile(r"^table\s*\d+[\.:]?\s*(.*)$", re.IGNORECASE)
SECTION_HEADER_REGEX = re.compile(
    r"^(?:" + "|".join(SECTION_PATTERNS) + r")$",
    re.IGNORECASE,
)
BODY_START_REGEX = re.compile(r"^(?:" + "|".join(BODY_START_PATTERNS) + r")$", re.IGNORECASE)
BODY_STOP_REGEX = re.compile(r"^(?:" + "|".join(BODY_STOP_PATTERNS) + r")$", re.IGNORECASE)
NOISE_LINE_PATTERNS = [
    re.compile(r"^page \d+ of \d+$", re.IGNORECASE),
    re.compile(r"^page \d+$", re.IGNORECASE),
    re.compile(r"^paper$", re.IGNORECASE),
    re.compile(r"^[a-z].+ accepted manuscript$", re.IGNORECASE),
    re.compile(r"^[a-z].+ submitted manuscript$", re.IGNORECASE),
    re.compile(r"^[a-z].+ preprint$", re.IGNORECASE),
    re.compile(r"^j\. name\., .+$", re.IGNORECASE),
    re.compile(r"^www\.[a-z0-9.-]+/?$", re.IGNORECASE),
    re.compile(r"^[a-z].+\|\s*\d+$", re.IGNORECASE),
    re.compile(r"^view article online$", re.IGNORECASE),
    re.compile(r"^view journal$", re.IGNORECASE),
    re.compile(r"^please do not adjust margins$", re.IGNORECASE),
    re.compile(r"^published on .+$", re.IGNORECASE),
    re.compile(r"^downloaded by .+$", re.IGNORECASE),
    re.compile(r"^this journal is .+$", re.IGNORECASE),
    re.compile(r"^the author\(s\) \d{4}.+$", re.IGNORECASE),
    re.compile(r"^address correspondence to .+$", re.IGNORECASE),
    re.compile(r"^received: .+$", re.IGNORECASE),
    re.compile(r"^revised: .+$", re.IGNORECASE),
    re.compile(r"^accepted: .+$", re.IGNORECASE),
    re.compile(r"^doi:\s*10\.\S+$", re.IGNORECASE),
    re.compile(r"^https?://doi\.org/10\.\S+$", re.IGNORECASE),
]


def load_archive_index(archive_path: Path) -> Dict[str, Dict[str, Any]]:
    archive_records = json.loads(archive_path.read_text(encoding="utf-8"))
    return {
        str(record.get("paper_id", "")).strip(): record
        for record in archive_records
        if str(record.get("paper_id", "")).strip()
    }


def parse_pdf_collection(
    pdf_dir: Path,
    archive_index: Dict[str, Dict[str, Any]],
    md_output_dir: Path,
    json_output_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    parse_results: List[Dict[str, Any]] = []
    parsed_papers: List[Dict[str, Any]] = []

    md_output_dir.mkdir(parents=True, exist_ok=True)
    json_output_dir.mkdir(parents=True, exist_ok=True)

    for pdf_path in sorted(pdf_dir.glob("PAPER_*.pdf")):
        paper_id = pdf_path.stem
        archive_record = archive_index.get(paper_id, {})
        parsed = parse_single_pdf(pdf_path, paper_id, archive_record)
        parsed_papers.append(parsed)

        md_path = md_output_dir / f"{paper_id}.md"
        json_path = json_output_dir / f"{paper_id}.json"
        md_path.write_text(build_markdown_output(parsed), encoding="utf-8")
        json_path.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")

        parse_results.append(build_parse_report_row(parsed, pdf_path.name))

    return parsed_papers, parse_results


def parse_single_pdf(
    pdf_path: Path,
    paper_id: str,
    archive_record: Dict[str, Any],
) -> Dict[str, Any]:
    warnings: List[str] = []

    try:
        document = fitz.open(pdf_path)
    except Exception as exc:
        return {
            "paper_id": paper_id,
            "title": archive_record.get("title", ""),
            "doi": archive_record.get("doi_normalized") or archive_record.get("doi", ""),
            "source_pdf": pdf_path.name,
            "parse_status": "failed",
            "pages": [],
            "sections": [],
            "figures": [],
            "tables": [],
            "warnings": [f"open_failed:{exc}"],
        }

    with document:
        raw_pages = extract_pages(document)
        pages = extract_body_pages(raw_pages)
        figures = extract_figure_captions(pages)
        tables = extract_table_captions(pages)
        sections = split_sections(pages)
        title = clean_text_for_display(archive_record.get("title", "") or infer_title_from_first_page(raw_pages))
        doi = clean_text_for_display(archive_record.get("doi_normalized") or archive_record.get("doi", ""))

        if not pages:
            warnings.append("no_body_text_detected")
        if not sections:
            warnings.append("no_sections_detected")
        if not figures:
            warnings.append("no_figure_captions_detected")
        if not tables:
            warnings.append("no_table_captions_detected")

        return {
            "paper_id": paper_id,
            "title": title,
            "doi": doi,
            "source_pdf": pdf_path.name,
            "parse_status": "success",
            "pages": pages,
            "sections": sections,
            "figures": figures,
            "tables": tables,
            "warnings": warnings,
        }


def extract_pages(document: fitz.Document) -> List[Dict[str, Any]]:
    pages: List[Dict[str, Any]] = []
    for page_number in range(document.page_count):
        page = document.load_page(page_number)
        text = page.get_text("text")
        pages.append(
            {
                "page_number": page_number + 1,
                "text": _clean_text(text),
            }
        )
    return pages


def extract_body_pages(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    body_pages: List[Dict[str, Any]] = []
    body_started = False
    body_stopped = False

    for page in pages:
        if body_stopped:
            break

        kept_lines: List[str] = []
        lines = [line.strip() for line in page["text"].splitlines() if line.strip()]

        for line in lines:
            normalized_line = _normalize_heading_candidate(line)

            if _is_noise_line(line):
                continue

            if not body_started and normalized_line and BODY_START_REGEX.match(normalized_line):
                body_started = True

            if body_started and normalized_line and BODY_STOP_REGEX.match(normalized_line):
                body_stopped = True
                break

            if body_started:
                kept_lines.append(line)

        if kept_lines:
            body_pages.append(
                {
                    "page_number": page["page_number"],
                    "text": "\n".join(kept_lines).strip(),
                }
            )

    if body_pages:
        return body_pages

    return [
        {
            "page_number": page["page_number"],
            "text": "\n".join(
                line
                for line in page["text"].splitlines()
                if line.strip() and not _is_noise_line(line.strip())
            ).strip(),
        }
        for page in pages
    ]


def split_sections(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    sections: List[Dict[str, Any]] = []
    current_title = "Front Matter"
    current_lines: List[str] = []
    current_page_start = 1
    section_index = 1

    for page in pages:
        lines = [line.strip() for line in page["text"].splitlines() if line.strip()]
        for line in lines:
            normalized_line = _normalize_heading_candidate(line)
            if normalized_line and SECTION_HEADER_REGEX.match(normalized_line):
                if current_lines:
                    sections.append(
                        _build_section(
                            section_index,
                            current_title,
                            current_page_start,
                            page["page_number"],
                            current_lines,
                        )
                    )
                    section_index += 1
                current_title = line
                current_lines = []
                current_page_start = page["page_number"]
            else:
                current_lines.append(line)

    if current_lines:
        sections.append(
            _build_section(
                section_index,
                current_title,
                current_page_start,
                pages[-1]["page_number"] if pages else 1,
                current_lines,
            )
        )

    return sections


def extract_figure_captions(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    figures: List[Dict[str, Any]] = []
    counter = 1
    for page in pages:
        for line in page["text"].splitlines():
            line = line.strip()
            match = FIGURE_CAPTION_PATTERN.match(line)
            if match:
                figures.append(
                    {
                        "figure_id": f"FIG_{counter:04d}",
                        "caption": line,
                        "page": page["page_number"],
                    }
                )
                counter += 1
    return figures


def extract_table_captions(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    tables: List[Dict[str, Any]] = []
    counter = 1
    for page in pages:
        lines = page["text"].splitlines()
        for index, raw_line in enumerate(lines):
            line = raw_line.strip()
            match = TABLE_CAPTION_PATTERN.match(line)
            if match:
                table_text = _collect_table_block(lines, index + 1)
                tables.append(
                    {
                        "table_id": f"TAB_{counter:04d}",
                        "caption": line,
                        "page": page["page_number"],
                        "table_text": table_text,
                    }
                )
                counter += 1
    return tables


def build_markdown_output(parsed: Dict[str, Any]) -> str:
    parts: List[str] = []
    parts.append(f"# {parsed.get('title', parsed['paper_id'])}")
    parts.append("")
    parts.append(f"- Paper ID: {parsed['paper_id']}")
    parts.append(f"- DOI: {parsed.get('doi', '')}")
    parts.append(f"- Source PDF: {parsed.get('source_pdf', '')}")
    parts.append("")

    for section in parsed.get("sections", []):
        parts.append(f"## {section['section_title']}")
        parts.append("")
        parts.append(section["text"])
        parts.append("")

    if parsed.get("figures"):
        parts.append("## Figure Captions")
        parts.append("")
        for figure in parsed["figures"]:
            parts.append(f"- Page {figure['page']}: {figure['caption']}")
        parts.append("")

    if parsed.get("tables"):
        parts.append("## Table Captions")
        parts.append("")
        for table in parsed["tables"]:
            parts.append(f"### {table['caption']}")
            parts.append("")
            if table.get("table_text"):
                parts.append(table["table_text"])
                parts.append("")

    return "\n".join(parts).strip() + "\n"


def build_parse_report_row(parsed: Dict[str, Any], pdf_file_name: str) -> Dict[str, Any]:
    return {
        "paper_id": parsed.get("paper_id", ""),
        "pdf_file_name": pdf_file_name,
        "parse_status": parsed.get("parse_status", ""),
        "page_count": len(parsed.get("pages", [])),
        "section_count": len(parsed.get("sections", [])),
        "figure_caption_count": len(parsed.get("figures", [])),
        "table_caption_count": len(parsed.get("tables", [])),
        "warning_count": len(parsed.get("warnings", [])),
        "warning_message": " | ".join(parsed.get("warnings", [])),
    }


def export_parse_report_csv(report_rows: List[Dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "paper_id",
        "pdf_file_name",
        "parse_status",
        "page_count",
        "section_count",
        "figure_caption_count",
        "table_caption_count",
        "warning_count",
        "warning_message",
    ]
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report_rows)
    return output_path


def infer_title_from_first_page(pages: List[Dict[str, Any]]) -> str:
    if not pages:
        return ""
    lines = [line.strip() for line in pages[0]["text"].splitlines() if line.strip()]
    if not lines:
        return ""
    return lines[0]


def _build_section(
    section_index: int,
    section_title: str,
    page_start: int,
    page_end: int,
    lines: List[str],
) -> Dict[str, Any]:
    return {
        "section_id": f"SEC_{section_index:04d}",
        "section_title": section_title,
        "page_start": page_start,
        "page_end": page_end,
        "text": "\n".join(lines).strip(),
    }


def _collect_table_block(lines: List[str], start_index: int) -> str:
    collected: List[str] = []
    for line in lines[start_index:]:
        stripped = line.strip()
        if not stripped:
            if collected:
                break
            continue
        if FIGURE_CAPTION_PATTERN.match(stripped) or TABLE_CAPTION_PATTERN.match(stripped):
            break
        collected.append(stripped)
        if len(collected) >= 15:
            break
    return "\n".join(collected).strip()


def _normalize_heading_candidate(line: str) -> str:
    lowered = line.strip().lower().rstrip(":")
    lowered = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", lowered)
    lowered = re.sub(r"\s+", " ", lowered)
    return lowered


def _clean_text(text: str) -> str:
    text = clean_text_for_display(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _is_noise_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    return any(pattern.match(stripped) for pattern in NOISE_LINE_PATTERNS)


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse matched PDF papers into markdown and JSON.")
    parser.add_argument(
        "--archive",
        default="outputs/stage_1/stage_1_selected_archive.json",
        help="Path to the Stage 1 selected archive JSON.",
    )
    parser.add_argument(
        "--pdf-dir",
        default="PDF",
        help="Directory containing standardized PAPER_XXXX.pdf files.",
    )
    parser.add_argument(
        "--md-dir",
        default="outputs/stage_2/parsed_papers_md",
        help="Output directory for markdown files.",
    )
    parser.add_argument(
        "--json-dir",
        default="outputs/stage_2/parsed_papers_json",
        help="Output directory for parsed JSON files.",
    )
    parser.add_argument(
        "--report",
        default="outputs/stage_2/parse_report.csv",
        help="Path for parse report CSV.",
    )
    args = parser.parse_args()

    archive_index = load_archive_index(Path(args.archive))
    parsed_papers, report_rows = parse_pdf_collection(
        pdf_dir=Path(args.pdf_dir),
        archive_index=archive_index,
        md_output_dir=Path(args.md_dir),
        json_output_dir=Path(args.json_dir),
    )
    report_path = export_parse_report_csv(report_rows, Path(args.report))

    success_count = sum(1 for paper in parsed_papers if paper.get("parse_status") == "success")
    failed_count = len(parsed_papers) - success_count
    print(f"Saved parse report to: {report_path}")
    print(f"Parsed papers successfully: {success_count}")
    print(f"Failed papers: {failed_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
