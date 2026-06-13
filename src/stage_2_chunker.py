from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List


SECTION_TYPE_RULES = [
    ("abstract", ["abstract", "summary"]),
    ("introduction", ["introduction"]),
    ("methods", ["experimental", "materials and methods", "methods"]),
    ("results_discussion", ["results and discussion"]),
    ("results", ["results"]),
    ("discussion", ["discussion"]),
    ("conclusion", ["conclusion", "conclusions"]),
]

STRUCTURAL_SIGNAL_PATTERN = re.compile(
    r"\b(xrd|ftir|xps|tem|hrtem|sem|eds|edx|raman|tga|x-ray diffraction|interlayer|d003|basal spacing)\b",
    re.IGNORECASE,
)
PERFORMANCE_SIGNAL_PATTERN = re.compile(
    r"\b(overpotential|current density|retention|adsorption|release|capacity|uptake|stability|tafel|kinetic|electrolysis)\b",
    re.IGNORECASE,
)
MECHANISTIC_SIGNAL_PATTERN = re.compile(
    r"\b(mechanism|suggests|indicates|attributed to|due to|therefore|thus|because|phase transition|interpreted)\b",
    re.IGNORECASE,
)
PREPARATION_SIGNAL_PATTERN = re.compile(
    r"\b(synthesi[sz]ed|prepared|fabricated|immersing|hydrothermal|co-precipitation|ion exchange|reconstruction|dropwise|aged)\b",
    re.IGNORECASE,
)


def load_parsed_papers(parsed_json_dir: Path) -> List[Dict[str, Any]]:
    papers: List[Dict[str, Any]] = []
    for path in sorted(parsed_json_dir.glob("PAPER_*.json")):
        papers.append(json.loads(path.read_text(encoding="utf-8")))
    return papers


def build_fulltext_sections(papers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    section_records: List[Dict[str, Any]] = []
    for paper in papers:
        for section in paper.get("sections", []):
            section_records.append(
                {
                    "paper_id": paper.get("paper_id", ""),
                    "section_id": section.get("section_id", ""),
                    "section_type": classify_section_type(section.get("section_title", "")),
                    "section_title": section.get("section_title", ""),
                    "page_start": section.get("page_start"),
                    "page_end": section.get("page_end"),
                    "text": section.get("text", ""),
                    "source_pdf": paper.get("source_pdf", ""),
                }
            )
    return section_records


def build_evidence_chunks(
    section_records: List[Dict[str, Any]],
    papers: List[Dict[str, Any]],
    max_chars: int = 1800,
) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    counter = 1
    paper_index = {paper.get("paper_id", ""): paper for paper in papers}

    for section in section_records:
        for chunk_text in split_text_into_chunks(section.get("text", ""), max_chars=max_chars):
            chunk_role = classify_chunk_role(section["section_type"], chunk_text)
            chunks.append(
                {
                    "chunk_id": f"CHUNK_{counter:05d}",
                    "paper_id": section["paper_id"],
                    "section_id": section["section_id"],
                    "section_type": section["section_type"],
                    "section_title": section["section_title"],
                    "page_start": section["page_start"],
                    "page_end": section["page_end"],
                    "chunk_text": chunk_text,
                    "chunk_role": chunk_role,
                    "source_pdf": section["source_pdf"],
                    "paper_title": paper_index.get(section["paper_id"], {}).get("title", ""),
                    "doi": paper_index.get(section["paper_id"], {}).get("doi", ""),
                }
            )
            counter += 1

        for figure in paper_index.get(section["paper_id"], {}).get("figures", []):
            if section["page_start"] <= figure.get("page", 0) <= section["page_end"]:
                chunks.append(
                    {
                        "chunk_id": f"CHUNK_{counter:05d}",
                        "paper_id": section["paper_id"],
                        "section_id": section["section_id"],
                        "section_type": section["section_type"],
                        "section_title": section["section_title"],
                        "page_start": figure.get("page"),
                        "page_end": figure.get("page"),
                        "chunk_text": figure.get("caption", ""),
                        "chunk_role": "figure_caption",
                        "source_pdf": section["source_pdf"],
                        "paper_title": paper_index.get(section["paper_id"], {}).get("title", ""),
                        "doi": paper_index.get(section["paper_id"], {}).get("doi", ""),
                    }
                )
                counter += 1

        for table in paper_index.get(section["paper_id"], {}).get("tables", []):
            if section["page_start"] <= table.get("page", 0) <= section["page_end"]:
                table_text = "\n".join(
                    part for part in [table.get("caption", ""), table.get("table_text", "")] if part
                )
                chunks.append(
                    {
                        "chunk_id": f"CHUNK_{counter:05d}",
                        "paper_id": section["paper_id"],
                        "section_id": section["section_id"],
                        "section_type": section["section_type"],
                        "section_title": section["section_title"],
                        "page_start": table.get("page"),
                        "page_end": table.get("page"),
                        "chunk_text": table_text,
                        "chunk_role": "table_caption",
                        "source_pdf": section["source_pdf"],
                        "paper_title": paper_index.get(section["paper_id"], {}).get("title", ""),
                        "doi": paper_index.get(section["paper_id"], {}).get("doi", ""),
                    }
                )
                counter += 1

    return chunks


def classify_section_type(section_title: str) -> str:
    normalized = normalize_text(section_title)
    for section_type, labels in SECTION_TYPE_RULES:
        if normalized in labels:
            return section_type
    return "other"


def classify_chunk_role(section_type: str, text: str) -> str:
    if section_type == "methods" or PREPARATION_SIGNAL_PATTERN.search(text):
        return "preparation_evidence"
    if STRUCTURAL_SIGNAL_PATTERN.search(text):
        return "structural_evidence"
    if PERFORMANCE_SIGNAL_PATTERN.search(text):
        return "performance_evidence"
    if MECHANISTIC_SIGNAL_PATTERN.search(text):
        return "mechanistic_evidence"
    if section_type == "conclusion":
        return "conclusion_evidence"
    return "general_evidence"


def split_text_into_chunks(text: str, max_chars: int = 1800) -> List[str]:
    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n", text) if paragraph.strip()]
    if not paragraphs:
        paragraphs = [line.strip() for line in text.splitlines() if line.strip()]

    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for paragraph in paragraphs:
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        if not paragraph:
            continue

        if len(paragraph) > max_chars:
            for sentence_chunk in split_long_paragraph(paragraph, max_chars=max_chars):
                if current:
                    chunks.append("\n\n".join(current))
                    current = []
                    current_len = 0
                chunks.append(sentence_chunk)
            continue

        projected = current_len + len(paragraph) + (2 if current else 0)
        if current and projected > max_chars:
            chunks.append("\n\n".join(current))
            current = [paragraph]
            current_len = len(paragraph)
        else:
            current.append(paragraph)
            current_len = projected

    if current:
        chunks.append("\n\n".join(current))

    return chunks


def split_long_paragraph(paragraph: str, max_chars: int = 1800) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    chunks: List[str] = []
    current = ""

    for sentence in sentences:
        if not sentence:
            continue
        projected = f"{current} {sentence}".strip()
        if current and len(projected) > max_chars:
            chunks.append(current.strip())
            current = sentence
        else:
            current = projected

    if current.strip():
        chunks.append(current.strip())

    return chunks


def write_jsonl(records: Iterable[Dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return output_path


def normalize_text(value: str) -> str:
    value = value.strip().lower().rstrip(":")
    value = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", value)
    value = re.sub(r"\s+", " ", value)
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Stage 2 evidence sections and chunks.")
    parser.add_argument(
        "--parsed-json-dir",
        default="outputs/stage_2/parsed_papers_json",
        help="Directory containing parsed paper JSON files.",
    )
    parser.add_argument(
        "--sections-output",
        default="outputs/stage_2/extracted/paper_fulltext_sections.jsonl",
        help="Output path for preserved full text sections.",
    )
    parser.add_argument(
        "--chunks-output",
        default="outputs/stage_2/extracted/evidence_chunks.jsonl",
        help="Output path for evidence chunks.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=1800,
        help="Maximum characters per chunk.",
    )
    args = parser.parse_args()

    papers = load_parsed_papers(Path(args.parsed_json_dir))
    sections = build_fulltext_sections(papers)
    chunks = build_evidence_chunks(sections, papers, max_chars=args.max_chars)

    sections_path = write_jsonl(sections, Path(args.sections_output))
    chunks_path = write_jsonl(chunks, Path(args.chunks_output))

    print(f"Saved fulltext sections to: {sections_path}")
    print(f"Saved evidence chunks to: {chunks_path}")
    print(f"Section count: {len(sections)}")
    print(f"Chunk count: {len(chunks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
