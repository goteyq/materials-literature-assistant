from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import requests

try:
    from src.llm_router import get_route
    from src.stage_3_retriever import (
        DEFAULT_CHUNKS_PATH,
        DEFAULT_EMBEDDING_INDEX_PATH,
        DEFAULT_EMBEDDING_METADATA_PATH,
        DEFAULT_STRUCTURED_PATH,
        load_jsonl,
        retrieve_evidence,
    )
    from src.text_cleaning import clean_text_for_display
except ModuleNotFoundError:
    from llm_router import get_route
    from stage_3_retriever import (
        DEFAULT_CHUNKS_PATH,
        DEFAULT_EMBEDDING_INDEX_PATH,
        DEFAULT_EMBEDDING_METADATA_PATH,
        DEFAULT_STRUCTURED_PATH,
        load_jsonl,
        retrieve_evidence,
    )
    from text_cleaning import clean_text_for_display


def clean_answer_text(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"<think>.*?</think>", " ", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return clean_text_for_display(cleaned)


def resolve_query_text(query: str, query_file: str) -> str:
    if query_file:
        return Path(query_file).read_text(encoding="utf-8").lstrip("\ufeff").strip()
    return query.lstrip("\ufeff")


def request_ollama_text(
    prompt: str,
    model: str,
    base_url: str,
    timeout_seconds: int,
    num_predict: int,
    temperature: float,
) -> str:
    payload = {
        "model": model,
        "stream": False,
        "prompt": prompt,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }
    response = requests.post(
        f"{base_url.rstrip('/')}/api/generate",
        json=payload,
        timeout=(10, timeout_seconds),
    )
    response.raise_for_status()
    body = response.json()
    if "response" not in body:
        raise ValueError("Ollama response does not contain a response field.")
    return clean_answer_text(str(body["response"]))


def format_paper_context(top_papers: List[Dict[str, Any]]) -> str:
    blocks: List[str] = []
    for index, paper in enumerate(top_papers, start=1):
        blocks.append(
            "\n".join(
                [
                    f"[Paper {index}]",
                    f"paper_id: {paper.get('paper_id', '')}",
                    f"title: {paper.get('paper_title', '')}",
                    f"doi: {paper.get('doi', '')}",
                    f"host_material: {paper.get('host_material', '')}",
                    f"guest_species: {', '.join(paper.get('guest_species', []))}",
                    f"synthesis_method: {paper.get('synthesis_method', '')}",
                    f"intercalation_evidence: {paper.get('intercalation_evidence', '')}",
                    f"performance_data: {paper.get('performance_data', '')}",
                    f"mechanistic_interpretation: {paper.get('mechanistic_interpretation', '')}",
                    f"retrieval_score: {paper.get('retrieval_score', 0.0)}",
                ]
            )
        )
    return "\n\n".join(blocks)


def format_chunk_context(top_chunks: List[Dict[str, Any]]) -> str:
    blocks: List[str] = []
    for index, chunk in enumerate(top_chunks, start=1):
        blocks.append(
            "\n".join(
                [
                    f"[Chunk {index}]",
                    f"chunk_id: {chunk.get('chunk_id', '')}",
                    f"paper_id: {chunk.get('paper_id', '')}",
                    f"paper_title: {chunk.get('paper_title', '')}",
                    f"section_type: {chunk.get('section_type', '')}",
                    f"section_title: {chunk.get('section_title', '')}",
                    f"chunk_role: {chunk.get('chunk_role', '')}",
                    f"page_start: {chunk.get('page_start', '')}",
                    f"page_end: {chunk.get('page_end', '')}",
                    "evidence_snippet:",
                    str(chunk.get("snippet", "")).strip(),
                ]
            )
        )
    return "\n\n".join(blocks)


def build_answer_prompt(user_query: str, retrieval_result: Dict[str, Any]) -> str:
    query_info = retrieval_result.get("query", {})
    paper_context = format_paper_context(retrieval_result.get("top_papers", []))
    chunk_context = format_chunk_context(retrieval_result.get("top_chunks", []))
    answer_strategy = str(query_info.get("answer_strategy", "evidence_grounded"))

    if answer_strategy == "hybrid_general_with_rag":
        return (
            "You are a materials-science assistant. Use your own chemistry and materials knowledge first, "
            "then strengthen or limit the answer using the retrieved local evidence.\n"
            "RAG is an enhancement layer, not the only source of reasoning.\n"
            "Answer in English.\n"
            "Use plain text chemical formulas such as H2O, CO3(2-), and ZnAl-LDH. Do not use LaTeX or markdown math.\n"
            "Be clear about three things: what you can answer from general domain knowledge, what the local paper set supports, and what remains uncertain.\n"
            "Correct obvious query typos silently in the reasoning, but reflect the corrected term naturally in the answer.\n"
            "Use this exact output structure:\n"
            "Answer:\n"
            "- 1 short direct answer paragraph\n"
            "- 2 to 4 bullet points for general chemistry/materials explanation\n"
            "- 2 to 4 bullet points for what the local evidence supports or does not support\n"
            "- 1 bullet point for uncertainty or scope limitation\n"
            "- End with a Sources line listing exact paper_id/chunk_id pairs used when local evidence is cited\n"
            "Rules:\n"
            "- Do not claim the local papers explicitly prove something if they do not.\n"
            "- It is allowed to answer general chemistry questions even when the local paper set is incomplete.\n"
            "- When the local evidence is only indirect, say that it is indirect.\n"
            "- Keep the tone technically confident but honest.\n\n"
            "User question:\n"
            + str(query_info.get("corrected_query", user_query))
            + "\n\nParsed query info:\n"
            + json.dumps(query_info, ensure_ascii=False, indent=2)
            + "\n\nTop paper summaries:\n"
            + paper_context
            + "\n\nTop evidence chunks:\n"
            + chunk_context
        )

    return (
        "You are answering a materials-science literature question using retrieved evidence only.\n"
        "Write a concise evidence-grounded answer.\n"
        "Answer in English.\n"
        "Use plain text chemical formulas such as H2O, CO3(2-), and ZnAl-LDH. Do not use LaTeX or markdown math.\n"
        "Do not invent facts beyond the provided papers and chunks.\n"
        "If the evidence is limited or mixed, say so clearly.\n"
        "Use this exact output structure:\n"
        "Answer:\n"
        "- 1 short synthesis paragraph\n"
        "- 3 to 6 bullet points with concrete findings\n"
        "- End with a Sources line listing exact paper_id/chunk_id pairs used, for example PAPER_0001/CHUNK_00001\n"
        "Rules:\n"
        "- Prefer direct experimental or characterization evidence.\n"
        "- Mention host system and guest species when relevant.\n"
        "- Mention XRD, FTIR, basal spacing, or other proof if the question asks about intercalation success.\n"
        "- Keep the answer compact and readable.\n"
        "- Use only the provided evidence.\n\n"
        f"User question: {user_query}\n\n"
        "Parsed retrieval intent:\n"
        + json.dumps(query_info, ensure_ascii=False, indent=2)
        + "\n\nTop paper summaries:\n"
        + paper_context
        + "\n\nTop evidence chunks:\n"
        + chunk_context
    )


def build_fallback_answer(user_query: str, retrieval_result: Dict[str, Any]) -> str:
    top_papers = retrieval_result.get("top_papers", [])
    top_chunks = retrieval_result.get("top_chunks", [])
    query_info = retrieval_result.get("query", {})
    corrected_query = str(query_info.get("corrected_query", user_query))
    answer_strategy = str(query_info.get("answer_strategy", "evidence_grounded"))
    normalized = str(query_info.get("normalized_query", "")).lower()

    if answer_strategy == "hybrid_general_with_rag":
        lines = ["Answer:"]
        if "h2o" in normalized and "ldh" in normalized:
            lines.append(
                "Water in LDH systems is usually discussed as interlayer or hydration water rather than as a deliberately chosen guest species in the same sense as organic anions."
            )
            lines.append("- In general materials chemistry terms, ZnAl-LDH commonly contains interlayer water as part of its hydrated layered structure.")
            lines.append("- So if the question means 'can water exist in the interlayer region', the answer is yes.")
            lines.append("- If the question means 'is water normally treated as a target intercalated guest analogous to an organic anion', that is usually not the standard framing.")
            if top_papers:
                lines.append("- The local paper set is more informative about intercalated anions and organic guests than about treating H2O itself as a designed guest species.")
            else:
                lines.append("- The current local paper set does not add much direct support for this distinction.")
            lines.append("- Limitation: this answer relies mainly on domain knowledge, with only indirect support from the local literature set.")
            lines.append(build_canonical_sources_line(top_chunks))
            return "\n".join(lines)

    if not top_papers:
        return (
            "Answer:\n"
            + (
                "The local evidence base does not contain sufficiently relevant papers for a confident evidence-only answer.\n"
                if answer_strategy == "evidence_grounded"
                else "I can still answer this at a general chemistry level, but the current local evidence base is too weak to add much direct paper support.\n"
            )
            + 
            "Sources: none"
        )

    lines = ["Answer:"]
    lines.append(f"For the question '{user_query}', the current retrieval results suggest the following evidence-backed points:")
    for paper in top_papers[:3]:
        lines.append(
            f"- {paper.get('paper_id', '')}: {paper.get('paper_title', '')}; "
            f"evidence: {paper.get('intercalation_evidence', '') or paper.get('performance_data', '')}"
        )

    source_parts = []
    for chunk in top_chunks[:5]:
        source_parts.append(f"{chunk.get('paper_id', '')}/{chunk.get('chunk_id', '')}")
    lines.append(f"Sources: {', '.join(source_parts)}")
    return "\n".join(lines)


def build_canonical_sources_line(top_chunks: List[Dict[str, Any]]) -> str:
    seen = set()
    ordered_pairs: List[str] = []
    for chunk in top_chunks:
        paper_id = str(chunk.get("paper_id", "")).strip()
        chunk_id = str(chunk.get("chunk_id", "")).strip()
        if not paper_id or not chunk_id:
            continue
        pair = f"{paper_id}/{chunk_id}"
        if pair in seen:
            continue
        seen.add(pair)
        ordered_pairs.append(pair)
    return "Sources: " + ", ".join(ordered_pairs) if ordered_pairs else "Sources: none"


def enforce_canonical_sources(answer_text: str, top_chunks: List[Dict[str, Any]]) -> str:
    canonical_line = build_canonical_sources_line(top_chunks)
    if not answer_text.strip():
        return canonical_line

    lines = [line.rstrip() for line in answer_text.strip().splitlines()]
    if lines and lines[-1].lower().startswith("sources:"):
        lines[-1] = canonical_line
    else:
        lines.append(canonical_line)
    return "\n".join(lines)


def generate_answer(
    user_query: str,
    retrieval_result: Dict[str, Any],
    model_override: str = "",
) -> Dict[str, Any]:
    route = get_route("stage3_answer_generation", model_override=model_override or None)
    prompt = build_answer_prompt(user_query, retrieval_result)

    try:
        answer_text = request_ollama_text(
            prompt=prompt,
            model=route.model,
            base_url=route.base_url,
            timeout_seconds=route.timeout_seconds,
            num_predict=route.num_predict,
            temperature=route.temperature,
        )
        answer_text = enforce_canonical_sources(
            answer_text,
            retrieval_result.get("top_chunks", []),
        )
        status = "success"
    except Exception as exc:
        answer_text = build_fallback_answer(user_query, retrieval_result)
        status = f"fallback:{exc}"

    return {
        "query": retrieval_result.get("query", {}),
        "answer": answer_text,
        "answer_status": status,
        "top_papers": retrieval_result.get("top_papers", []),
        "top_chunks": retrieval_result.get("top_chunks", []),
        "model_route": {
            "task_name": route.task_name,
            "model": route.model,
            "base_url": route.base_url,
            "timeout_seconds": route.timeout_seconds,
            "temperature": route.temperature,
            "num_predict": route.num_predict,
        },
    }


def print_output(payload: Dict[str, Any]) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        print(text)
    except UnicodeEncodeError:
        sys.stdout.buffer.write(text.encode("utf-8"))
        sys.stdout.buffer.write(b"\n")


def print_answer_only(payload: Dict[str, Any]) -> None:
    text = str(payload.get("answer", "")).strip()
    status = str(payload.get("answer_status", "")).strip()
    if status and status != "success":
        text = f"[{status}]\n{text}"

    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        print(text)
    except UnicodeEncodeError:
        sys.stdout.buffer.write(text.encode("utf-8"))
        sys.stdout.buffer.write(b"\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a Stage 3 evidence-grounded answer from Stage 2 retrieval outputs.")
    parser.add_argument("--query", default="", help="User question for Stage 3 answer generation.")
    parser.add_argument("--query-file", default="", help="Optional UTF-8 text file containing the user question.")
    parser.add_argument("--structured-jsonl", default=DEFAULT_STRUCTURED_PATH, help="Path to structured Stage 2 records JSONL.")
    parser.add_argument("--chunks-jsonl", default=DEFAULT_CHUNKS_PATH, help="Path to evidence chunk JSONL.")
    parser.add_argument("--top-k-papers", type=int, default=5, help="Number of paper-level hits to retrieve.")
    parser.add_argument("--top-k-chunks", type=int, default=8, help="Number of chunk-level hits to retrieve.")
    parser.add_argument("--retrieval-mode", choices=["lexical", "semantic", "hybrid"], default="hybrid", help="Retrieval strategy passed to Stage 3 retriever.")
    parser.add_argument("--embedding-index", default=DEFAULT_EMBEDDING_INDEX_PATH, help="Path to FAISS embedding index.")
    parser.add_argument("--embedding-metadata", default=DEFAULT_EMBEDDING_METADATA_PATH, help="Path to embedding metadata JSON.")
    parser.add_argument("--embedding-model", default="", help="Optional embedding model override.")
    parser.add_argument("--model", default="", help="Optional model override for answer generation.")
    parser.add_argument("--output", default="", help="Optional JSON file path for saving answer results.")
    parser.add_argument("--format", choices=["answer", "json"], default="answer", help="Console output mode.")
    args = parser.parse_args()

    user_query = resolve_query_text(args.query, args.query_file)
    if not user_query:
        raise ValueError("A non-empty query or query-file is required.")

    structured_records = load_jsonl(Path(args.structured_jsonl))
    evidence_chunks = load_jsonl(Path(args.chunks_jsonl))
    retrieval_result = retrieve_evidence(
        user_query=user_query,
        structured_records=structured_records,
        evidence_chunks=evidence_chunks,
        top_k_papers=args.top_k_papers,
        top_k_chunks=args.top_k_chunks,
        retrieval_mode=args.retrieval_mode,
        embedding_index_path=args.embedding_index,
        embedding_metadata_path=args.embedding_metadata,
        embedding_model_override=args.embedding_model,
    )
    answer_result = generate_answer(
        user_query=user_query,
        retrieval_result=retrieval_result,
        model_override=args.model,
    )

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(answer_result, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.format == "json":
        print_output(answer_result)
    else:
        print_answer_only(answer_result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
