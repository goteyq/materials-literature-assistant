from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import faiss
import numpy as np
import requests

try:
    from src.llm_router import get_route
    from src.stage_3_query_parser import Stage3Query, parse_stage3_query
    from src.text_cleaning import clean_text_for_display
except ModuleNotFoundError:
    from llm_router import get_route
    from stage_3_query_parser import Stage3Query, parse_stage3_query
    from text_cleaning import clean_text_for_display


DEFAULT_STRUCTURED_PATH = "outputs/stage_2/extracted/structured_experiments.jsonl"
DEFAULT_CHUNKS_PATH = "outputs/stage_2/extracted/evidence_chunks.jsonl"
DEFAULT_EMBEDDING_INDEX_PATH = "outputs/stage_3/embedding_index.faiss"
DEFAULT_EMBEDDING_METADATA_PATH = "outputs/stage_3/embedding_metadata.json"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(clean_record(json.loads(line)))
    return records


def clean_record(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: clean_record(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean_record(item) for item in value]
    if isinstance(value, str):
        return clean_text_for_display(value)
    return value


def resolve_query_text(query: str, query_file: str) -> str:
    if query_file:
        return Path(query_file).read_text(encoding="utf-8").lstrip("\ufeff").strip()
    return query.lstrip("\ufeff")


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def compose_chunk_embedding_text(chunk: Dict[str, Any]) -> str:
    parts = [
        str(chunk.get("paper_title", "")),
        str(chunk.get("paper_id", "")),
        str(chunk.get("section_type", "")),
        str(chunk.get("section_title", "")),
        str(chunk.get("chunk_role", "")),
        str(chunk.get("chunk_text", "")),
    ]
    return "\n".join(part for part in parts if str(part).strip())


def request_embedding(text: str, model: str, base_url: str, timeout_seconds: int) -> List[float]:
    trimmed = text.strip()
    if not trimmed:
        raise ValueError("Cannot embed empty text.")

    embed_url = f"{base_url.rstrip('/')}/api/embed"
    embeddings_url = f"{base_url.rstrip('/')}/api/embeddings"

    try:
        response = requests.post(
            embed_url,
            json={"model": model, "input": trimmed},
            timeout=(10, timeout_seconds),
        )
        response.raise_for_status()
        body = response.json()
        embeddings = body.get("embeddings")
        if isinstance(embeddings, list) and embeddings:
            first = embeddings[0]
            if isinstance(first, list) and first:
                return [float(value) for value in first]
    except requests.RequestException:
        pass

    response = requests.post(
        embeddings_url,
        json={"model": model, "prompt": trimmed},
        timeout=(10, timeout_seconds),
    )
    response.raise_for_status()
    body = response.json()
    vector = body.get("embedding")
    if not isinstance(vector, list) or not vector:
        raise ValueError("Ollama embedding response does not contain an embedding vector.")
    return [float(value) for value in vector]


def load_embedding_metadata(path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("rows", [])
    if not isinstance(rows, list):
        raise ValueError("Embedding metadata rows must be a list.")
    return rows


def search_semantic_chunks(
    query_text: str,
    index_path: Path,
    metadata_path: Path,
    top_k: int,
    model_override: str = "",
) -> Dict[str, Dict[str, Any]]:
    route = get_route("stage3_embedding_retrieval", model_override=model_override or None)
    index = faiss.read_index(str(index_path))
    metadata_rows = load_embedding_metadata(metadata_path)

    query_vector = np.asarray(
        [
            request_embedding(
                text=query_text,
                model=route.model,
                base_url=route.base_url,
                timeout_seconds=route.timeout_seconds,
            )
        ],
        dtype="float32",
    )
    faiss.normalize_L2(query_vector)
    distances, indices = index.search(query_vector, top_k)

    hits: Dict[str, Dict[str, Any]] = {}
    for score, raw_index in zip(distances[0], indices[0]):
        if raw_index < 0 or raw_index >= len(metadata_rows):
            continue
        metadata = metadata_rows[raw_index]
        chunk_id = str(metadata.get("chunk_id", "")).strip()
        if not chunk_id:
            continue
        hits[chunk_id] = {
            "semantic_score": round(float(score), 6),
            "paper_id": str(metadata.get("paper_id", "")).strip(),
        }
    return hits


def flatten_record_text(record: Dict[str, Any], fields: Sequence[str] | None = None) -> str:
    if fields is None:
        fields = [
            "paper_title",
            "host_material",
            "host_composition",
            "guest_species",
            "guest_role",
            "synthesis_method",
            "characterization_methods",
            "intercalation_evidence",
            "basal_spacing_or_d003",
            "performance_data",
            "mechanistic_interpretation",
            "application_context",
            "key_claim",
            "notes",
        ]

    parts: List[str] = []
    for field_name in fields:
        value = record.get(field_name, "")
        if isinstance(value, list):
            parts.extend(str(item) for item in value if str(item).strip())
        elif str(value).strip():
            parts.append(str(value))
    return normalize_text(" ".join(parts))


def count_term_hits(text: str, terms: Sequence[str]) -> int:
    hits = 0
    for term in terms:
        if term and normalize_text(term) in text:
            hits += 1
    return hits


def has_meaningful_value(record: Dict[str, Any], field_name: str) -> bool:
    value = record.get(field_name)
    if isinstance(value, list):
        return any(str(item).strip() for item in value)
    return bool(str(value or "").strip())


def score_paper(query: Stage3Query, record: Dict[str, Any]) -> float:
    text = flatten_record_text(record)
    score = 0.0
    specific_hosts = [host for host in query.target_hosts if host not in {"ldh", "hydrotalcite"}]
    specific_host_hits = count_term_hits(text, specific_hosts)

    if query.target_hosts:
        score += 4.0 * count_term_hits(text, query.target_hosts)
    if specific_hosts and specific_host_hits == 0:
        score -= 6.0
    elif specific_host_hits > 0:
        score += 3.0 * specific_host_hits

    keyword_hits = count_term_hits(text, query.keyword_terms)
    score += 1.2 * keyword_hits

    for field_name in query.target_fields:
        if has_meaningful_value(record, field_name):
            score += 1.5

    if record.get("intercalation_success") == "success":
        score += 0.8

    confidence = record.get("confidence", 0)
    try:
        score += 0.5 * float(confidence)
    except (TypeError, ValueError):
        pass

    return round(score, 3)


def rank_papers(
    query: Stage3Query,
    records: Sequence[Dict[str, Any]],
    semantic_chunk_hits: Dict[str, Dict[str, Any]] | None = None,
    score_mode: str = "hybrid",
) -> List[Dict[str, Any]]:
    paper_semantic_bonus: Dict[str, float] = {}
    if semantic_chunk_hits:
        grouped_scores: Dict[str, List[float]] = {}
        for hit in semantic_chunk_hits.values():
            paper_id = str(hit.get("paper_id", "")).strip()
            if not paper_id:
                continue
            grouped_scores.setdefault(paper_id, []).append(float(hit.get("semantic_score", 0.0)))
        for paper_id, scores in grouped_scores.items():
            ordered = sorted(scores, reverse=True)
            paper_semantic_bonus[paper_id] = 3.0 * sum(ordered[:3])

    scored: List[Dict[str, Any]] = []
    for record in records:
        lexical_score = score_paper(query, record)
        paper_id = str(record.get("paper_id", "")).strip()
        semantic_bonus = round(paper_semantic_bonus.get(paper_id, 0.0), 3)
        if score_mode == "semantic":
            retrieval_score = semantic_bonus
        elif score_mode == "lexical":
            retrieval_score = lexical_score
        else:
            retrieval_score = round(lexical_score + semantic_bonus, 3)
        enriched = dict(record)
        enriched["lexical_score"] = lexical_score
        enriched["semantic_bonus"] = semantic_bonus
        enriched["retrieval_score"] = retrieval_score
        scored.append(enriched)

    scored.sort(
        key=lambda item: (
            item.get("retrieval_score", 0.0),
            item.get("confidence", 0.0),
            item.get("paper_id", ""),
        ),
        reverse=True,
    )
    return scored


def score_chunk(query: Stage3Query, chunk: Dict[str, Any], paper_score_index: Dict[str, float]) -> float:
    chunk_text = normalize_text(
        " ".join(
            [
                str(chunk.get("paper_title", "")),
                str(chunk.get("section_title", "")),
                str(chunk.get("chunk_text", "")),
            ]
        )
    )
    score = 0.0
    specific_hosts = [host for host in query.target_hosts if host not in {"ldh", "hydrotalcite"}]

    paper_id = str(chunk.get("paper_id", ""))
    score += 0.35 * paper_score_index.get(paper_id, 0.0)

    if query.target_hosts:
        score += 2.5 * count_term_hits(chunk_text, query.target_hosts)
    if specific_hosts:
        score += 2.0 * count_term_hits(chunk_text, specific_hosts)

    score += 1.0 * count_term_hits(chunk_text, query.keyword_terms)

    chunk_role = str(chunk.get("chunk_role", ""))
    if chunk_role in query.evidence_priority:
        score += 2.0

    section_type = str(chunk.get("section_type", ""))
    if section_type in {"methods", "results_discussion", "results", "discussion", "conclusion"}:
        score += 0.5

    return round(score, 3)


def trim_snippet(text: str, limit: int = 320) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


def rank_chunks(
    query: Stage3Query,
    chunks: Sequence[Dict[str, Any]],
    selected_papers: Sequence[Dict[str, Any]],
    semantic_chunk_hits: Dict[str, Dict[str, Any]] | None = None,
    score_mode: str = "hybrid",
) -> List[Dict[str, Any]]:
    paper_score_index = {record["paper_id"]: float(record.get("retrieval_score", 0.0)) for record in selected_papers}
    selected_ids = set(paper_score_index)

    scored: List[Dict[str, Any]] = []
    for chunk in chunks:
        if chunk.get("paper_id") not in selected_ids:
            continue
        lexical_score = score_chunk(query, chunk, paper_score_index)
        semantic_score = 0.0
        if semantic_chunk_hits:
            semantic_score = float(semantic_chunk_hits.get(str(chunk.get("chunk_id", "")), {}).get("semantic_score", 0.0))
        if score_mode == "semantic":
            score = round(semantic_score, 6)
        elif score_mode == "lexical":
            score = lexical_score
        else:
            score = round(lexical_score + 8.0 * semantic_score, 3)
        enriched = dict(chunk)
        enriched["lexical_score"] = lexical_score
        enriched["semantic_score"] = round(semantic_score, 6)
        enriched["retrieval_score"] = score
        enriched["snippet"] = trim_snippet(str(chunk.get("chunk_text", "")))
        scored.append(enriched)

    scored.sort(
        key=lambda item: (
            item.get("retrieval_score", 0.0),
            item.get("page_start", 0),
            item.get("chunk_id", ""),
        ),
        reverse=True,
    )
    return scored


def retrieve_evidence(
    user_query: str,
    structured_records: Sequence[Dict[str, Any]],
    evidence_chunks: Sequence[Dict[str, Any]],
    top_k_papers: int = 5,
    top_k_chunks: int = 12,
    retrieval_mode: str = "hybrid",
    embedding_index_path: str = DEFAULT_EMBEDDING_INDEX_PATH,
    embedding_metadata_path: str = DEFAULT_EMBEDDING_METADATA_PATH,
    embedding_model_override: str = "",
) -> Dict[str, Any]:
    parsed_query = parse_stage3_query(user_query)
    parsed_query.top_k_papers = top_k_papers
    parsed_query.top_k_chunks = top_k_chunks

    requested_retrieval_mode = retrieval_mode
    effective_retrieval_mode = retrieval_mode
    semantic_chunk_hits: Dict[str, Dict[str, Any]] = {}
    semantic_status = "disabled"

    if retrieval_mode in {"semantic", "hybrid"}:
        index_path = Path(embedding_index_path)
        metadata_path = Path(embedding_metadata_path)
        if index_path.exists() and metadata_path.exists():
            try:
                semantic_chunk_hits = search_semantic_chunks(
                    query_text=user_query,
                    index_path=index_path,
                    metadata_path=metadata_path,
                    top_k=max(top_k_chunks * 4, 40),
                    model_override=embedding_model_override,
                )
                semantic_status = f"loaded:{len(semantic_chunk_hits)}"
            except Exception as exc:
                semantic_status = f"error:{exc}"
                if retrieval_mode == "semantic":
                    effective_retrieval_mode = "lexical_fallback"
                else:
                    effective_retrieval_mode = "hybrid_fallback_lexical"
        else:
            semantic_status = "missing_index"
            if retrieval_mode == "semantic":
                effective_retrieval_mode = "lexical_fallback"
            else:
                effective_retrieval_mode = "hybrid_fallback_lexical"

    if effective_retrieval_mode == "semantic":
        ranked_papers = rank_papers(
            parsed_query,
            structured_records,
            semantic_chunk_hits=semantic_chunk_hits,
            score_mode="semantic",
        )
    else:
        ranked_papers = rank_papers(
            parsed_query,
            structured_records,
            semantic_chunk_hits=semantic_chunk_hits if retrieval_mode == "hybrid" and semantic_chunk_hits else None,
            score_mode="lexical" if effective_retrieval_mode == "lexical" or "fallback_lexical" in effective_retrieval_mode else "hybrid",
        )
    selected_papers = ranked_papers[:top_k_papers]
    ranked_chunks = rank_chunks(
        parsed_query,
        evidence_chunks,
        selected_papers,
        semantic_chunk_hits=semantic_chunk_hits if semantic_chunk_hits else None,
        score_mode="semantic" if effective_retrieval_mode == "semantic" else ("lexical" if effective_retrieval_mode == "lexical" or "fallback_lexical" in effective_retrieval_mode else "hybrid"),
    )
    selected_chunks = ranked_chunks[:top_k_chunks]

    return {
        "query": {
            "raw_query": parsed_query.raw_query,
            "normalized_query": parsed_query.normalized_query,
            "corrected_query": parsed_query.corrected_query,
            "intent": parsed_query.intent,
            "answer_strategy": parsed_query.answer_strategy,
            "target_hosts": parsed_query.target_hosts,
            "target_fields": parsed_query.target_fields,
            "keyword_terms": parsed_query.keyword_terms,
            "evidence_priority": parsed_query.evidence_priority,
            "top_k_papers": parsed_query.top_k_papers,
            "top_k_chunks": parsed_query.top_k_chunks,
            "requested_retrieval_mode": requested_retrieval_mode,
            "effective_retrieval_mode": effective_retrieval_mode,
            "semantic_status": semantic_status,
        },
        "top_papers": [
            {
                "paper_id": record.get("paper_id", ""),
                "paper_title": record.get("paper_title", ""),
                "doi": record.get("doi", ""),
                "host_material": record.get("host_material", ""),
                "guest_species": record.get("guest_species", []),
                "synthesis_method": record.get("synthesis_method", ""),
                "intercalation_evidence": record.get("intercalation_evidence", ""),
                "performance_data": record.get("performance_data", ""),
                "mechanistic_interpretation": record.get("mechanistic_interpretation", ""),
                "lexical_score": record.get("lexical_score", 0.0),
                "semantic_bonus": record.get("semantic_bonus", 0.0),
                "retrieval_score": record.get("retrieval_score", 0.0),
            }
            for record in selected_papers
        ],
        "top_chunks": [
            {
                "chunk_id": chunk.get("chunk_id", ""),
                "paper_id": chunk.get("paper_id", ""),
                "paper_title": chunk.get("paper_title", ""),
                "section_type": chunk.get("section_type", ""),
                "section_title": chunk.get("section_title", ""),
                "chunk_role": chunk.get("chunk_role", ""),
                "page_start": chunk.get("page_start"),
                "page_end": chunk.get("page_end"),
                "lexical_score": chunk.get("lexical_score", 0.0),
                "semantic_score": chunk.get("semantic_score", 0.0),
                "retrieval_score": chunk.get("retrieval_score", 0.0),
                "snippet": chunk.get("snippet", ""),
            }
            for chunk in selected_chunks
        ],
    }


def print_json_output(payload: Dict[str, Any]) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        print(text)
    except UnicodeEncodeError:
        sys.stdout.buffer.write(text.encode("utf-8"))
        sys.stdout.buffer.write(b"\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrieve the most relevant Stage 2 papers and evidence chunks for a Stage 3 question.")
    parser.add_argument("--query", default="", help="User question for Stage 3 retrieval.")
    parser.add_argument("--query-file", default="", help="Optional UTF-8 text file containing the user question.")
    parser.add_argument("--structured-jsonl", default=DEFAULT_STRUCTURED_PATH, help="Path to structured Stage 2 records JSONL.")
    parser.add_argument("--chunks-jsonl", default=DEFAULT_CHUNKS_PATH, help="Path to evidence chunk JSONL.")
    parser.add_argument("--top-k-papers", type=int, default=5, help="Number of paper-level hits to return.")
    parser.add_argument("--top-k-chunks", type=int, default=12, help="Number of chunk-level hits to return.")
    parser.add_argument("--retrieval-mode", choices=["lexical", "semantic", "hybrid"], default="hybrid", help="Retrieval strategy.")
    parser.add_argument("--embedding-index", default=DEFAULT_EMBEDDING_INDEX_PATH, help="Path to FAISS embedding index.")
    parser.add_argument("--embedding-metadata", default=DEFAULT_EMBEDDING_METADATA_PATH, help="Path to embedding metadata JSON.")
    parser.add_argument("--embedding-model", default="", help="Optional embedding model override.")
    parser.add_argument("--output", default="", help="Optional JSON file path for saving retrieval results.")
    args = parser.parse_args()

    user_query = resolve_query_text(args.query, args.query_file)
    if not user_query:
        raise ValueError("A non-empty query or query-file is required.")

    structured_records = load_jsonl(Path(args.structured_jsonl))
    evidence_chunks = load_jsonl(Path(args.chunks_jsonl))
    result = retrieve_evidence(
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

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print_json_output(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
