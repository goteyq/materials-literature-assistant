from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

import faiss
import numpy as np
import requests

try:
    from src.llm_router import get_route
    from src.text_cleaning import clean_text_for_display
except ModuleNotFoundError:
    from llm_router import get_route
    from text_cleaning import clean_text_for_display


DEFAULT_CHUNKS_PATH = "outputs/stage_2/extracted/evidence_chunks.jsonl"
DEFAULT_INDEX_PATH = "outputs/stage_3/embedding_index.faiss"
DEFAULT_METADATA_PATH = "outputs/stage_3/embedding_metadata.json"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return clean_text_for_display(str(value)).strip()


def compose_chunk_embedding_text(chunk: Dict[str, Any]) -> str:
    parts: List[str] = []
    labeled_fields = [
        ("paper_title", chunk.get("paper_title", "")),
        ("paper_id", chunk.get("paper_id", "")),
        ("section_type", chunk.get("section_type", "")),
        ("section_title", chunk.get("section_title", "")),
        ("chunk_role", chunk.get("chunk_role", "")),
        ("chunk_text", chunk.get("chunk_text", "")),
    ]
    for label, value in labeled_fields:
        text = normalize_text(value)
        if text:
            parts.append(f"{label}: {text}")
    return "\n".join(parts)


def request_embeddings(texts: Sequence[str], model: str, base_url: str, timeout_seconds: int) -> List[List[float]]:
    cleaned = [text.strip() for text in texts if text and text.strip()]
    if not cleaned:
        raise ValueError("Cannot embed an empty batch.")

    embed_url = f"{base_url.rstrip('/')}/api/embed"
    embeddings_url = f"{base_url.rstrip('/')}/api/embeddings"

    try:
        response = requests.post(
            embed_url,
            json={"model": model, "input": cleaned},
            timeout=(10, timeout_seconds),
        )
        response.raise_for_status()
        body = response.json()
        embeddings = body.get("embeddings")
        if isinstance(embeddings, list) and embeddings and isinstance(embeddings[0], list):
            return [[float(value) for value in vector] for vector in embeddings]
    except requests.RequestException:
        pass

    output: List[List[float]] = []
    for text in cleaned:
        response = requests.post(
            embeddings_url,
            json={"model": model, "prompt": text},
            timeout=(10, timeout_seconds),
        )
        response.raise_for_status()
        body = response.json()
        vector = body.get("embedding")
        if not isinstance(vector, list) or not vector:
            raise ValueError("Ollama embedding response does not contain an embedding vector.")
        output.append([float(value) for value in vector])
    return output


def build_embedding_matrix(
    texts: Sequence[str],
    model: str,
    base_url: str,
    timeout_seconds: int,
    batch_size: int,
) -> np.ndarray:
    vectors: List[List[float]] = []
    for batch_start in range(0, len(texts), batch_size):
        batch = texts[batch_start : batch_start + batch_size]
        batch_vectors = request_embeddings(
            texts=batch,
            model=model,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
        )
        vectors.extend(batch_vectors)
        print(f"Embedded {min(batch_start + batch_size, len(texts))}/{len(texts)} chunks...")

    matrix = np.asarray(vectors, dtype="float32")
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError("Failed to build a valid embedding matrix.")
    faiss.normalize_L2(matrix)
    return matrix


def save_metadata(
    chunks: Sequence[Dict[str, Any]],
    metadata_path: Path,
    chunks_path: Path,
    model: str,
    dimension: int,
) -> None:
    rows: List[Dict[str, Any]] = []
    for chunk in chunks:
        rows.append(
            {
                "chunk_id": str(chunk.get("chunk_id", "")),
                "paper_id": str(chunk.get("paper_id", "")),
                "paper_title": str(chunk.get("paper_title", "")),
                "section_type": str(chunk.get("section_type", "")),
                "section_title": str(chunk.get("section_title", "")),
                "chunk_role": str(chunk.get("chunk_role", "")),
                "page_start": chunk.get("page_start"),
                "page_end": chunk.get("page_end"),
            }
        )

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_chunks_jsonl": str(chunks_path),
        "embedding_model": model,
        "vector_dimension": dimension,
        "chunk_count": len(rows),
        "rows": rows,
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_index(
    chunks_jsonl: Path,
    index_path: Path,
    metadata_path: Path,
    model_override: str = "",
    batch_size: int = 32,
) -> Dict[str, Any]:
    route = get_route("stage3_embedding_retrieval", model_override=model_override or None)
    chunks = load_jsonl(chunks_jsonl)
    texts = [compose_chunk_embedding_text(chunk) for chunk in chunks]
    matrix = build_embedding_matrix(
        texts=texts,
        model=route.model,
        base_url=route.base_url,
        timeout_seconds=route.timeout_seconds,
        batch_size=batch_size,
    )

    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    save_metadata(
        chunks=chunks,
        metadata_path=metadata_path,
        chunks_path=chunks_jsonl,
        model=route.model,
        dimension=matrix.shape[1],
    )

    return {
        "status": "success",
        "index_path": str(index_path),
        "metadata_path": str(metadata_path),
        "chunk_count": len(chunks),
        "vector_dimension": int(matrix.shape[1]),
        "embedding_model": route.model,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a FAISS embedding index for Stage 3 evidence chunks.")
    parser.add_argument("--chunks-jsonl", default=DEFAULT_CHUNKS_PATH, help="Path to Stage 2 evidence chunk JSONL.")
    parser.add_argument("--index-path", default=DEFAULT_INDEX_PATH, help="Output FAISS index path.")
    parser.add_argument("--metadata-path", default=DEFAULT_METADATA_PATH, help="Output metadata JSON path.")
    parser.add_argument("--model", default="", help="Optional embedding model override.")
    parser.add_argument("--batch-size", type=int, default=32, help="Number of chunk texts to embed per request.")
    args = parser.parse_args()

    result = build_index(
        chunks_jsonl=Path(args.chunks_jsonl),
        index_path=Path(args.index_path),
        metadata_path=Path(args.metadata_path),
        model_override=args.model,
        batch_size=args.batch_size,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
