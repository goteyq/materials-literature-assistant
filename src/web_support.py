from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import requests

from src.llm_router import list_routes
from src.text_cleaning import clean_text_for_display


def now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def detect_stage_summary(project_root: Path) -> Dict[str, Any]:
    stage1_archive = load_json(project_root / "outputs/stage_1/stage_1_selected_archive.json", [])
    stage1_candidates = load_json(project_root / "outputs/stage_1/stage_1_filtered_records.json", [])
    stage2_pdfs = list((project_root / "PDF").glob("PAPER_*.pdf"))
    stage2_records = count_jsonl(project_root / "outputs/stage_2/extracted/structured_experiments.jsonl")
    embedding_meta = load_json(project_root / "outputs/stage_3/embedding_metadata.json", {})
    stage4_report = load_json(project_root / "outputs/stage_4/stage_4_dataset_exporter_report.json", {})

    return {
        "stage1": {
            "candidate_count": len(stage1_candidates) if isinstance(stage1_candidates, list) else 0,
            "selected_archive_count": len(stage1_archive) if isinstance(stage1_archive, list) else 0,
            "query_plan_ready": (project_root / "outputs/stage_1/stage_1_query_plan.json").exists(),
        },
        "stage2": {
            "standardized_pdf_count": len(stage2_pdfs),
            "structured_record_count": stage2_records,
            "parsed_json_ready": (project_root / "outputs/stage_2/parsed_papers_json").exists(),
        },
        "stage3": {
            "embedding_chunk_count": int(embedding_meta.get("chunk_count", 0) or 0),
            "embedding_model": str(embedding_meta.get("embedding_model", "") or ""),
            "index_ready": (project_root / "outputs/stage_3/embedding_index.faiss").exists(),
        },
        "stage4": {
            "direct_prediction_record_count": int(stage4_report.get("direct_prediction_record_count", 0) or 0),
            "curated_record_count": int(stage4_report.get("curated_record_count", 0) or 0),
            "review_queue_count": int(stage4_report.get("review_queue_count", 0) or 0),
            "precedent_index_ready": (project_root / "outputs/stage_4/stage_4_precedent_index_manifest.json").exists(),
        },
    }


def check_llm_status() -> Dict[str, Any]:
    routes = list_routes()
    base_urls = sorted({str(route.get("base_url", "")).rstrip("/") for route in routes.values() if route.get("base_url")})
    preferred_models = [str(route.get("model", "")) for route in routes.values() if route.get("model")]
    for base_url in base_urls:
        try:
            response = requests.get(f"{base_url}/api/tags", timeout=(5, 10))
            response.raise_for_status()
            body = response.json()
            models = body.get("models", []) or []
            installed = [str(row.get("name", "")).strip() for row in models if str(row.get("name", "")).strip()]
            return {
                "available": True,
                "provider": "ollama",
                "base_url": base_url,
                "message": "Local LLM service is available.",
                "preferred_models": preferred_models,
                "installed_models": installed[:24],
            }
        except Exception as exc:
            last_error = str(exc)
    return {
        "available": False,
        "provider": "ollama",
        "base_url": base_urls[0] if base_urls else "",
        "message": f"Local LLM service is unavailable. {last_error if 'last_error' in locals() else ''}".strip(),
        "preferred_models": preferred_models,
        "installed_models": [],
    }


def build_status_payload(project_root: Path) -> Dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "llm_status": check_llm_status(),
        "stages": detect_stage_summary(project_root),
    }


SOURCE_LINE_RE = re.compile(r"(?im)^\s*Sources:\s*(.+?)\s*$")
INLINE_REF_RE = re.compile(
    r"\s*\((?:HXG_\d{6}|PAPER_\d{4}(?:/CHUNK_\d{5})?|CHUNK_\d{5})(?:\s*,\s*(?:HXG_\d{6}|PAPER_\d{4}(?:/CHUNK_\d{5})?|CHUNK_\d{5}))*\)"
)
BRACKET_REF_RE = re.compile(
    r"\s*\[(?:HXG_\d{6}|PAPER_\d{4}(?:/CHUNK_\d{5})?|CHUNK_\d{5})(?:\s*,\s*(?:HXG_\d{6}|PAPER_\d{4}(?:/CHUNK_\d{5})?|CHUNK_\d{5}))*\]"
)
LATEX_TEXT_RE = re.compile(r"\$\\text\{([^}]*)\}(?:_?\{?([^}]*)\}?)?\$")
LATEX_INLINE_RE = re.compile(r"\$([^$]+)\$")


def extract_source_references(text: str) -> tuple[str, List[str]]:
    cleaned = clean_text_for_display(text)
    references: List[str] = []

    matches = list(SOURCE_LINE_RE.finditer(cleaned))
    if matches:
        for match in matches:
            refs = [item.strip() for item in match.group(1).split(",") if item.strip()]
            for ref in refs:
                if ref not in references:
                    references.append(ref)
        cleaned = SOURCE_LINE_RE.sub("", cleaned).strip()

    cleaned = INLINE_REF_RE.sub("", cleaned)
    cleaned = BRACKET_REF_RE.sub("", cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, references


def remove_inline_reference_noise(text: str) -> str:
    cleaned = clean_text_for_display(text)
    cleaned = INLINE_REF_RE.sub("", cleaned)
    cleaned = BRACKET_REF_RE.sub("", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def normalize_answer_markup(text: str) -> str:
    cleaned = text
    cleaned = LATEX_TEXT_RE.sub(lambda m: f"{m.group(1)}{m.group(2) or ''}", cleaned)
    cleaned = LATEX_INLINE_RE.sub(lambda m: m.group(1).replace("\\text{", "").replace("}", "").replace("{", ""), cleaned)
    cleaned = cleaned.replace("**", "")
    cleaned = cleaned.replace("__", "")
    cleaned = cleaned.replace("\\", "")
    cleaned = cleaned.replace("_", "")
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def sanitize_payload_strings(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: sanitize_payload_strings(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_payload_strings(item) for item in value]
    if isinstance(value, str):
        return clean_text_for_display(value)
    return value


def postprocess_chat_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    updated = sanitize_payload_strings(payload)
    response_text = str(updated.get("response_text", "")).strip()
    cleaned_body, references = extract_source_references(response_text)
    cleaned_body = remove_inline_reference_noise(cleaned_body)
    cleaned_body = normalize_answer_markup(cleaned_body)
    updated["response_text"] = cleaned_body

    diagnostics = dict(updated.get("diagnostics", {}) or {})
    if references:
        diagnostics["source_references"] = references
    elif "source_references" not in diagnostics:
        diagnostics["source_references"] = []

    if "parsed_query_record" in diagnostics:
        diagnostics["parsed_query_record"] = sanitize_payload_strings(diagnostics["parsed_query_record"])

    updated["diagnostics"] = diagnostics
    return updated


def report_markdown(message: str, payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# MaterialRAG Assistant Report")
    lines.append("")
    lines.append(f"- Timestamp (UTC): {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"- Mode: {payload.get('mode', '')}")
    lines.append(f"- Status: {payload.get('status', '')}")
    lines.append("")
    lines.append("## User Input")
    lines.append("")
    lines.append(message.strip())
    lines.append("")
    lines.append("## Response")
    lines.append("")
    lines.append(str(payload.get("response_text", "")).strip())
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    artifacts = payload.get("artifacts", {}) or {}
    if artifacts:
        for key, value in artifacts.items():
            lines.append(f"- {key}: {value}")
    else:
        lines.append("- none")
    lines.append("")
    lines.append("## Diagnostics")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(payload.get("diagnostics", {}), ensure_ascii=False, indent=2))
    lines.append("```")
    return "\n".join(lines) + "\n"


def save_interaction_report(project_root: Path, message: str, payload: Dict[str, Any]) -> Dict[str, str]:
    reports_dir = project_root / "outputs" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = now_stamp()
    mode = str(payload.get("mode", "chat") or "chat")
    json_path = reports_dir / f"{stamp}_{mode}_report.json"
    md_path = reports_dir / f"{stamp}_{mode}_report.md"

    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(report_markdown(message, payload), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}
