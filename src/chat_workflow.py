from __future__ import annotations

import json
import math
import re
import requests
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from src.llm_router import get_route
from src.stage_1_literature_discovery.deduplication import deduplicate_records
from src.stage_1_literature_discovery.export_stage_1 import (
    export_records_to_csv,
    export_records_to_json,
)
from src.stage_1_literature_discovery.metadata_normalizer import (
    normalize_openalex_record,
)
from src.stage_1_literature_discovery.ollama_client import (
    parse_research_request_with_ollama,
)
from src.stage_1_literature_discovery.query_planner import (
    build_query_plan,
    ensure_output_dir,
    generate_search_queries,
    validate_research_profile,
)
from src.stage_1_literature_discovery.scoring import rank_records
from src.stage_1_literature_discovery.scholarly_api_clients import (
    search_crossref,
    search_openalex,
)
from src.stage_1_literature_discovery.selection import filter_record
from src.stage_1_literature_discovery.selection_archive import select_top_archive
from src.stage_2_chunker import (
    build_evidence_chunks,
    build_fulltext_sections,
    load_parsed_papers,
    write_jsonl as write_chunk_jsonl,
)
from src.stage_2_pdf_matcher import (
    export_match_report_csv,
    export_match_report_json,
    load_selected_archive,
    match_pdfs_to_archive,
)
from src.stage_2_pdf_parser import export_parse_report_csv, load_archive_index, parse_pdf_collection
from src.stage_2_structured_extractor import (
    extract_with_retry,
    fallback_minimal_record,
    group_chunks_by_paper,
    load_chunks,
    record_has_substance,
    select_full_context_chunks,
    stringify,
    write_csv as write_structured_csv,
    write_jsonl as write_structured_jsonl,
    write_report as write_structured_report,
)
from src.stage_3_answer_generator import generate_answer
from src.stage_3_embedding_index import build_index
from src.stage_3_retriever import load_jsonl as load_stage3_jsonl
from src.stage_3_retriever import retrieve_evidence
from src.stage_4_dataset_exporter import (
    build_layered_exports,
    build_report as build_stage4_export_report,
    build_review_queue,
    is_curated_record,
    write_csv as write_stage4_csv,
    write_jsonl as write_stage4_jsonl,
)
from src.stage_4_chemistry_gate import evaluate_stage4_chemistry_gate
from src.stage_4_feasibility_model import build_result as build_stage4_feasibility_result
from src.stage_4_guest_featurizer import featurize_record as featurize_stage4_guest_record
from src.stage_4_guest_resolver import resolve_record as resolve_stage4_guest_record
from src.stage_4_host_featurizer import featurize_record as featurize_stage4_host_record
from src.stage_4_host_normalizer import normalize_record as normalize_stage4_host_record
from src.stage_4_labeler import build_stage2_lookup, label_record as label_stage4_record
from src.stage_4_ml_predictor import build_prediction as build_stage4_ml_prediction
from src.stage_4_ml_predictor import build_stage4_result_from_ml
from src.stage_4_precedent_index import (
    build_feature_schema,
    build_index_artifact,
    build_report as build_stage4_index_report,
    load_jsonl as load_stage4_jsonl,
    write_json as write_stage4_json,
)
from src.stage_4_precedent_retriever import load_json, retrieve_similar_cases
from src.stage_4_recommendation_engine import build_engine_result, generate_explanation
from src.stage_4_record_builder import (
    build_chunk_indexes,
    build_stage1_index,
    iter_stage4_rows,
)
from src.stage_4_route_ranker import build_result as build_stage4_route_result


STAGE1_OUTPUT_DIR = Path("outputs/stage_1")
STAGE2_OUTPUT_DIR = Path("outputs/stage_2")
STAGE3_OUTPUT_DIR = Path("outputs/stage_3")
STAGE4_OUTPUT_DIR = Path("outputs/stage_4")


@dataclass
class WorkflowResult:
    mode: str
    status: str
    response_text: str
    artifacts: Dict[str, Any]
    diagnostics: Dict[str, Any]


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def request_ollama_json(
    prompt: str,
    model: str,
    base_url: str,
    timeout_seconds: int,
    num_predict: int,
    temperature: float,
) -> Dict[str, Any]:
    payload = {
        "model": model,
        "stream": False,
        "prompt": prompt,
        "format": "json",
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
    raw = str(body.get("response", "")).strip()
    if not raw:
        raise ValueError("LLM router returned an empty JSON response.")
    return json.loads(raw)


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def infer_mode(message: str, explicit_mode: str = "auto") -> str:
    if explicit_mode and explicit_mode != "auto":
        return explicit_mode

    normalized = normalize_text(message)
    if not normalized:
        return "help"

    if any(token in normalized for token in ["workflow", "what can you do", "help", "how do i use"]):
        return "help"

    stage2_tokens = [
        "process pdf",
        "process the pdf",
        "process downloaded pdf",
        "process the downloaded pdf",
        "parse pdf",
        "extract from pdf",
        "build rag",
        "rebuild rag",
        "rebuild the extraction",
        "rebuild the precedent library",
        "ingest pdf",
        "process downloaded papers",
        "extract the downloaded papers",
    ]
    if any(token in normalized for token in stage2_tokens):
        return "stage2"

    if "pdf" in normalized and any(
        token in normalized
        for token in [
            "rebuild",
            "extract",
            "process",
            "parse",
            "ingest",
        ]
    ):
        return "stage2"

    if any(
        token in normalized
        for token in [
            "search",
            "retrieve",
            "find papers",
            "screen literature",
            "candidate papers",
            "selected archive",
            "literature discovery",
            "search 100 papers",
        ]
    ):
        return "stage1"

    return "chat"


SIMPLE_COMMON_SENSE_GUEST_TERMS = {
    "h2o",
    "water",
    "ethanol",
    "ethnol",
    "ethyl alcohol",
    "methanol",
    "propanol",
    "isopropanol",
    "acetone",
    "acetonitrile",
}


STAGE4_EXPLICIT_INTENT_TERMS = {
    "which route",
    "route should",
    "try first",
    "recommend",
    "recommendation",
    "predict",
    "prediction",
    "feasibility",
    "likely",
    "score",
    "synthesis route",
    "experimental route",
    "condition",
    "conditions",
    "recipe",
}


def should_force_stage3_common_sense(message: str) -> bool:
    normalized = normalize_text(message)
    if not normalized:
        return False
    if not any(term in normalized for term in SIMPLE_COMMON_SENSE_GUEST_TERMS):
        return False
    if any(term in normalized for term in STAGE4_EXPLICIT_INTENT_TERMS):
        return False
    return bool(any(term in normalized for term in ("ldh", "intercalat", "interlayer", "gallery")))


def route_chat_mode_with_llm(message: str) -> Dict[str, Any]:
    route = get_route("chat_mode_routing")
    prompt = (
        "Classify the user query for a local materials assistant.\n"
        "Return JSON only with keys: mode, identifier_policy, reason.\n"
        "Allowed mode values:\n"
        "- stage3: general materials/chemistry explanation, literature-grounded QA, or mixed LLM+RAG answering\n"
        "- stage4: targeted guest-host feasibility prediction or route recommendation for a specific guest in a specific LDH host\n"
        "Allowed identifier_policy values:\n"
        "- none\n"
        "- remind_if_uncertain\n"
        "Rules:\n"
        "- Questions about definitions, mechanisms, common materials knowledge, hydration water, interlayer water, or broad explanation go to stage3.\n"
        "- Questions asking if a specific new organic guest is likely to intercalate into a specific LDH host, or which route to try first, go to stage4.\n"
        "- Do not send generic LDH/common-sense questions to stage4.\n"
        "- If the guest appears to be a specific organic molecule and no exact formula/SMILES is provided, identifier_policy should be remind_if_uncertain.\n"
        "- Water/H2O and similar obvious simple species count as common-sense discussion unless the user explicitly asks for predictive route optimization.\n\n"
        f"User query:\n{message}\n"
    )
    try:
        result = request_ollama_json(
            prompt=prompt,
            model=route.model,
            base_url=route.base_url,
            timeout_seconds=route.timeout_seconds,
            num_predict=route.num_predict,
            temperature=route.temperature,
        )
    except Exception:
        result = {}

    mode = clean_text(result.get("mode", "")).lower()
    if mode not in {"stage3", "stage4"}:
        mode = "stage3"
    identifier_policy = clean_text(result.get("identifier_policy", "")).lower()
    if identifier_policy not in {"none", "remind_if_uncertain"}:
        identifier_policy = "none"
    return {
        "mode": mode,
        "identifier_policy": identifier_policy,
        "reason": clean_text(result.get("reason", "")),
    }


def build_help_text() -> str:
    return (
        "Use this assistant in natural language.\n\n"
        "You can ask it to:\n"
        "1. Search and screen literature.\n"
        "2. Download the archived paper list.\n"
        "3. Answer literature-grounded materials questions.\n"
        "4. Give chemistry-aware recommendations for likely LDH intercalation routes."
    )


def _normalize_crossref_record_inline(raw_record: dict) -> dict:
    title_list = raw_record.get("title") or []
    container_titles = raw_record.get("container-title") or []
    authors = []
    for author in raw_record.get("author", []):
        given = str(author.get("given", "") or "").strip()
        family = str(author.get("family", "") or "").strip()
        full_name = " ".join(part for part in [given, family] if part).strip()
        if full_name:
            authors.append(full_name)

    date_parts = (
        raw_record.get("published-print", {}).get("date-parts")
        or raw_record.get("published-online", {}).get("date-parts")
        or [[]]
    )
    first_date = date_parts[0] if date_parts else []
    year = first_date[0] if first_date else None
    publication_date = ""
    if first_date:
        month = first_date[1] if len(first_date) > 1 else 1
        day = first_date[2] if len(first_date) > 2 else 1
        publication_date = f"{year:04d}-{month:02d}-{day:02d}"

    return {
        "paper_id": "",
        "title": title_list[0] if title_list else "",
        "authors": ", ".join(authors),
        "document_type": raw_record.get("type", "") or "",
        "journal": container_titles[0] if container_titles else "",
        "publisher": raw_record.get("publisher", "") or "",
        "impact_factor": None,
        "year": year,
        "publication_date": publication_date,
        "doi": raw_record.get("DOI", "") or "",
        "doi_normalized": _normalize_doi(raw_record.get("DOI", "") or ""),
        "abstract": raw_record.get("abstract", "") or "",
        "keywords": ", ".join(raw_record.get("subject", []) or []),
        "source_url": raw_record.get("URL", "") or "",
        "open_access_url": "",
        "citation_count": raw_record.get("is-referenced-by-count"),
        "citation_source": "crossref",
        "source_database": "crossref",
        "source_record_id": raw_record.get("DOI", "") or "",
        "retrieved_at": "",
        "pdf_available": False,
        "pdf_file_path": "",
        "pdf_status": "unknown",
        "notes": "",
    }


def _normalize_doi(doi: str) -> str:
    normalized = str(doi or "").strip().lower()
    normalized = normalized.replace("https://doi.org/", "")
    normalized = normalized.replace("http://doi.org/", "")
    normalized = normalized.replace("doi:", "")
    return normalized.strip()


def _assign_paper_ids(records: list[dict]) -> list[dict]:
    assigned_records = []
    for index, record in enumerate(records, start=1):
        enriched_record = dict(record)
        enriched_record["paper_id"] = f"PAPER_{index:04d}"
        assigned_records.append(enriched_record)
    return assigned_records


def run_stage1_workflow(
    project_root: Path,
    user_request: str,
    model_override: str = "",
    per_page_override: int | None = None,
) -> WorkflowResult:
    default_route = get_route("stage1_request_parsing", model_override=model_override or None)
    output_dir = ensure_output_dir(project_root / STAGE1_OUTPUT_DIR)
    run_id = f"stage1_run_{utc_stamp()}"
    run_output_dir = ensure_output_dir(output_dir / "runs" / run_id)

    profile = parse_research_request_with_ollama(
        user_request=user_request,
        model=default_route.model,
    )
    profile = validate_research_profile(profile)
    queries = generate_search_queries(profile)
    query_plan = build_query_plan(user_request=user_request, profile=profile, queries=queries)
    candidate_pool_size = int(profile.get("candidate_pool_size", 50))
    selected_archive_size = int(profile.get("selected_archive_size", 10))
    per_query_fetch_size = per_page_override or max(
        5,
        math.ceil(candidate_pool_size / max(len(queries), 1)),
    )

    latest_query_plan_path = output_dir / "stage_1_query_plan.json"
    run_query_plan_path = run_output_dir / "stage_1_query_plan.json"
    query_plan_payload = json.dumps(query_plan, ensure_ascii=False, indent=2)
    latest_query_plan_path.write_text(
        query_plan_payload,
        encoding="utf-8",
    )
    run_query_plan_path.write_text(
        json.dumps(query_plan, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    all_records: List[Dict[str, Any]] = []
    for query in queries:
        openalex_response = search_openalex(query=query, per_page=per_query_fetch_size)
        for raw_record in openalex_response.get("results", []):
            all_records.append(normalize_openalex_record(raw_record))

        crossref_response = search_crossref(query=query, rows=per_query_fetch_size)
        for raw_record in crossref_response.get("message", {}).get("items", []):
            all_records.append(_normalize_crossref_record_inline(raw_record))

    deduplicated_records = _assign_paper_ids(deduplicate_records(all_records))
    kept_records = []
    rejected_records = []
    for record in deduplicated_records:
        decision = filter_record(record, profile)
        record["selection_decision"] = decision
        if decision["keep"]:
            kept_records.append(record)
        else:
            rejected_records.append(record)

    ranked_kept_records = rank_records(kept_records, profile)
    candidate_pool_records = ranked_kept_records[:candidate_pool_size]
    selected_archive_records = select_top_archive(candidate_pool_records, selected_archive_size)

    export_records_to_json(candidate_pool_records, output_dir / "stage_1_filtered_records.json")
    export_records_to_csv(candidate_pool_records, output_dir / "stage_1_filtered_records.csv")
    export_records_to_json(rejected_records, output_dir / "stage_1_rejected_records.json")
    export_records_to_json(selected_archive_records, output_dir / "stage_1_selected_archive.json")
    export_records_to_csv(selected_archive_records, output_dir / "stage_1_selected_archive.csv")

    kept_json_path = export_records_to_json(candidate_pool_records, run_output_dir / "stage_1_filtered_records.json")
    kept_csv_path = export_records_to_csv(candidate_pool_records, run_output_dir / "stage_1_filtered_records.csv")
    rejected_json_path = export_records_to_json(rejected_records, run_output_dir / "stage_1_rejected_records.json")
    archive_json_path = export_records_to_json(selected_archive_records, run_output_dir / "stage_1_selected_archive.json")
    archive_csv_path = export_records_to_csv(selected_archive_records, run_output_dir / "stage_1_selected_archive.csv")

    archive_preview = [
        {
            "paper_id": record.get("paper_id", ""),
            "title": record.get("title", ""),
            "year": record.get("year", ""),
            "journal": record.get("journal", ""),
            "doi": record.get("doi_normalized", "") or record.get("doi", ""),
        }
        for record in selected_archive_records[:8]
    ]
    preview_lines = [
        f"{row['paper_id']} | {row['year']} | {row['journal']} | {row['title']}"
        for row in archive_preview
    ]
    response_text = (
        f"Literature search completed. I screened the candidate pool and archived the top {len(selected_archive_records)} papers. "
        f"Candidate pool: {len(candidate_pool_records)}. Rejected: {len(rejected_records)}.\n\n"
        f"Archive ID: {run_id}\n"
        "Archived paper preview:\n"
        + ("\n".join(f"- {line}" for line in preview_lines) if preview_lines else "- none")
        + "\n\nYou can download the full archive files below."
    )
    return WorkflowResult(
        mode="stage1",
        status="success",
        response_text=response_text,
        artifacts={
            "query_plan": str(run_query_plan_path),
            "filtered_records_json": str(kept_json_path),
            "filtered_records_csv": str(kept_csv_path),
            "rejected_records_json": str(rejected_json_path),
            "selected_archive_json": str(archive_json_path),
            "selected_archive_csv": str(archive_csv_path),
        },
        diagnostics={
            "candidate_pool_target": candidate_pool_size,
            "selected_archive_target": selected_archive_size,
            "per_query_fetch_size": per_query_fetch_size,
            "query_count": len(queries),
            "selected_archive_count": len(selected_archive_records),
            "candidate_pool_count": len(candidate_pool_records),
            "rejected_count": len(rejected_records),
            "run_id": run_id,
            "run_output_dir": str(run_output_dir),
            "selected_archive_preview": archive_preview,
        },
    )


def rename_matched_pdfs(pdf_dir: Path, match_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    renamed = []
    skipped = []
    collisions = []

    for row in match_results:
        if row.get("match_status") != "matched":
            continue

        source_name = str(row.get("pdf_file_name", "")).strip()
        paper_id = str(row.get("matched_paper_id", "")).strip()
        if not source_name or not paper_id:
            continue

        source_path = pdf_dir / source_name
        target_path = pdf_dir / f"{paper_id}.pdf"
        if not source_path.exists():
            skipped.append({"source": str(source_path), "reason": "source_missing"})
            continue

        if source_path.name.lower() == target_path.name.lower():
            skipped.append({"source": source_path.name, "reason": "already_standardized"})
            continue

        if target_path.exists():
            collisions.append(
                {
                    "source": source_path.name,
                    "target": target_path.name,
                    "reason": "target_exists",
                }
            )
            continue

        source_path.rename(target_path)
        renamed.append({"from": source_path.name, "to": target_path.name})

    return {
        "renamed_count": len(renamed),
        "skipped_count": len(skipped),
        "collision_count": len(collisions),
        "renamed": renamed,
        "skipped": skipped,
        "collisions": collisions,
    }


def run_stage2_structured_extraction(
    chunks_path: Path,
    jsonl_output: Path,
    csv_output: Path,
    report_output: Path,
    model_override: str = "",
    max_input_chars: int = 6500,
    max_chunks: int = 7,
    max_papers: int = 0,
) -> Dict[str, Any]:
    route = get_route("stage2_structured_extraction", model_override=model_override or None)
    all_chunks = load_chunks(chunks_path)
    grouped = group_chunks_by_paper(all_chunks)

    paper_ids = sorted(grouped)
    if max_papers and max_papers > 0:
        paper_ids = paper_ids[:max_papers]

    all_records: List[Dict[str, Any]] = []
    report_rows: List[Dict[str, Any]] = []

    focus = (
        "Prioritize Stage 4 prediction readiness. Extract the most specific host composition actually used in the intercalation experiment, "
        "guest identity, route, synthesis conditions, interlayer anion state if available, direct structural proof of intercalation, "
        "basal spacing or d003 evidence, and only the mechanistic interpretation that helps explain intercalation behavior."
    )

    for paper_id in paper_ids:
        paper_chunks = grouped[paper_id]
        paper_title = stringify(paper_chunks[0].get("paper_title")) if paper_chunks else ""
        doi = stringify(paper_chunks[0].get("doi")) if paper_chunks else ""
        try:
            normalized_records, selected_chunk_count = extract_with_retry(
                paper_id=paper_id,
                paper_title=paper_title,
                doi=doi,
                paper_chunks=paper_chunks,
                extraction_focus=focus,
                model=route.model,
                base_url=route.base_url,
                timeout_seconds=route.timeout_seconds,
                max_input_chars=max_input_chars,
                max_chunks=max_chunks,
            )
            normalized_records = [record for record in normalized_records if record_has_substance(record)]
            if not normalized_records:
                raise ValueError("empty_or_low_information_record")
            all_records.extend(normalized_records)
            report_rows.append(
                {
                    "paper_id": paper_id,
                    "paper_title": paper_title,
                    "status": "success",
                    "selected_chunk_count": selected_chunk_count,
                    "record_count": len(normalized_records),
                    "message": "",
                }
            )
        except Exception as exc:
            fallback_chunks = select_full_context_chunks(
                paper_chunks,
                max_input_chars=max_input_chars,
                max_chunks=max_chunks,
            )
            all_records.append(
                fallback_minimal_record(
                    paper_id=paper_id,
                    paper_title=paper_title,
                    doi=doi,
                    paper_chunks=fallback_chunks,
                )
            )
            report_rows.append(
                {
                    "paper_id": paper_id,
                    "paper_title": paper_title,
                    "status": "partial",
                    "selected_chunk_count": len(fallback_chunks),
                    "record_count": 1,
                    "message": str(exc),
                }
            )

    write_structured_jsonl(all_records, jsonl_output)
    write_structured_csv(all_records, csv_output)
    write_structured_report(report_rows, report_output)
    return {
        "record_count": len(all_records),
        "paper_count": len(paper_ids),
        "report_rows": report_rows,
        "model": route.model,
    }


def run_stage4_build_chain(project_root: Path) -> Dict[str, Any]:
    structured_path = project_root / "outputs/stage_2/extracted/structured_experiments.jsonl"
    chunks_path = project_root / "outputs/stage_2/extracted/evidence_chunks.jsonl"
    stage1_path = project_root / "outputs/stage_1/stage_1_filtered_records.json"

    structured_records = load_stage4_jsonl(structured_path)
    chunk_records = load_stage4_jsonl(chunks_path)
    stage1_records = []
    if stage1_path.exists():
        loaded = json.loads(stage1_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            stage1_records = loaded

    chunks_by_id, chunks_by_paper = build_chunk_indexes(chunk_records)
    stage1_index = build_stage1_index(stage1_records)

    candidate_rows = list(
        iter_stage4_rows(
            structured_records=structured_records,
            chunks_by_id=chunks_by_id,
            chunks_by_paper=chunks_by_paper,
            stage1_index=stage1_index,
        )
    )
    candidate_path = project_root / "outputs/stage_4/stage_4_candidate_records.jsonl"
    write_stage4_jsonl(candidate_path, candidate_rows)

    host_normalized = [normalize_stage4_host_record(record) for record in candidate_rows]
    host_normalized_path = project_root / "outputs/stage_4/stage_4_host_normalized_records.jsonl"
    write_stage4_jsonl(host_normalized_path, host_normalized)

    guest_resolved = [resolve_stage4_guest_record(record) for record in host_normalized]
    guest_resolved_path = project_root / "outputs/stage_4/stage_4_guest_resolved_records.jsonl"
    write_stage4_jsonl(guest_resolved_path, guest_resolved)
    guest_review_queue = [record for record in guest_resolved if record.get("manual_review_required")]
    write_stage4_jsonl(project_root / "outputs/stage_4/stage_4_guest_resolution_review_queue.jsonl", guest_review_queue)

    descriptor_ready = [featurize_stage4_guest_record(record) for record in guest_resolved]
    descriptor_ready_path = project_root / "outputs/stage_4/stage_4_descriptor_ready_records.jsonl"
    write_stage4_jsonl(descriptor_ready_path, descriptor_ready)
    descriptor_failures = [record for record in descriptor_ready if not record.get("descriptor_vector_ready")]
    write_stage4_jsonl(project_root / "outputs/stage_4/stage_4_guest_descriptor_failures.jsonl", descriptor_failures)

    stage2_lookup = build_stage2_lookup(structured_records)
    labeled_records = [
        label_stage4_record(record, stage2_lookup.get(str(record.get("paper_id", "")).strip()))
        for record in descriptor_ready
    ]
    labeled_path = project_root / "outputs/stage_4/stage_4_labeled_records.jsonl"
    write_stage4_jsonl(labeled_path, labeled_records)

    host_featured = [featurize_stage4_host_record(record) for record in labeled_records]
    host_featured_path = project_root / "outputs/stage_4/stage_4_host_featured_records.jsonl"
    write_stage4_jsonl(host_featured_path, host_featured)

    direct_records, deferred_records, context_records = build_layered_exports(host_featured)
    curated_records = [record for record in direct_records if is_curated_record(record)]
    review_queue = build_review_queue(direct_records + deferred_records + context_records)

    write_stage4_jsonl(project_root / "outputs/stage_4/stage_4_curated_records.jsonl", curated_records)
    write_stage4_jsonl(project_root / "outputs/stage_4/stage_4_direct_prediction_records.jsonl", direct_records)
    write_stage4_jsonl(project_root / "outputs/stage_4/stage_4_deferred_curation_records.jsonl", deferred_records)
    write_stage4_jsonl(project_root / "outputs/stage_4/stage_4_context_records.jsonl", context_records)
    write_stage4_jsonl(project_root / "outputs/stage_4/stage_4_review_queue.jsonl", review_queue)
    write_stage4_csv(project_root / "outputs/stage_4/stage_4_descriptor_table.csv", host_featured)

    export_report = build_stage4_export_report(
        host_featured,
        curated_records,
        direct_records,
        deferred_records,
        context_records,
        review_queue,
    )
    write_stage4_json(project_root / "outputs/stage_4/stage_4_dataset_exporter_report.json", export_report)

    feature_names = build_feature_schema(direct_records + deferred_records)
    primary_artifact = build_index_artifact(direct_records, feature_names, "primary")
    secondary_artifact = build_index_artifact(deferred_records, feature_names, "secondary")
    write_stage4_json(project_root / "outputs/stage_4/stage_4_precedent_index_primary.json", primary_artifact)
    write_stage4_json(project_root / "outputs/stage_4/stage_4_precedent_index_secondary.json", secondary_artifact)
    manifest = {
        "schema_version": "stage4_precedent_index_manifest_v1",
        "primary_index_path": "outputs/stage_4/stage_4_precedent_index_primary.json",
        "secondary_index_path": "outputs/stage_4/stage_4_precedent_index_secondary.json",
        "feature_names": feature_names,
        "primary_record_count": len(direct_records),
        "secondary_record_count": len(deferred_records),
    }
    write_stage4_json(project_root / "outputs/stage_4/stage_4_precedent_index_manifest.json", manifest)
    index_report = build_stage4_index_report(direct_records, deferred_records, feature_names)
    write_stage4_json(project_root / "outputs/stage_4/stage_4_precedent_index_report.json", index_report)

    return {
        "candidate_row_count": len(candidate_rows),
        "direct_prediction_record_count": len(direct_records),
        "deferred_curation_record_count": len(deferred_records),
        "context_record_count": len(context_records),
        "curated_record_count": len(curated_records),
        "review_queue_count": len(review_queue),
    }


def run_stage2_workflow(
    project_root: Path,
    message: str,
    pdf_dir_name: str = "PDF",
    stage2_model_override: str = "",
) -> WorkflowResult:
    archive_path = project_root / "outputs/stage_1/stage_1_selected_archive.json"
    pdf_dir = project_root / pdf_dir_name
    if not archive_path.exists():
        raise FileNotFoundError("Stage 1 selected archive is missing. Run Stage 1 first.")
    if not pdf_dir.exists():
        raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")

    archive_records = load_selected_archive(archive_path)
    match_results = match_pdfs_to_archive(archive_records, pdf_dir)
    match_csv = export_match_report_csv(match_results, project_root / "outputs/stage_2/pdf_match_report.csv")
    match_json = export_match_report_json(match_results, project_root / "outputs/stage_2/pdf_match_report.json")
    rename_summary = rename_matched_pdfs(pdf_dir, match_results)

    archive_index = load_archive_index(archive_path)
    parsed_papers, parse_report_rows = parse_pdf_collection(
        pdf_dir=pdf_dir,
        archive_index=archive_index,
        md_output_dir=project_root / "outputs/stage_2/parsed_papers_md",
        json_output_dir=project_root / "outputs/stage_2/parsed_papers_json",
    )
    parse_report_path = export_parse_report_csv(parse_report_rows, project_root / "outputs/stage_2/parse_report.csv")

    parsed_papers_loaded = load_parsed_papers(project_root / "outputs/stage_2/parsed_papers_json")
    sections = build_fulltext_sections(parsed_papers_loaded)
    chunks = build_evidence_chunks(sections, parsed_papers_loaded, max_chars=1800)
    sections_path = write_chunk_jsonl(sections, project_root / "outputs/stage_2/extracted/paper_fulltext_sections.jsonl")
    chunks_path = write_chunk_jsonl(chunks, project_root / "outputs/stage_2/extracted/evidence_chunks.jsonl")

    extraction_summary = run_stage2_structured_extraction(
        chunks_path=chunks_path,
        jsonl_output=project_root / "outputs/stage_2/extracted/structured_experiments.jsonl",
        csv_output=project_root / "outputs/stage_2/extracted/materials_extracted_table.csv",
        report_output=project_root / "outputs/stage_2/extracted/extraction_report.csv",
        model_override=stage2_model_override,
    )

    embedding_result = build_index(
        chunks_jsonl=project_root / "outputs/stage_2/extracted/evidence_chunks.jsonl",
        index_path=project_root / "outputs/stage_3/embedding_index.faiss",
        metadata_path=project_root / "outputs/stage_3/embedding_metadata.json",
        batch_size=32,
    )

    stage4_summary = run_stage4_build_chain(project_root)
    matched_count = sum(1 for row in match_results if row.get("match_status") == "matched")
    unmatched_count = len(match_results) - matched_count
    success_count = sum(1 for paper in parsed_papers if paper.get("parse_status") == "success")

    response_text = (
        f"Stage 2 completed. I matched {matched_count} PDFs, parsed {success_count} papers, extracted {extraction_summary['record_count']} structured records, "
        f"rebuilt the Stage 3 embedding index, and refreshed the Stage 4 precedent library."
    )
    return WorkflowResult(
        mode="stage2",
        status="success",
        response_text=response_text,
        artifacts={
            "pdf_match_csv": str(match_csv),
            "pdf_match_json": str(match_json),
            "parse_report_csv": str(parse_report_path),
            "fulltext_sections_jsonl": str(sections_path),
            "evidence_chunks_jsonl": str(chunks_path),
            "structured_records_jsonl": str(project_root / "outputs/stage_2/extracted/structured_experiments.jsonl"),
            "structured_records_csv": str(project_root / "outputs/stage_2/extracted/materials_extracted_table.csv"),
            "embedding_index": str(project_root / "outputs/stage_3/embedding_index.faiss"),
            "embedding_metadata": str(project_root / "outputs/stage_3/embedding_metadata.json"),
            "stage4_manifest": str(project_root / "outputs/stage_4/stage_4_precedent_index_manifest.json"),
        },
        diagnostics={
            "matched_pdf_count": matched_count,
            "unmatched_pdf_count": unmatched_count,
            "rename_summary": rename_summary,
            "embedding_result": embedding_result,
            "stage4_summary": stage4_summary,
        },
    )


def run_stage3_workflow(
    project_root: Path,
    user_query: str,
    answer_model_override: str = "",
    embedding_model_override: str = "",
) -> WorkflowResult:
    structured_path = project_root / "outputs/stage_2/extracted/structured_experiments.jsonl"
    chunks_path = project_root / "outputs/stage_2/extracted/evidence_chunks.jsonl"
    if not structured_path.exists() or not chunks_path.exists():
        raise FileNotFoundError("Stage 2 outputs are missing. Run Stage 2 first.")

    structured_records = load_stage3_jsonl(structured_path)
    evidence_chunks = load_stage3_jsonl(chunks_path)
    retrieval_result = retrieve_evidence(
        user_query=user_query,
        structured_records=structured_records,
        evidence_chunks=evidence_chunks,
        top_k_papers=5,
        top_k_chunks=8,
        retrieval_mode="hybrid",
        embedding_index_path=str(project_root / "outputs/stage_3/embedding_index.faiss"),
        embedding_metadata_path=str(project_root / "outputs/stage_3/embedding_metadata.json"),
        embedding_model_override=embedding_model_override,
    )
    answer_result = generate_answer(
        user_query=user_query,
        retrieval_result=retrieval_result,
        model_override=answer_model_override,
    )
    return WorkflowResult(
        mode="stage3",
        status="success",
        response_text=str(answer_result.get("answer", "")).strip(),
        artifacts={},
        diagnostics={
            "answer_status": answer_result.get("answer_status", ""),
            "model_route": answer_result.get("model_route", {}),
            "retrieval_query": retrieval_result.get("query", {}),
            "answer_strategy": retrieval_result.get("query", {}).get("answer_strategy", ""),
            "corrected_query": retrieval_result.get("query", {}).get("corrected_query", ""),
            "top_paper_count": len(retrieval_result.get("top_papers", [])),
            "top_chunk_count": len(retrieval_result.get("top_chunks", [])),
        },
    )


KNOWN_HOST_PATTERNS = [
    r"\bzn\s*[/\-]?\s*al(?:\s*[/\-]?\s*ldh)?\b",
    r"\bmg\s*[/\-]?\s*al(?:\s*[/\-]?\s*ldh)?\b",
    r"\bni\s*[/\-]?\s*fe(?:\s*[/\-]?\s*ldh)?\b",
    r"\bni\s*[/\-]?\s*al(?:\s*[/\-]?\s*ldh)?\b",
    r"\bca\s*[/\-]?\s*al(?:\s*[/\-]?\s*ldh)?\b",
    r"\bco\s*[/\-]?\s*al(?:\s*[/\-]?\s*ldh)?\b",
    r"\b[a-z]{2}\s*[/\-]?\s*[a-z]{2}(?:\s*[/\-]?\s*ldh)\b",
    r"\blayered double hydroxide\b",
    r"\bldh\b",
]

ROUTE_PATTERNS = {
    "ion exchange": [r"ion exchange", r"anion exchange"],
    "coprecipitation": [r"co-precipitation", r"coprecipitation", r"co precipitation"],
    "reconstruction": [r"reconstruction", r"memory effect"],
    "hydrothermal": [r"hydrothermal"],
}

GUEST_STOPWORDS = {
    "would",
    "likely",
    "feasible",
    "feasibility",
    "can",
    "could",
    "should",
    "maybe",
    "probably",
    "possibly",
    "intercalate",
    "intercalated",
    "intercalation",
    "route",
    "first",
    "most",
    "plausible",
    "recommend",
    "recommendation",
    "predict",
    "whether",
    "into",
    "in",
    "for",
    "of",
    "to",
    "an",
    "a",
    "the",
    "be",
}


def extract_host_phrase(message: str) -> str:
    for pattern in KNOWN_HOST_PATTERNS:
        match = re.search(pattern, message, re.IGNORECASE)
        if match:
            return match.group(0).strip()
    return ""


def extract_explicit_formula(message: str) -> str:
    patterns = [
        r"\bformula\s*[:=]\s*([A-Za-z0-9\[\]\(\)\+\-\.\u00b7]+)",
        r"\bmolecular formula\s*[:=]\s*([A-Za-z0-9\[\]\(\)\+\-\.\u00b7]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, message, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return ""


def extract_explicit_smiles(message: str) -> str:
    patterns = [
        r"\bsmiles\s*[:=]\s*([^\s,;]+)",
        r"\bcanonical smiles\s*[:=]\s*([^\s,;]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, message, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return ""


def clean_guest_candidate(candidate: str) -> str:
    text = re.sub(r"[,:;?!.]+", " ", candidate)
    text = re.sub(r"\s+", " ", text).strip()
    words = [word for word in text.split() if word.lower() not in GUEST_STOPWORDS]
    return " ".join(words).strip()


def extract_guest_phrase(message: str, host_phrase: str) -> str:
    explicit = re.search(r"\bguest\s*[:=]\s*([A-Za-z0-9\-\(\),/ ]+)", message, re.IGNORECASE)
    if explicit:
        return clean_guest_candidate(explicit.group(1))

    patterns = [
        r"intercalation of (?P<guest>.+?) into ",
        r"whether (?P<guest>.+?) be intercalat",
        r"whether (?P<guest>.+?) can be intercalat",
        r"whether (?P<guest>.+?) can intercalat",
        r"would (?P<guest>.+?) be intercalat",
        r"would (?P<guest>.+?) intercalat",
        r"can (?P<guest>.+?) be intercalat",
        r"can (?P<guest>.+?) intercalat",
        r"could (?P<guest>.+?) be intercalat",
        r"could (?P<guest>.+?) intercalat",
        r"with (?P<guest>.+?)(?:,| which| what| how| is| are| should| could)",
    ]
    for pattern in patterns:
        match = re.search(pattern, message, re.IGNORECASE)
        if match:
            cleaned = clean_guest_candidate(match.group("guest"))
            if cleaned:
                return cleaned

    if host_phrase:
        host_match = re.search(re.escape(host_phrase), message, re.IGNORECASE)
        if host_match:
            prefix = clean_guest_candidate(message[: host_match.start()])
            suffix = clean_guest_candidate(message[host_match.end() :])
            if prefix:
                return prefix.split()[-3:] and " ".join(prefix.split()[-3:])
            if suffix:
                return " ".join(suffix.split()[:3])
    return ""


def extract_route_hint(message: str) -> str:
    lowered = message.lower()
    for label, patterns in ROUTE_PATTERNS.items():
        if any(re.search(pattern, lowered, re.IGNORECASE) for pattern in patterns):
            return label
    return ""


def build_stage4_query_seed(message: str) -> Dict[str, Any]:
    host_phrase = extract_host_phrase(message)
    guest_phrase = extract_guest_phrase(message, host_phrase)
    route_hint = extract_route_hint(message)
    explicit_formula = extract_explicit_formula(message)
    explicit_smiles = extract_explicit_smiles(message)

    if not host_phrase or not guest_phrase:
        raise ValueError(
            "Stage 4 needs both a host and a guest in the question. Example: "
            "'Would cefadroxil likely intercalate into ZnAl-LDH, and which route should I try first?'"
        )

    return {
        "record_id": "QUERY_000001",
        "paper_id": "",
        "record_version": "stage4_query_v1",
        "record_status": "query",
        "paper_title": "",
        "doi": "",
        "journal": "",
        "year": None,
        "source_database": "user_query",
        "source_record_id": "",
        "supporting_chunk_ids": [],
        "supporting_section_types": [],
        "supporting_quotes_summary": "",
        "stage4_placement_layer": "direct_prediction_ready",
        "stage4_placement_reasons": ["generated_from_natural_language_query"],
        "stage4_prediction_candidate": True,
        "stage4_context_retained": False,
        "host_label_raw": host_phrase,
        "host_family_normalized": "",
        "host_composition_normalized": "",
        "divalent_metal": "",
        "trivalent_metal": "",
        "host_m2_m3_ratio_text": "",
        "host_m2_m3_ratio_numeric": None,
        "host_initial_interlayer_anion": "",
        "host_initial_basal_spacing_nm": None,
        "host_crystallinity_note": "",
        "host_morphology_note": "",
        "host_identity_confidence": "low",
        "host_descriptor_source": "user_query",
        "guest_label_raw": guest_phrase,
        "guest_name_normalized": "",
        "guest_aliases": [],
        "guest_formula": explicit_formula,
        "guest_smiles": explicit_smiles,
        "guest_identifier_provided_by_user": bool(explicit_formula or explicit_smiles),
        "guest_inchi_key": "",
        "guest_charge_text": "prospective intercalant",
        "guest_formal_charge": None,
        "guest_molecular_weight": None,
        "guest_heavy_atom_count": None,
        "guest_hbond_donor_count": None,
        "guest_hbond_acceptor_count": None,
        "guest_rotatable_bond_count": None,
        "guest_ring_count": None,
        "guest_aromatic_ring_count": None,
        "guest_tpsa": None,
        "guest_logp": None,
        "guest_carboxylate_count": None,
        "guest_sulfonate_count": None,
        "guest_phosphate_count": None,
        "guest_hydroxyl_count": None,
        "guest_amine_count": None,
        "guest_amide_count": None,
        "guest_max_length_angstrom": None,
        "guest_min_width_angstrom": None,
        "guest_estimated_volume": None,
        "guest_dipole_moment": None,
        "guest_partial_charge_summary": "",
        "guest_homo_lumo_gap_proxy": None,
        "guest_identity_confidence": "low",
        "guest_structure_status": "unresolved",
        "guest_descriptor_level": "basic",
        "guest_descriptor_source": "explicit_identifier" if (explicit_formula or explicit_smiles) else "manual_entry",
        "route_label_raw": route_hint,
        "route_class": "",
        "route_subtype": "",
        "condition_pH_text": "",
        "condition_pH_numeric": None,
        "condition_temperature_text": "",
        "condition_temperature_c": None,
        "condition_time_text": "",
        "condition_time_hours": None,
        "condition_solvent": "",
        "condition_guest_loading_text": "",
        "condition_atmosphere": "",
        "condition_post_treatment": "",
        "condition_extraction_confidence": "low",
        "condition_missingness_note": "query_only",
        "intercalation_outcome_label": "no_clear_evidence",
        "intercalation_success_score": None,
        "xrd_evidence_present": False,
        "ftir_evidence_present": False,
        "elemental_analysis_evidence_present": False,
        "thermal_analysis_evidence_present": False,
        "microscopy_evidence_present": False,
        "spectroscopy_other_evidence_present": False,
        "basal_spacing_change_reported": False,
        "initial_basal_spacing_nm": None,
        "final_basal_spacing_nm": None,
        "basal_spacing_delta_nm": None,
        "orientation_or_arrangement_note": "",
        "evidence_strength": "weak",
        "evidence_summary": "",
        "outcome_label_source": "query_only",
        "descriptor_vector_ready": False,
        "similarity_index_ready": False,
        "training_row_eligible": False,
        "training_exclusion_reason": "query_only",
        "manual_review_required": False,
        "manual_review_reason": "",
        "notes": f"nl_query={message}",
        "stage2_source_record_id": "",
        "stage2_linked_chunk_ids": [],
        "stage2_guest_species_all": [guest_phrase],
        "stage2_characterization_methods": [],
        "stage2_synthesis_method": "",
        "stage2_intercalation_evidence": "",
        "stage2_basal_spacing_or_d003": "",
        "stage2_confidence": None,
    }


def build_stage4_query_record(message: str) -> Dict[str, Any]:
    seed = build_stage4_query_seed(message)
    host_normalized = normalize_stage4_host_record(seed)
    guest_resolved = resolve_stage4_guest_record(host_normalized)
    guest_featurized = featurize_stage4_guest_record(guest_resolved)
    host_featurized = featurize_stage4_host_record(guest_featurized)
    host_featurized["record_id"] = "QUERY_000001"
    host_featurized["source_database"] = "user_query"
    host_featurized["manual_review_required"] = False
    host_featurized["manual_review_reason"] = ""
    host_featurized["record_status"] = "query"
    host_featurized["stage4_placement_layer"] = "direct_prediction_ready"
    return host_featurized


def build_stage4_identifier_notice(query_record: Dict[str, Any], identifier_policy: str = "none") -> str:
    if identifier_policy != "remind_if_uncertain":
        return ""
    if bool(query_record.get("guest_identifier_provided_by_user")):
        return ""
    guest_name = clean_text(query_record.get("guest_name_normalized", "")) or clean_text(query_record.get("guest_label_raw", ""))
    guest_confidence = clean_text(query_record.get("guest_identity_confidence", "")).lower()
    descriptor_ready = bool(query_record.get("descriptor_vector_ready"))
    if descriptor_ready and guest_confidence == "high":
        return ""
    if not guest_name:
        return "Identifier reminder: if you want a more reliable prediction for the guest, add a molecular formula or SMILES string."
    return (
        f"Identifier reminder: the guest `{guest_name}` is not pinned down with maximum certainty. "
        "If you want a more reliable prediction, add `formula:` or `SMILES:` in the question."
    )


def build_stage4_identity_block(query_record: Dict[str, Any]) -> str:
    host = clean_text(query_record.get("host_composition_normalized", "")) or clean_text(query_record.get("host_label_raw", ""))
    guest = clean_text(query_record.get("guest_name_normalized", "")) or clean_text(query_record.get("guest_label_raw", ""))
    formula = clean_text(query_record.get("guest_formula", ""))
    smiles = clean_text(query_record.get("guest_smiles", ""))
    lines = [
        "Resolved Query Identity:",
        f"- Host: {host or 'unknown'}",
        f"- Guest: {guest or 'unknown'}",
        f"- Formula: {formula or 'not provided'}",
        f"- SMILES: {smiles or 'not provided'}",
        "",
    ]
    return "\n".join(lines)


def run_stage4_workflow(
    project_root: Path,
    user_query: str,
    recommendation_model_override: str = "",
    identifier_policy: str = "none",
) -> WorkflowResult:
    manifest_path = project_root / "outputs/stage_4/stage_4_precedent_index_manifest.json"
    primary_index_path = project_root / "outputs/stage_4/stage_4_precedent_index_primary.json"
    secondary_index_path = project_root / "outputs/stage_4/stage_4_precedent_index_secondary.json"
    if not manifest_path.exists():
        raise FileNotFoundError("Stage 4 precedent index is missing. Run Stage 2 processing first.")

    query_record = build_stage4_query_record(user_query)
    identifier_notice = build_stage4_identifier_notice(query_record, identifier_policy=identifier_policy)
    chemistry_gate = evaluate_stage4_chemistry_gate(query_record)
    if not chemistry_gate.get("allow_prediction", True):
        identity_block = build_stage4_identity_block(query_record)
        final_text = f"{identity_block}{clean_text(chemistry_gate.get('recommendation_text', ''))}".strip()
        if identifier_notice:
            final_text = f"{final_text}\n\n{identifier_notice}".strip()

        gate_result = {
            "query": {
                "record_id": clean_text(query_record.get("record_id", "")),
                "host_composition_normalized": clean_text(query_record.get("host_composition_normalized", "")),
                "guest_label_raw": clean_text(query_record.get("guest_label_raw", "")),
                "guest_name_normalized": clean_text(query_record.get("guest_name_normalized", "")),
                "guest_formula": clean_text(query_record.get("guest_formula", "")),
                "guest_smiles": clean_text(query_record.get("guest_smiles", "")),
            },
            "recommendation_text": final_text,
            "recommendation_status": "chemistry_gate_blocked",
            "chemistry_gate": chemistry_gate,
            "feasibility_label": "unlikely",
            "feasibility_score": 0.05,
            "feasibility_confidence": 0.9,
            "route_top_choice": "",
            "route_rankings": [],
            "similar_case_count": 0,
        }
        output_path = project_root / "outputs/stage_4/stage_4_recommendation_result.json"
        output_path.write_text(json.dumps(gate_result, ensure_ascii=False, indent=2), encoding="utf-8")

        return WorkflowResult(
            mode="stage4",
            status="success",
            response_text=final_text,
            artifacts={"recommendation_result_json": str(output_path)},
            diagnostics={
                "parsed_query_record": {
                    "host_label_raw": query_record.get("host_label_raw", ""),
                    "host_composition_normalized": query_record.get("host_composition_normalized", ""),
                    "guest_label_raw": query_record.get("guest_label_raw", ""),
                    "guest_name_normalized": query_record.get("guest_name_normalized", ""),
                    "guest_formula": query_record.get("guest_formula", ""),
                    "guest_smiles": query_record.get("guest_smiles", ""),
                    "guest_identifier_provided_by_user": query_record.get("guest_identifier_provided_by_user", False),
                    "route_hint": query_record.get("route_label_raw", ""),
                    "descriptor_vector_ready": query_record.get("descriptor_vector_ready", False),
                },
                "recommendation_status": "chemistry_gate_blocked",
                "chemistry_gate_label": chemistry_gate.get("gate_label", ""),
                "chemistry_gate_reasons": chemistry_gate.get("reasons", []),
                "identifier_notice": identifier_notice,
                "prediction_mode": "chemistry_gate",
            },
        )
    manifest = load_json(manifest_path)
    primary_index = load_json(primary_index_path)
    secondary_index = load_json(secondary_index_path)
    ml_prediction = build_stage4_ml_prediction(
        query_record=query_record,
        training_path=str(project_root / "outputs/stage_4/stage_4_host_featured_records.jsonl"),
    )
    similar_cases = retrieve_similar_cases(
        query_record=query_record,
        feature_names=manifest.get("feature_names", []),
        primary_entries=primary_index.get("entries", []),
        secondary_entries=secondary_index.get("entries", []),
        top_k=5,
    )
    route_result = build_stage4_result_from_ml(query_record, ml_prediction, similar_cases)
    explanation_block = generate_explanation(route_result, model_override=recommendation_model_override)
    final_result = build_engine_result(route_result, explanation_block)
    identity_block = build_stage4_identity_block(query_record)
    final_text = f"{identity_block}{clean_text(final_result.get('recommendation_text', ''))}".strip()
    if identifier_notice:
        final_text = f"{final_text}\n\n{identifier_notice}".strip()
    final_result["recommendation_text"] = final_text
    output_path = project_root / "outputs/stage_4/stage_4_recommendation_result.json"
    output_path.write_text(json.dumps(final_result, ensure_ascii=False, indent=2), encoding="utf-8")

    return WorkflowResult(
        mode="stage4",
        status="success",
        response_text=str(final_result.get("recommendation_text", "")).strip(),
        artifacts={"recommendation_result_json": str(output_path)},
        diagnostics={
            "parsed_query_record": {
                "host_label_raw": query_record.get("host_label_raw", ""),
                "host_composition_normalized": query_record.get("host_composition_normalized", ""),
                "guest_label_raw": query_record.get("guest_label_raw", ""),
                "guest_name_normalized": query_record.get("guest_name_normalized", ""),
                "guest_formula": query_record.get("guest_formula", ""),
                "guest_smiles": query_record.get("guest_smiles", ""),
                "guest_identifier_provided_by_user": query_record.get("guest_identifier_provided_by_user", False),
                "route_hint": query_record.get("route_label_raw", ""),
                "descriptor_vector_ready": query_record.get("descriptor_vector_ready", False),
            },
            "feasibility_label": final_result.get("feasibility_label", ""),
            "feasibility_score": final_result.get("feasibility_score", 0.0),
            "route_top_choice": final_result.get("route_top_choice", ""),
            "similar_case_count": final_result.get("similar_case_count", 0),
            "recommendation_status": final_result.get("recommendation_status", ""),
            "prediction_mode": "descriptor_based_ml",
            "identifier_notice": identifier_notice,
            "novelty_score_ml": ml_prediction.get("novelty_score_ml", 0.0),
            "out_of_distribution_ml": ml_prediction.get("out_of_distribution_ml", False),
            "neighbor_cases_ml": ml_prediction.get("neighbor_cases_ml", []),
        },
    )


def handle_message(
    project_root: Path,
    message: str,
    mode: str = "auto",
    stage1_model: str = "",
    stage2_model: str = "",
    stage3_model: str = "",
    stage3_embedding_model: str = "",
    stage4_model: str = "",
    per_page_override: int | None = None,
    pdf_dir_name: str = "PDF",
) -> WorkflowResult:
    resolved_mode = infer_mode(message, explicit_mode=mode)
    router_info: Dict[str, Any] = {"mode": resolved_mode, "identifier_policy": "none", "reason": ""}
    if resolved_mode == "chat":
        router_info = route_chat_mode_with_llm(message)
        resolved_mode = router_info.get("mode", "stage3")
        if resolved_mode == "stage4" and should_force_stage3_common_sense(message):
            router_info["reason"] = (
                f"{clean_text(router_info.get('reason', ''))} "
                "Deterministic override: simple solvent/water-style LDH question is handled as chemistry explanation."
            ).strip()
            resolved_mode = "stage3"
    if resolved_mode == "help":
        return WorkflowResult(
            mode="help",
            status="success",
            response_text=build_help_text(),
            artifacts={},
            diagnostics={},
        )
    if resolved_mode == "stage1":
        return run_stage1_workflow(
            project_root=project_root,
            user_request=message,
            model_override=stage1_model,
            per_page_override=per_page_override,
        )
    if resolved_mode == "stage2":
        return run_stage2_workflow(
            project_root=project_root,
            message=message,
            pdf_dir_name=pdf_dir_name,
            stage2_model_override=stage2_model,
        )
    if resolved_mode == "stage4":
        result = run_stage4_workflow(
            project_root=project_root,
            user_query=message,
            recommendation_model_override=stage4_model,
            identifier_policy=str(router_info.get("identifier_policy", "none") or "none"),
        )
        result.diagnostics["router_mode"] = router_info.get("mode", "")
        result.diagnostics["router_reason"] = router_info.get("reason", "")
        result.diagnostics["identifier_policy"] = router_info.get("identifier_policy", "none")
        return result
    result = run_stage3_workflow(
        project_root=project_root,
        user_query=message,
        answer_model_override=stage3_model,
        embedding_model_override=stage3_embedding_model,
    )
    result.diagnostics["router_mode"] = router_info.get("mode", "")
    result.diagnostics["router_reason"] = router_info.get("reason", "")
    result.diagnostics["identifier_policy"] = router_info.get("identifier_policy", "none")
    return result


def workflow_result_to_dict(result: WorkflowResult) -> Dict[str, Any]:
    return {
        "mode": result.mode,
        "status": result.status,
        "response_text": result.response_text,
        "artifacts": result.artifacts,
        "diagnostics": result.diagnostics,
    }
