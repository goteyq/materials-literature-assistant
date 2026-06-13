from __future__ import annotations

import json
from typing import Any, Dict

import requests
try:
    from src.llm_router import get_route
except ModuleNotFoundError:
    from llm_router import get_route


def parse_research_request_with_ollama(
    user_request: str,
    model: str = "",
    base_url: str = "",
    timeout_seconds: int = 0,
) -> Dict[str, Any]:
    if not user_request or not user_request.strip():
        raise ValueError("user_request must not be empty.")

    route = get_route("stage1_request_parsing", model_override=model or None)
    resolved_model = route.model
    resolved_base_url = base_url or route.base_url
    resolved_timeout_seconds = timeout_seconds or route.timeout_seconds

    prompt = build_research_profile_prompt(user_request)
    payload = {
        "model": resolved_model,
        "stream": False,
        "format": "json",
        "prompt": prompt,
        "options": {
            "temperature": 0,
            "num_predict": 512,
        },
    }

    response = requests.post(
        f"{resolved_base_url.rstrip('/')}/api/generate",
        json=payload,
        timeout=(10, resolved_timeout_seconds),
    )
    response.raise_for_status()

    body = response.json()
    if "response" not in body:
        raise ValueError("Ollama response does not contain a 'response' field.")

    return json.loads(body["response"])


def build_research_profile_prompt(user_request: str) -> str:
    return (
        "Convert the user research request into exactly one valid JSON object.\n"
        "No markdown. No explanation. No extra text.\n"
        "Keep terms concise but scientifically meaningful.\n"
        "Use this exact schema:\n"
        "{\n"
        '  "research_goal": "string",\n'
        '  "core_material_terms": ["string"],\n'
        '  "host_system_terms": ["string"],\n'
        '  "guest_terms": ["string"],\n'
        '  "process_terms": ["string"],\n'
        '  "target_result_terms": ["string"],\n'
        '  "application_terms": ["string"],\n'
        '  "must_include_terms": ["string"],\n'
        '  "optional_terms": ["string"],\n'
        '  "exclusion_terms": ["string"],\n'
        '  "preferred_year_start": 2010,\n'
        '  "preferred_year_end": 2026,\n'
        '  "candidate_pool_size": 50,\n'
        '  "selected_archive_size": 10,\n'
        '  "ranking_weights": {\n'
        '    "relevance": 0.50,\n'
        '    "paper_quality": 0.20,\n'
        '    "citation_impact": 0.15,\n'
        '    "freshness": 0.15\n'
        "  }\n"
        "}\n\n"
        "Rules:\n"
        "- Every key must be present.\n"
        "- Arrays must contain short terms or phrases.\n"
        "- ranking_weights must sum to 1.0.\n"
        "- If the user explicitly asks for a number of candidate papers, put that number into candidate_pool_size.\n"
        "- If the user explicitly asks for a number of final selected papers, put that number into selected_archive_size.\n"
        "- If the user does not specify these numbers, use candidate_pool_size = 50 and selected_archive_size = 10.\n"
        "- must_include_terms should be very strict and very short.\n"
        "- Only put terms in must_include_terms when every relevant paper should contain them.\n"
        "- Do not put host variants like ZnAl LDH and MgAl LDH into must_include_terms.\n"
        "- Put host variants into host_system_terms instead.\n"
        "- If the request is about LDH intercalation, must_include_terms should usually contain LDH only.\n"
        "- guest_terms should describe the guest class, not generic phrases like 'thing' or 'system'.\n"
        "- process_terms should contain real process words such as intercalation, ion exchange, coprecipitation, rehydration, synthesis route, preparation route, experimental conditions.\n"
        "- target_result_terms should describe outcomes such as successful intercalation, basal spacing, loading, release, structural evidence, XRD evidence.\n"
        "- Do not make fields overly broad or empty when the request gives enough clues.\n"
        "- Return exactly one JSON object.\n\n"
        "User research request:\n"
        f"{user_request}\n"
    )
