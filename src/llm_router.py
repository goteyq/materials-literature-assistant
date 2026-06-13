from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class LLMRoute:
    task_name: str
    model: str
    base_url: str
    timeout_seconds: int
    temperature: float
    num_predict: int
    expects_json: bool
    notes: str = ""


DEFAULT_LLM_ROUTES: Dict[str, LLMRoute] = {
    "stage1_request_parsing": LLMRoute(
        task_name="stage1_request_parsing",
        model="qwen2.5:14b-instruct",
        base_url="http://localhost:11434",
        timeout_seconds=180,
        temperature=0.0,
        num_predict=512,
        expects_json=True,
        notes="Local Ollama model for Stage 1 request-to-profile parsing.",
    ),
    "stage2_structured_extraction": LLMRoute(
        task_name="stage2_structured_extraction",
        model="gemma4:31b-cloud",
        base_url="http://localhost:11434",
        timeout_seconds=120,
        temperature=0.0,
        num_predict=700,
        expects_json=True,
        notes="Validated default for Stage 2 structured extraction on the current demo dataset.",
    ),
    "stage3_query_parsing": LLMRoute(
        task_name="stage3_query_parsing",
        model="qwen2.5:14b-instruct",
        base_url="http://localhost:11434",
        timeout_seconds=90,
        temperature=0.0,
        num_predict=384,
        expects_json=True,
        notes="Reserved default if Stage 3 later upgrades from rule-based parsing to LLM-assisted parsing.",
    ),
    "chat_mode_routing": LLMRoute(
        task_name="chat_mode_routing",
        model="qwen2.5:14b-instruct",
        base_url="http://localhost:11434",
        timeout_seconds=60,
        temperature=0.0,
        num_predict=256,
        expects_json=True,
        notes="Lightweight LLM router for deciding whether a chat query should use Stage 3 general/RAG answering or Stage 4 guest-host prediction.",
    ),
    "stage3_answer_generation": LLMRoute(
        task_name="stage3_answer_generation",
        model="gemma4:31b-cloud",
        base_url="http://localhost:11434",
        timeout_seconds=120,
        temperature=0.0,
        num_predict=900,
        expects_json=False,
        notes="Default answer-generation route for evidence-grounded Stage 3 responses.",
    ),
    "stage3_embedding_retrieval": LLMRoute(
        task_name="stage3_embedding_retrieval",
        model="nomic-embed-text",
        base_url="http://localhost:11434",
        timeout_seconds=60,
        temperature=0.0,
        num_predict=0,
        expects_json=False,
        notes="Embedding route for semantic chunk retrieval in Stage 3.",
    ),
    "stage4_recommendation_generation": LLMRoute(
        task_name="stage4_recommendation_generation",
        model="gemma4:31b-cloud",
        base_url="http://localhost:11434",
        timeout_seconds=120,
        temperature=0.0,
        num_predict=900,
        expects_json=False,
        notes="Default answer-generation route for Stage 4 recommendation summaries and explanation text.",
    ),
}


def get_route(task_name: str, model_override: Optional[str] = None) -> LLMRoute:
    if task_name not in DEFAULT_LLM_ROUTES:
        supported = ", ".join(sorted(DEFAULT_LLM_ROUTES))
        raise KeyError(f"Unknown LLM task '{task_name}'. Supported tasks: {supported}")

    route = DEFAULT_LLM_ROUTES[task_name]
    if not model_override:
        return route

    return LLMRoute(
        task_name=route.task_name,
        model=model_override,
        base_url=route.base_url,
        timeout_seconds=route.timeout_seconds,
        temperature=route.temperature,
        num_predict=route.num_predict,
        expects_json=route.expects_json,
        notes=f"{route.notes} Model overridden at runtime.",
    )


def list_routes() -> Dict[str, Dict[str, object]]:
    return {task_name: asdict(route) for task_name, route in DEFAULT_LLM_ROUTES.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect the project's centralized LLM route defaults.")
    parser.add_argument("--task", default="", help="Optional task name to inspect.")
    parser.add_argument("--model-override", default="", help="Optional runtime model override for the selected task.")
    args = parser.parse_args()

    if args.task:
        route = get_route(args.task, model_override=args.model_override or None)
        print(json.dumps(asdict(route), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(list_routes(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
