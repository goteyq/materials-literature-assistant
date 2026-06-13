from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.chat_workflow import (
    handle_message,
    run_stage1_workflow,
    workflow_result_to_dict,
)


def print_payload(payload: dict, output_format: str) -> None:
    if output_format == "json":
        text = json.dumps(payload, ensure_ascii=False, indent=2)
    else:
        text = str(payload.get("response_text", "")).strip()

    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        print(text)
    except UnicodeEncodeError:
        sys.stdout.buffer.write(text.encode("utf-8"))
        sys.stdout.buffer.write(b"\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Unified natural-language workflow entry for the LDH literature, extraction, QA, and precedent demo."
    )
    parser.add_argument(
        "--message",
        default="",
        help="Natural-language message for the unified workflow. This is the recommended final demo entry.",
    )
    parser.add_argument(
        "--request",
        default="",
        help="Legacy Stage 1 request entry kept for backward compatibility.",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "help", "stage1", "stage2", "stage3", "stage4"],
        default="auto",
        help="Optional explicit workflow mode. Default is automatic routing from the message.",
    )
    parser.add_argument(
        "--format",
        choices=["answer", "json"],
        default="answer",
        help="Console output format.",
    )
    parser.add_argument(
        "--per-page",
        type=int,
        default=None,
        help="Optional Stage 1 raw fetch override.",
    )
    parser.add_argument(
        "--pdf-dir",
        default="PDF",
        help="PDF directory used by Stage 2 processing.",
    )
    parser.add_argument(
        "--stage1-model",
        default="",
        help="Optional Stage 1 parsing model override.",
    )
    parser.add_argument(
        "--stage2-model",
        default="",
        help="Optional Stage 2 structured extraction model override.",
    )
    parser.add_argument(
        "--stage3-model",
        default="",
        help="Optional Stage 3 answer-generation model override.",
    )
    parser.add_argument(
        "--stage3-embedding-model",
        default="",
        help="Optional Stage 3 embedding model override.",
    )
    parser.add_argument(
        "--stage4-model",
        default="",
        help="Optional Stage 4 recommendation-generation model override.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent

    if args.request:
        result = run_stage1_workflow(
            project_root=project_root,
            user_request=args.request,
            model_override=args.stage1_model,
            per_page_override=args.per_page,
        )
    else:
        message = args.message.strip()
        if not message:
            raise ValueError("Provide either --message for the unified workflow or --request for legacy Stage 1.")
        result = handle_message(
            project_root=project_root,
            message=message,
            mode=args.mode,
            stage1_model=args.stage1_model,
            stage2_model=args.stage2_model,
            stage3_model=args.stage3_model,
            stage3_embedding_model=args.stage3_embedding_model,
            stage4_model=args.stage4_model,
            per_page_override=args.per_page,
            pdf_dir_name=args.pdf_dir,
        )

    print_payload(workflow_result_to_dict(result), args.format)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
