from __future__ import annotations

import json
import logging
import mimetypes
import traceback
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.chat_workflow import handle_message, workflow_result_to_dict
from src.web_support import build_status_payload, postprocess_chat_payload, save_interaction_report


PROJECT_ROOT = Path(__file__).resolve().parent
STATIC_DIR = PROJECT_ROOT / "web"
LOG_PATH = PROJECT_ROOT / "outputs" / "app_log.txt"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=str(LOG_PATH),
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
LOGGER = logging.getLogger("materialrag_webapp")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    mode: str = Field(default="auto")


app = FastAPI(
    title="MaterialRAG Assistant",
    version="1.0.0",
    description="Local web application for Stage1-4 MaterialRAG workflow demo.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _json_error(status_code: int, message: str, details: str = "") -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "ok": False,
            "error": message,
            "details": details,
        },
    )


def _safe_resolve(path_value: str) -> Path:
    if not path_value:
        raise HTTPException(status_code=400, detail="Artifact path is required.")
    candidate = Path(unquote(path_value)).expanduser().resolve()
    root = PROJECT_ROOT.resolve()
    if root not in candidate.parents and candidate != root:
        raise HTTPException(status_code=403, detail="Requested artifact is outside the project workspace.")
    if not candidate.exists() or not candidate.is_file():
        raise HTTPException(status_code=404, detail="Requested artifact does not exist.")
    return candidate


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/status")
def api_status() -> JSONResponse:
    payload = build_status_payload(PROJECT_ROOT)
    return JSONResponse(content={"ok": True, **payload})


@app.post("/api/chat")
def api_chat(request: ChatRequest) -> JSONResponse:
    message = request.message.strip()
    if not message:
        return _json_error(400, "Message cannot be empty.")

    LOGGER.info("chat_request mode=%s message=%s", request.mode, message)
    try:
        result = handle_message(
            project_root=PROJECT_ROOT,
            message=message,
            mode=request.mode or "auto",
        )
        payload = postprocess_chat_payload(workflow_result_to_dict(result))
        report_paths = save_interaction_report(PROJECT_ROOT, message, payload)
        payload["reports"] = report_paths
        LOGGER.info(
            "chat_success mode=%s status=%s artifacts=%s",
            payload.get("mode", ""),
            payload.get("status", ""),
            json.dumps(payload.get("artifacts", {}), ensure_ascii=False),
        )
        return JSONResponse(content={"ok": True, **payload})
    except FileNotFoundError as exc:
        LOGGER.warning("chat_file_not_found %s", str(exc))
        return _json_error(400, str(exc))
    except Exception as exc:
        trace = traceback.format_exc()
        LOGGER.error("chat_failure %s\n%s", str(exc), trace)
        return _json_error(500, "The workflow failed.", str(exc))


@app.get("/api/artifact")
def api_artifact(path: str = Query(...)) -> Any:
    artifact_path = _safe_resolve(path)
    media_type, _ = mimetypes.guess_type(str(artifact_path))
    return FileResponse(
        path=str(artifact_path),
        media_type=media_type or "application/octet-stream",
        filename=artifact_path.name,
    )


@app.get("/api/health")
def api_health() -> JSONResponse:
    return JSONResponse(content={"ok": True, "service": "materialrag-webapp"})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("webapp:app", host="127.0.0.1", port=8501, reload=False)
