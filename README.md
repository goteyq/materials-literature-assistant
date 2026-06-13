# Materials Literature Assistant

Local-first demo project for materials R&D workflows around LDH literature screening, PDF evidence extraction, retrieval-augmented question answering, and chemistry-aware intercalation recommendation.

This repository is organized as a compact end-to-end demo rather than a notebook-style research dump. The user-facing surface is a single chat-style web app built with FastAPI, while the backend pipeline is modularized into four internal workflow layers.

## What This Demo Covers

- Literature discovery and screening from scholarly APIs
- Local PDF-to-structured-evidence processing
- RAG-based and chemistry-aware question answering
- Descriptor-based LDH guest feasibility and route recommendation

## Repository Layout

```text
materialrag_assistant/
|- app.py
|- webapp.py
|- requirements.txt
|- config/
|- docs/
|- src/
|  |- stage_1_literature_discovery/
|  |- stage_2_*.py
|  |- stage_3_*.py
|  |- stage_4_*.py
|  |- chat_workflow.py
|  `- web_support.py
|- web/
|- PDF/
`- outputs/
```

## Main Entry Points

### Web App

From the project root:

```powershell
python webapp.py
```

Then open:

```text
http://127.0.0.1:8501
```

### CLI

```powershell
python .\app.py --message "What characterization methods are commonly used to confirm successful intercalation in ZnAl-LDH systems?"
```

Legacy Stage 1 request mode is still available:

```powershell
python .\app.py --request "Search 100 papers on LDH intercalation with organic guests, focus on ZnAl-LDH and MgAl-LDH, and archive the most relevant 20 papers."
```

## Example User Tasks

- Search 100 papers on LDH intercalation with organic guests, focus on ZnAl-LDH and MgAl-LDH, and archive the most relevant 20 papers.
- What characterization methods are commonly used to confirm successful intercalation in ZnAl-LDH systems?
- Can terephthalate likely be intercalated into CaAl-LDH, and which route should I try first?

## Dependencies

Core dependencies are listed in [requirements.txt](requirements.txt).

Main runtime pieces:

- `FastAPI` + `uvicorn` for the local web app
- `requests` for scholarly API and LLM calls
- `PyMuPDF` for PDF parsing
- `rapidfuzz` for PDF-to-paper matching
- `faiss-cpu` + `numpy` for embedding retrieval
- `scikit-learn` for the Stage 4 descriptor-based predictor
- `RDKit` as an optional but recommended chemistry dependency

## Local Model Setup

The project assumes an Ollama-compatible local endpoint. The default runtime target in code is:

```text
http://localhost:11434
```

Tested local or cloud-routed models in this project include:

- `qwen2.5:14b-instruct`
- `gemma4:31b-cloud`
- `nomic-embed-text`

Model routing is centralized in [src/llm_router.py](src/llm_router.py).

## Data And Artifact Policy

This repository keeps source code and design notes in Git, while local PDFs, cached outputs, and generated indices stay local.

By default, these directories should be treated as local working data:

- `PDF/`
- `outputs/`
- `.venv_rdkit/`

That split keeps the repository cleaner, avoids shipping bulky generated files, and reduces copyright and licensing risk around bundled papers and extracted full text.

## Internal Pipeline Summary

The app exposes one user-facing chat interface, but internally routes requests across four workflow layers:

1. Literature search, scoring, filtering, and archive selection
2. PDF matching, parsing, chunking, and structured extraction
3. Retrieval-augmented answering with evidence and embeddings
4. Descriptor-based precedent retrieval and intercalation recommendation

Supporting notes are organized under [docs/](docs/).

## Reviewer Notes

- The frontend is intentionally minimal: one chat surface plus persistent quick actions.
- The backend is modularized by workflow layer so each step can be inspected independently.
- The project is optimized as a demonstrable local R&D assistant rather than a cloud deployment sample.
- A non-technical reviewer summary is available in [docs/HR_DEMO_ONE_PAGER.html](docs/HR_DEMO_ONE_PAGER.html).
