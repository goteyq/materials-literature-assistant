# Stage 1 Handoff

This document freezes the current Stage 1 boundary for the literature discovery and screening layer.

## Goal

Stage 1 converts a natural-language research request into:

- a structured research profile
- a small set of search queries
- a screened candidate pool
- a ranked selected archive for downstream PDF collection

## Official Entry Point

- `app.py`

Run from the project root:

```powershell
python .\app.py --request "Please retrieve 100 candidate papers on organic guest intercalation in LDH systems, with emphasis on ZnAl LDH and MgAl LDH, and keep the 20 most relevant papers for the final archive." --model "qwen2.5:14b-instruct"
```

## Current Pipeline

### 1. Request parsing

File:

- `src/stage_1_literature_discovery/ollama_client.py`

Purpose:

- Converts the user request into a validated research profile
- Uses the centralized route `stage1_request_parsing`

### 2. Query planning

File:

- `src/stage_1_literature_discovery/query_planner.py`

Purpose:

- Validates the research profile schema
- Generates a concise set of search queries
- Writes the Stage 1 query plan artifact

### 3. Scholarly source retrieval

File:

- `src/stage_1_literature_discovery/scholarly_api_clients.py`

Current sources:

- OpenAlex
- Crossref

Purpose:

- Pulls raw candidate records from two public scholarly metadata sources
- Applies lightweight upstream filtering for obviously unwanted OpenAlex types

### 4. Metadata normalization and deduplication

Files:

- `src/stage_1_literature_discovery/metadata_normalizer.py`
- `src/stage_1_literature_discovery/deduplication.py`

Purpose:

- Normalizes raw records into a shared internal schema
- Normalizes DOI strings
- Deduplicates records primarily by normalized DOI

### 5. Screening and ranking

Files:

- `src/stage_1_literature_discovery/selection.py`
- `src/stage_1_literature_discovery/scoring.py`
- `src/stage_1_literature_discovery/selection_archive.py`

Purpose:

- Removes excluded publication types
- Enforces material, process, and guest-signal screening
- Preserves a high-impact exception path for incomplete metadata
- Ranks kept records by:
  - relevance
  - paper quality
  - citation impact
  - freshness
- Selects the final archive

## Official Stage 1 Outputs

All outputs live in:

- `outputs/stage_1/`

Primary files:

- `stage_1_query_plan.json`
- `stage_1_filtered_records.json`
- `stage_1_filtered_records.csv`
- `stage_1_rejected_records.json`
- `stage_1_selected_archive.json`
- `stage_1_selected_archive.csv`

## Downstream Contract

The official downstream handoff file for Stage 2 is:

- `outputs/stage_1/stage_1_selected_archive.json`

Stage 2 expects:

- stable `paper_id`
- title
- DOI / normalized DOI
- source metadata

## Current Notable Design Choices

### 1. Excluded types are filtered twice

- OpenAlex excludes obvious non-target types at retrieval time
- Stage 1 screening excludes them again at selection time

This is intentional for defense in depth.

### 2. DOI normalization is part of the formal schema

`doi_normalized` is no longer a placeholder-only field. It is part of the usable metadata contract.

### 3. Freshness is a real ranking component

The research profile contains a `freshness` weight, and the scoring implementation now actually uses it.

## Accepted Boundaries

These are accepted for the current demo and should not be mistaken for unresolved blockers.

### 1. Stage 1 is metadata-first, not fulltext-first

It discovers candidate papers; it does not validate full experimental usefulness from PDFs.

### 2. Impact factor is schema-supported but source-limited

The internal schema contains `impact_factor`, but the current public source flow does not reliably populate it.

### 3. Screening is signal-based

The Stage 1 filter is designed to be practical and explainable, not perfect.

## What Is Considered Done

Stage 1 is considered complete enough for the current demo when:

- the request is parsed into a valid research profile
- query planning succeeds
- records are retrieved from OpenAlex and Crossref
- records are normalized and deduplicated
- filtered candidate outputs are written
- the selected archive is produced for Stage 2
