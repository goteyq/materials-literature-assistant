# Stage 2 Handoff

This document freezes the current Stage 2 boundary so later stages can consume it as a stable input layer.

## Goal

Stage 2 takes the Stage 1 selected archive plus local PDFs and produces a structured evidence layer for downstream retrieval and question answering.

Current status:

- PDF matching: working
- PDF parsing: working
- Section preservation and chunking: working
- Structured extraction: working
- Batch verification on current 20-paper set: passed

## Official Stage 2 Inputs

Required upstream file:

- `outputs/stage_1/stage_1_selected_archive.json`

Required PDF directory:

- `PDF/`

Official PDF naming convention for the stable path:

- `PAPER_XXXX.pdf`

Important contract:

- Once PDFs are renamed to `PAPER_XXXX.pdf`, Stage 2 treats that name as the canonical paper-to-file binding.
- The matcher now supports direct `paper_id` filename matching and should report `filename_paper_id` for standardized files.

## Official Run Order

Run Stage 2 from the project root:

```powershell
python .\src\stage_2_pdf_matcher.py
python .\src\stage_2_pdf_parser.py
python .\src\stage_2_chunker.py
python .\src\stage_2_structured_extractor.py --model "gemma4:31b-cloud"
```

This is the frozen execution order for the current demo build.

## Script Responsibilities

### 1. `src/stage_2_pdf_matcher.py`

Purpose:

- Verifies that local PDFs can be aligned with Stage 1 archive records
- Produces a matching audit report

Outputs:

- `outputs/stage_2/pdf_match_report.csv`
- `outputs/stage_2/pdf_match_report.json`

Acceptance target:

- All standardized `PAPER_XXXX.pdf` files should match successfully

### 2. `src/stage_2_pdf_parser.py`

Purpose:

- Parses PDF body text
- Trims obvious tail sections such as references and acknowledgements
- Preserves sectioned full text plus figure/table captions

Outputs:

- `outputs/stage_2/parsed_papers_md/PAPER_XXXX.md`
- `outputs/stage_2/parsed_papers_json/PAPER_XXXX.json`
- `outputs/stage_2/parse_report.csv`

Acceptance target:

- `parse_status=success` for all target papers

### 3. `src/stage_2_chunker.py`

Purpose:

- Converts parsed paper sections into preserved section records
- Splits text into chunk-level evidence units
- Tags chunks with coarse evidence roles

Outputs:

- `outputs/stage_2/extracted/paper_fulltext_sections.jsonl`
- `outputs/stage_2/extracted/evidence_chunks.jsonl`

Acceptance target:

- Non-empty section file
- Non-empty chunk file

### 4. `src/stage_2_structured_extractor.py`

Purpose:

- Calls the LLM once per paper
- Builds one paper-level structured record
- Uses local JSON cleanup and a retry prompt to reduce formatting failures
- Falls back to a partial rescue record if parsing truly fails

Outputs:

- `outputs/stage_2/extracted/structured_experiments.jsonl`
- `outputs/stage_2/extracted/materials_extracted_table.csv`
- `outputs/stage_2/extracted/extraction_report.csv`

Acceptance target:

- One output record per paper
- `success` preferred
- `partial` allowed only as a controlled fallback, not silent failure

## Official Downstream Files

These are the files later stages should consume.

### Primary downstream structured table

- `outputs/stage_2/extracted/structured_experiments.jsonl`

Use this when:

- You need one normalized record per paper
- You want a fast paper-level retrieval layer

### Primary downstream evidence store

- `outputs/stage_2/extracted/evidence_chunks.jsonl`

Use this when:

- You need citation-grounded retrieval
- You want chunk-level evidence for Stage 3 answering

### Support file for section-preserved reading

- `outputs/stage_2/extracted/paper_fulltext_sections.jsonl`

Use this when:

- You need broader context than a single chunk
- You want section-level reconstruction or re-ranking

## Current Verified Output Snapshot

Verified on the current local demo dataset:

- PDF match report: 20 matched, 0 unmatched
- Parse report: 20 success
- Preserved section count: 68
- Evidence chunk count: 747
- Structured output record count: 20
- Structured extraction report: 20 success

## Accepted Boundaries

These are known boundaries that are accepted for the current demo and should not be mistaken for unresolved bugs.

### 1. Stage 2 is not the final QA layer

Stage 2 aims to produce usable structured evidence, not to guarantee perfect scientific normalization for every field.

### 2. Some papers may still be simulation-heavy

If Stage 1 selects a simulation or hybrid paper, Stage 2 will still parse and structure it. That is an upstream selection issue, not a Stage 2 pipeline failure.

### 3. Terminal display encoding may look messy on Windows

Some symbols may display poorly in PowerShell output. The saved UTF-8 files remain the source of truth.

### 4. Stage 2 is still script-driven

It is stable enough to hand off into Stage 3, but it is not yet wrapped behind a single unified `app.py` stage runner.

## What Is Considered Done

For the current demo, Stage 2 is considered complete enough to freeze when all of the following are true:

- Standardized PDFs exist in `PDF/`
- `stage_2_pdf_matcher.py` reports all files matched
- `stage_2_pdf_parser.py` reports all target papers parsed successfully
- `stage_2_chunker.py` produces non-empty section and chunk files
- `stage_2_structured_extractor.py` produces one record per paper
- The resulting structured and chunk files are ready for Stage 3 consumption

## What We Are Not Doing Before Stage 3

- No further prompt polishing just for prettier field wording
- No extra UI-layer status model yet
- No integration into `app.py` yet
- No aggressive schema expansion unless Stage 3 truly requires it

This freeze is intentional. Stage 3 should now treat Stage 2 as a stable data source rather than a moving target.
