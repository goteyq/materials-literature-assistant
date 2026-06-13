# Stage 3 Handoff

This document freezes the current Stage 3 boundary for the evidence retrieval and question-answering layer.

## Goal

Stage 3 turns the Stage 2 evidence base into a usable question-answering workflow:

- parse the user question
- retrieve the most relevant paper-level and chunk-level evidence
- generate an evidence-grounded answer

## Official Inputs

Primary Stage 2 inputs:

- `outputs/stage_2/extracted/structured_experiments.jsonl`
- `outputs/stage_2/extracted/evidence_chunks.jsonl`

Optional query input modes:

- `--query "..."` for direct command-line input
- `--query-file <utf8.txt>` for stable file-based input

## Current Stage 3 Files

### 1. `src/stage_3_query_parser.py`

Purpose:

- Converts a natural-language question into a structured retrieval request
- Detects:
  - intent
  - target host systems
  - target fields
  - keyword terms
  - evidence priorities

### 2. `src/stage_3_retriever.py`

Purpose:

- Scores Stage 2 structured records against the parsed question
- Retrieves the most relevant papers
- Retrieves the most relevant supporting chunks from those papers
- Supports three retrieval modes:
  - `lexical`
  - `semantic`
  - `hybrid`

Current retrieval shape:

- paper-first filtering
- chunk-level evidence ranking

### 2a. `src/stage_3_embedding_index.py`

Purpose:

- Builds a FAISS vector index over Stage 2 evidence chunks
- Uses the centralized route `stage3_embedding_retrieval`
- Stores:
  - `outputs/stage_3/embedding_index.faiss`
  - `outputs/stage_3/embedding_metadata.json`

### 3. `src/stage_3_answer_generator.py`

Purpose:

- Uses the centralized route `stage3_answer_generation`
- Builds an answer prompt from retrieved papers and chunks
- Produces an English answer by default for the current demo
- Enforces a canonical `Sources:` line based on retrieved chunk IDs

## Official Run Commands

### Retrieval only

```powershell
python .\src\stage_3_embedding_index.py --batch-size 64

python .\src\stage_3_retriever.py --query "What characterization methods are commonly used to confirm successful intercalation in ZnAl LDH, and what evidence is reported for basal spacing changes?" --top-k-papers 3 --top-k-chunks 5 --retrieval-mode hybrid
```

### Full answer generation

```powershell
python .\src\stage_3_answer_generator.py --query "What characterization methods are commonly used to confirm successful intercalation in ZnAl LDH, and what evidence is reported for basal spacing changes?" --top-k-papers 3 --top-k-chunks 5 --retrieval-mode hybrid
```

### Full answer generation with debug JSON

```powershell
python .\src\stage_3_answer_generator.py --query "..." --top-k-papers 3 --top-k-chunks 5 --format json
```

## Output Modes

### Default mode

- `--format answer`

Purpose:

- prints only the final answer text
- appropriate for normal demo use

### Debug mode

- `--format json`

Purpose:

- prints query parsing details
- prints retrieved papers
- prints retrieved chunks
- prints model route metadata

## Current Design Choices

### 1. English-only answer mode

For the current demo, Stage 3 is intentionally standardized to English output to reduce language-branch complexity and Windows shell encoding risk.

### 2. Canonical source line

The model may draft its own source line, but the final output enforces a canonical `paper_id/chunk_id` source list based on retrieved evidence.

### 3. Retrieval is now dual-track

- The lexical branch remains transparent and explainable
- The embedding branch adds semantic recall for natural phrasing and paraphrased questions
- `hybrid` mode combines both

## Accepted Boundaries

These are known and accepted for the current demo.

### 1. Embedding quality depends on the embedding model

The current semantic branch uses `nomic-embed-text` through Ollama. Better embeddings can improve retrieval quality without changing the Stage 3 architecture.

### 2. Answer quality depends on Stage 2 evidence quality

If a relevant fact is missing from Stage 2 outputs, Stage 3 cannot recover it.

### 3. Some retrieved snippets may still contain minor PDF residue

The current text cleaning layer removes most common noise, but occasional residual extraction artifacts may remain in chunk snippets.

## What Is Considered Done

Stage 3 is considered complete enough for the current demo when:

- a question can be parsed into a retrieval request
- relevant papers can be ranked from Stage 2 structured outputs
- relevant evidence chunks can be ranked from Stage 2 chunk outputs
- an answer can be generated from retrieved evidence
- the answer ends with a usable source line
