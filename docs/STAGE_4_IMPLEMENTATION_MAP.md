# Stage 4 Implementation Map

This document translates the Stage 4 design documents into an implementation-oriented module map.

It does not define final code yet.

Its purpose is to decide:

- which Stage 4 scripts or modules should exist
- what each module reads
- what each module writes
- which modules are batch-only
- which modules should later support interactive web queries

## Goal

Build Stage 4 as a descriptor-based recommendation layer on top of the existing Stage 1-3 outputs without mixing together:

- offline corpus curation
- descriptor computation
- precedent retrieval
- predictive scoring
- future web-facing query handling

## Core Implementation Principle

Stage 4 should be split into reusable modules rather than one large script.

This is important for two reasons:

1. the literature-derived database must be built offline in batch mode
2. the later local web app must answer new molecule queries without rerunning the whole pipeline

So Stage 4 should have two execution lanes:

- **offline build lane**
- **online query lane**

## Official Stage 4 Module Groups

Stage 4 should be implemented as six module groups.

1. record construction
2. identity normalization
3. descriptor computation
4. dataset assembly
5. prediction and retrieval
6. explanation and export

## Group 1. Record Construction

These modules convert Stage 2 outputs into Stage 4 candidate records.

### Proposed module: `src/stage_4_record_builder.py`

Purpose:

- read Stage 2 structured extraction output
- split paper-level summaries into host-guest candidate rows
- attach supporting chunk provenance

Primary inputs:

- `outputs/stage_2/extracted/structured_experiments.jsonl`
- `outputs/stage_2/extracted/evidence_chunks.jsonl`

Primary outputs:

- `outputs/stage_4/stage_4_candidate_records.jsonl`

Suggested responsibilities:

- create `record_id`
- preserve `paper_id`
- preserve raw host and guest labels
- attach `supporting_chunk_ids`
- attach initial evidence summary

Execution mode:

- offline batch only

Why it should exist:

This is the bridge from Stage 2 extraction to Stage 4 experiment-level rows.

## Group 2. Identity Normalization

These modules standardize host and guest identity.

### Proposed module: `src/stage_4_host_normalizer.py`

Purpose:

- normalize LDH host naming and composition

Input:

- `stage_4_candidate_records.jsonl`

Output:

- `stage_4_host_normalized_records.jsonl`

Responsibilities:

- normalize host composition
- infer metal identities
- infer host ratio fields where possible
- normalize initial interlayer anion where possible

Execution mode:

- offline batch

### Proposed module: `src/stage_4_guest_resolver.py`

Purpose:

- resolve guest identity into a canonical molecular representation

Input:

- `stage_4_host_normalized_records.jsonl`

Output:

- `stage_4_guest_resolved_records.jsonl`
- `stage_4_guest_resolution_review_queue.jsonl`

Responsibilities:

- normalize guest names
- expand abbreviations when possible
- distinguish acid, anion, and salt forms
- assign SMILES or other structure representation when possible
- assign confidence and resolution status

Execution mode:

- offline batch
- later reusable for single-molecule online query support

Why this split matters:

Host normalization is comparatively stable and rule-based.

Guest resolution is chemically trickier and should stay isolated.

## Group 3. Descriptor Computation

These modules compute host and guest descriptors.

### Proposed module: `src/stage_4_host_featurizer.py`

Purpose:

- transform normalized host fields into machine-usable host descriptor vectors

Input:

- `stage_4_guest_resolved_records.jsonl`

Output:

- host descriptor fields added into the same record stream

Responsibilities:

- encode host composition
- encode metal identity
- encode interlayer anion state
- encode ratio and spacing fields when available

Execution mode:

- offline batch
- lightweight enough to reuse online if needed

### Proposed module: `src/stage_4_guest_featurizer.py`

Purpose:

- compute default guest descriptors from resolved structures

Input:

- `stage_4_guest_resolved_records.jsonl`

Output:

- `stage_4_descriptor_ready_records.jsonl`
- `stage_4_guest_descriptor_failures.jsonl`

Responsibilities:

- compute default descriptor set
- compute functional-group counts
- set descriptor tier
- set descriptor quality flags

Execution mode:

- offline batch
- later reusable online for new user molecules

### Proposed module: `src/stage_4_guest_quantum_featurizer.py`

Purpose:

- optionally compute advanced geometry or electronic descriptors

Input:

- selected rows from descriptor-ready records
- or a new user-supplied molecule

Output:

- enriched descriptor block

Responsibilities:

- compute optional quantum-enhanced descriptors
- never block the default pipeline if it fails

Execution mode:

- optional offline batch for curated benchmark sets
- optional on-demand online path for deeper analysis

Why it should be separate:

This will be slower, less stable, and more environment-sensitive than the main descriptor path.

## Group 4. Dataset Assembly

These modules finalize the Stage 4 precedent library and modeling tables.

### Proposed module: `src/stage_4_labeler.py`

Purpose:

- assign outcome labels and evidence strength

Input:

- `stage_4_descriptor_ready_records.jsonl`

Output:

- `stage_4_labeled_records.jsonl`

Responsibilities:

- assign intercalation outcome labels
- assign evidence modality booleans
- assign evidence strength
- set manual review flags

Execution mode:

- offline batch

### Proposed module: `src/stage_4_dataset_exporter.py`

Purpose:

- export different Stage 4 tables for different downstream uses

Input:

- `stage_4_labeled_records.jsonl`

Outputs:

- `outputs/stage_4/stage_4_curated_records.jsonl`
- `outputs/stage_4/stage_4_descriptor_table.csv`
- `outputs/stage_4/stage_4_review_queue.jsonl`

Responsibilities:

- flatten nested structures
- preserve provenance links
- split modeling-ready vs review-needed rows

Execution mode:

- offline batch

## Group 5. Prediction and Retrieval

These modules support actual Stage 4 recommendation behavior.

### Proposed module: `src/stage_4_precedent_index.py`

Purpose:

- build the similarity index over curated Stage 4 records

Input:

- `stage_4_curated_records.jsonl`

Outputs:

- precedent lookup artifacts
- optional vector or distance index files

Responsibilities:

- define similarity-ready feature space
- build retrieval index for known records

Execution mode:

- offline batch build

### Proposed module: `src/stage_4_precedent_retriever.py`

Purpose:

- retrieve the most similar precedent cases for a host-guest query

Inputs:

- query host and guest descriptor package
- Stage 4 precedent index

Output:

- top similar Stage 4 records with similarity scores

Execution mode:

- online query path
- reusable in offline evaluation

### Proposed module: `src/stage_4_feasibility_model.py`

Purpose:

- produce a feasibility score and label

Inputs:

- query descriptor package
- similar precedent records
- optional fitted lightweight model artifacts

Output:

- feasibility score
- feasibility label
- confidence indicators

Execution mode:

- online query path
- reusable in offline evaluation

### Proposed module: `src/stage_4_route_ranker.py`

Purpose:

- rank plausible synthesis routes

Inputs:

- query descriptor package
- precedent retrieval result
- optional route priors from curated data

Output:

- ranked routes with support notes

Execution mode:

- online query path

## Group 6. Explanation and Export

These modules turn Stage 4 predictions into user-facing outputs.

### Proposed module: `src/stage_4_explainer.py`

Purpose:

- generate a concise explanation block for the recommendation

Inputs:

- feasibility result
- route ranking result
- similar precedent cases

Output:

- structured explanation payload

Responsibilities:

- summarize the main positive factors
- summarize the main risk factors
- cite precedent cases
- describe uncertainty honestly

Execution mode:

- online query path
- reusable in offline evaluation reports

### Proposed module: `src/stage_4_predictor.py`

Purpose:

- act as the main Stage 4 query orchestrator

Inputs:

- host query
- guest query
- optional user hints

Output:

- one complete Stage 4 recommendation result

Responsibilities:

- call guest resolver or load guest descriptors
- call precedent retriever
- call feasibility scorer
- call route ranker
- call explainer
- return one unified payload

Execution mode:

- online query path
- also useful for local CLI testing

## Recommended Offline Build Sequence

The first Stage 4 offline build should run in this order:

1. `stage_4_record_builder.py`
2. `stage_4_host_normalizer.py`
3. `stage_4_guest_resolver.py`
4. `stage_4_host_featurizer.py`
5. `stage_4_guest_featurizer.py`
6. optional `stage_4_guest_quantum_featurizer.py`
7. `stage_4_labeler.py`
8. `stage_4_dataset_exporter.py`
9. `stage_4_precedent_index.py`

This sequence should produce the precedent library and all core Stage 4 data artifacts.

## Recommended Online Query Sequence

The later web-facing path should run in this order:

1. accept host and guest query
2. resolve guest identity or load supplied structure
3. compute default descriptors
4. optionally compute deeper descriptors only when requested
5. retrieve similar precedent cases
6. compute feasibility score
7. rank plausible routes
8. generate explanation
9. return a compact prediction payload

This path should never rerun the whole Stage 4 offline build.

## Suggested Output Directory

All Stage 4 artifacts should live under:

- `outputs/stage_4/`

Suggested subgroups:

- raw candidate records
- normalized records
- descriptor-ready records
- curated records
- review queue
- index artifacts
- evaluation outputs

This keeps Stage 4 visually separate from Stage 1-3 outputs.

## Module Boundary Rules

Stage 4 implementation should follow several boundary rules.

### Rule 1. Keep raw extraction separate from standardized data

Do not overwrite Stage 2 outputs.

Stage 4 should derive from them, not mutate them.

### Rule 2. Keep guest resolution separate from descriptor computation

Structure resolution failures should be visible.

They should not disappear inside the descriptor step.

### Rule 3. Keep heavy chemistry enhancement optional

Quantum-enhanced descriptors should never be required for the baseline workflow.

### Rule 4. Keep prediction separate from explanation

The recommendation should first be computed, then described.

This avoids mixing logic with presentation.

### Rule 5. Design for later web reuse

Any module that processes a single query molecule should be reusable without batch-only assumptions.

## Minimum Viable Implementation Cut

The first implementation does not need every proposed module immediately.

The minimum viable cut should be:

1. `stage_4_record_builder.py`
2. `stage_4_host_normalizer.py`
3. `stage_4_guest_resolver.py`
4. `stage_4_guest_featurizer.py`
5. `stage_4_labeler.py`
6. `stage_4_dataset_exporter.py`
7. `stage_4_precedent_retriever.py`
8. `stage_4_predictor.py`

This is enough to demonstrate:

- record construction
- identity normalization
- descriptor generation
- precedent retrieval
- first-pass recommendation

The following can come in a second pass:

- `stage_4_host_featurizer.py`
- `stage_4_guest_quantum_featurizer.py`
- `stage_4_feasibility_model.py`
- `stage_4_route_ranker.py`
- `stage_4_explainer.py`
- `stage_4_precedent_index.py`

Some of these may initially live as helper functions inside the earlier scripts before being split out.

## Recommended Next Step

After this implementation map, the next practical document should define the first actual Stage 4 build target:

- which module to implement first
- what exact input and output schema it uses
- how to test it locally

That first code target should be `stage_4_record_builder.py` because it creates the Stage 4 row backbone that every later module depends on.
