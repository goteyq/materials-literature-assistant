# Stage 4 Transformation Pipeline

This document defines how Stage 2 outputs should be transformed into Stage 4 modeling-ready records.

It is a process document rather than a code document.

Its purpose is to define:

- the order of operations
- the responsibility of each transformation step
- which steps are automated
- which steps may require manual review

## Pipeline Goal

Convert Stage 2 extracted literature evidence into Stage 4 host-guest intercalation records that are ready for:

- precedent retrieval
- descriptor comparison
- feasibility scoring
- route recommendation

## Upstream Inputs

Primary Stage 2 inputs:

- `outputs/stage_2/extracted/structured_experiments.jsonl`
- `outputs/stage_2/extracted/evidence_chunks.jsonl`

Optional supporting inputs:

- `outputs/stage_1/stage_1_filtered_records.json`
- `outputs/stage_2/extracted/materials_extracted_table.csv`
- parsed paper markdown or JSON exports when evidence resolution is ambiguous

## Pipeline Output Targets

The Stage 4 pipeline should eventually produce at least four artifacts.

1. `stage_4_candidate_records.jsonl`
   - raw converted host-guest candidate rows before descriptor completion

2. `stage_4_curated_records.jsonl`
   - curated rows after normalization and review

3. `stage_4_descriptor_table.csv`
   - flattened modeling-oriented table

4. `stage_4_review_queue.jsonl`
   - rows that need manual inspection or identity repair

These names are the target architecture and do not require implementation in this document.

## Official Step Order

The transformation pipeline should proceed in nine steps.

## Step 1. Load and Align Stage 2 Sources

Purpose:

- load structured experiment summaries
- load evidence chunks
- create a paper-level lookup for chunk support

Expected actions:

- read `structured_experiments.jsonl`
- read `evidence_chunks.jsonl`
- group chunks by `paper_id`
- retain chunk metadata such as `chunk_id`, `section_type`, `chunk_role`, and `page range`

Why this step exists:

Stage 2 currently stores paper summaries and evidence chunks separately.

Stage 4 records must carry both summary-level information and chunk provenance.

## Step 2. Split Paper-Level Summaries into Candidate Host-Guest Cases

Purpose:

- transform one Stage 2 paper summary into one or more Stage 4 candidate rows

Expected actions:

- inspect the paper-level fields
- identify whether the paper contains:
  - one host and one guest
  - one host and multiple guests
  - multiple hosts
  - clearly distinct routes or product states

Transformation rule:

One Stage 4 row should represent one experimentally meaningful host-guest intercalation case.

If the Stage 2 summary collapses multiple cases into one row, Stage 4 should split them if the literature evidence is separable.

If the evidence is too entangled to split confidently, one row may remain aggregated but should be marked for review.

Why this step exists:

Stage 2 is optimized for extraction quality and evidence capture.

Stage 4 is optimized for descriptor comparison and prediction.

These require a finer record granularity.

## Step 3. Attach Supporting Evidence Chunks

Purpose:

- connect each candidate record to the best supporting chunks

Expected actions:

- retrieve all chunks for the source `paper_id`
- select chunks most relevant to:
  - synthesis route
  - characterization evidence
  - basal spacing or interlayer arrangement
  - success or uncertainty of intercalation

Required output fields:

- `supporting_chunk_ids`
- `supporting_section_types`
- `evidence_summary`

Why this step exists:

Stage 4 prediction should remain auditable.

Even after descriptors are computed, each row should still be traceable back to the literature evidence.

## Step 4. Normalize Host Identity

Purpose:

- standardize host representation across papers

Expected actions:

- parse raw host labels
- infer normalized composition format
- standardize divalent and trivalent metals
- standardize metal ratio if present
- standardize initial interlayer anion if present

Typical examples:

- `Zn-Al layered double hydroxide`
- `ZnAl-LDH`
- `Zn/Al hydrotalcite-like compound`

should map to one normalized representation.

Potential manual-review triggers:

- ambiguous mixed-metal descriptions
- multiple host ratios in one report
- unclear precursor vs final host state

Why this step exists:

Prediction on host-guest compatibility depends on consistent host identity.

## Step 5. Normalize Guest Identity

Purpose:

- resolve the organic guest into a machine-readable identity

Expected actions:

- collect raw guest labels from Stage 2
- standardize synonyms and abbreviations
- distinguish acid, salt, and anion forms when possible
- attempt to resolve to a canonical name
- attempt to resolve to a structure representation such as SMILES

Expected status outcomes:

- `resolved`
- `partially_resolved`
- `unresolved`

Manual-review triggers:

- abbreviation without expansion
- multiple candidate structures for the same name
- generic labels such as `dye`, `drug`, or `organic acid mixture`

Why this step exists:

No descriptor engine can operate reliably without guest identity normalization.

## Step 6. Standardize Route and Experimental Conditions

Purpose:

- convert raw synthesis wording into modeling-friendly labels

Expected actions:

- map raw route wording to `route_class`
- keep original route text
- extract major conditions when possible:
  - pH
  - temperature
  - time
  - solvent
  - post-treatment

Example mapping:

- `co-precipitation at constant pH` -> `coprecipitation`
- `anion exchange` -> `ion_exchange`
- `memory effect reconstruction` -> `reconstruction`

Manual-review triggers:

- multiple route stages with unclear primary route
- conflicting condition values across sections
- vague wording such as `prepared by a conventional method`

Why this step exists:

Route recommendation is one of the primary outputs of Stage 4.

It requires a standardized route vocabulary.

## Step 7. Assign Outcome and Evidence Labels

Purpose:

- translate extracted literature evidence into Stage 4 labels

Expected actions:

- determine whether intercalation is:
  - clearly successful
  - uncertain
  - lacking clear evidence
  - explicitly failed

- detect evidence modalities:
  - XRD
  - FTIR
  - thermal analysis
  - elemental analysis
  - microscopy
  - other supporting spectroscopy

- detect basal spacing change when numeric evidence is available

- assign evidence strength:
  - `strong`
  - `moderate`
  - `weak`

Suggested evidence logic:

- strong:
  - multiple independent characterization methods and clear structural change

- moderate:
  - one major structural method plus supporting textual interpretation

- weak:
  - ambiguous wording, indirect support, or incomplete data

Why this step exists:

Stage 4 should preserve uncertainty rather than forcing every record into a clean yes-no label.

## Step 8. Compute Descriptors

Purpose:

- add machine-readable host and guest features

Expected actions:

### 8A. Host descriptor derivation

- encode normalized host composition
- encode metal identity
- encode metal ratio
- encode initial interlayer anion
- encode basal spacing if available

### 8B. Guest descriptor derivation

- compute default cheminformatics descriptors
- count chemically relevant functional groups
- optionally compute advanced descriptors from conformers or semiempirical calculations

Descriptor policy:

- Level 1 and Level 2 descriptors should be the default required path
- Level 3 quantum-enhanced descriptors should be optional

Manual-review triggers:

- unresolved guest identity
- failed structure parsing
- impossible or inconsistent descriptor values

Why this step exists:

This is the point where Stage 4 becomes a descriptor-based system rather than only a structured text system.

## Step 9. Produce Curation Status and Modeling Eligibility

Purpose:

- decide whether the row is immediately usable for retrieval or predictive modeling

Expected actions:

- set `record_status`
- set `manual_review_required`
- set `training_row_eligible`
- assign exclusion reasons when needed

Recommended logic:

- usable for precedent retrieval:
  - host and guest identity mostly resolved
  - evidence provenance attached

- usable for predictive modeling:
  - descriptor vector complete enough
  - route class standardized
  - outcome label not fully ambiguous
  - evidence quality not weak

Why this step exists:

Not every row that is useful for literature precedent retrieval is automatically good enough for model training.

That distinction should be explicit.

## Automation vs Manual Review

The Stage 4 pipeline should be mostly automated, but not blindly automated.

### Good candidates for automation

- loading and grouping Stage 2 inputs
- attaching chunk provenance
- host normalization for common formats
- route vocabulary mapping
- descriptor calculation after guest resolution

### Likely manual-review points

- guest identity ambiguity
- multiple guests merged in one Stage 2 row
- unclear route precedence
- weak or conflicting intercalation evidence
- unresolved numeric spacing values

This review layer is not a flaw.

It is a necessary part of building a trustworthy chemistry-facing demo.

## Recommended Intermediate Artifacts

To keep the pipeline inspectable, the implementation should preserve intermediate artifacts.

Recommended checkpoints:

1. raw candidate rows after splitting
2. host-normalized rows
3. guest-resolved rows
4. descriptor-complete rows
5. review queue rows

This makes debugging and demo explanation much easier.

## Minimal First-Pass Implementation Strategy

The first implementation should avoid overengineering.

Recommended first-pass order:

1. create candidate rows from Stage 2
2. attach evidence chunks
3. normalize host names
4. normalize guest names for the easiest resolved cases
5. compute default guest descriptors where identity is resolved
6. standardize route labels
7. assign simple success and evidence labels
8. export curated and review-queue tables

Only after this should the project add:

- quantum descriptor augmentation
- predictive model training
- user-facing candidate recommendation

## Relationship to Later Stage 4 Components

This transformation pipeline feeds three later components:

### Precedent Retrieval

Requires:

- curated host-guest rows
- descriptor-ready identity fields
- provenance links

### Feasibility Prediction

Requires:

- descriptor-complete rows
- stable outcome labels
- enough training-eligible rows

### Route Recommendation

Requires:

- standardized route classes
- host and guest descriptors
- enough route-diverse precedent cases

## Recommended Next Document

The next Stage 4 document should define the guest descriptor engine itself:

- structure resolution policy
- descriptor tiers
- optional quantum descriptors
- expected run-time behavior for known and new molecules
