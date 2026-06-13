# Stage 4 Blueprint

This document defines the Stage 4 architecture before implementation starts.

Stage 4 is the descriptor-based prediction and recommendation layer built on top of the Stage 1-3 workflow.

It does not replace literature retrieval or evidence extraction. Instead, it converts the curated LDH intercalation corpus into a small chemistry-aware decision engine.

## Goal

Stage 4 answers a forward-looking question:

Given an LDH host system and a new or known organic guest, how likely is intercalation, which synthesis route is most plausible, and which precedent cases support that recommendation?

## Why Stage 4 Exists

Stage 1 finds relevant papers.

Stage 2 extracts structured evidence from PDFs.

Stage 3 answers evidence-grounded questions about known literature.

Stage 4 moves one step further:

- from retrieval to recommendation
- from extracted facts to descriptor-based comparison
- from known papers to prediction for new candidate molecules

## Core Design Principle

The core unit of Stage 4 is not the paper.

The core unit is one host-guest intercalation record.

Each record should represent one experimentally meaningful case:

- one host system
- one guest species
- one route
- one condition block
- one success or failure assessment
- one evidence package

This experiment-level granularity is required because prediction should learn from host-guest behavior, not just paper metadata.

## Official Stage 4 Outputs

Stage 4 should eventually produce four outputs for a query molecule:

1. Feasibility estimate
   - likely
   - uncertain
   - unlikely

2. Route recommendation
   - ranked synthesis routes such as coprecipitation, ion exchange, reconstruction, or hydrothermal-assisted processing

3. Similar precedent cases
   - the closest literature examples from the curated database

4. Explanation block
   - a short rationale describing which descriptors and precedent cases drove the recommendation

## Stage 4 Architecture

Stage 4 should be implemented as four connected layers.

### Layer A. Structure Normalization

Purpose:

- resolve guest identity from paper text or user input
- normalize synonyms, abbreviations, and salt forms
- connect the guest to a machine-readable structure

Expected input forms:

- common name
- chemical formula
- abbreviated name
- SMILES
- mol or sdf file

Expected output:

- canonical guest name
- normalized structure representation
- quality flags showing whether identity resolution was reliable

This layer is mandatory because descriptor generation depends on a stable molecular representation.

### Layer B. Descriptor Engine

Purpose:

- compute comparable numeric features for host and guest systems

This layer should be split into three levels.

#### Level 1. Basic identity descriptors

Low-cost descriptors derived from structure parsing:

- molecular weight
- elemental composition
- formal charge
- heavy atom count
- ring count
- hydrogen bond donor and acceptor counts
- aromaticity indicators

#### Level 2. Cheminformatics descriptors

The default descriptor layer for bulk processing:

- TPSA
- logP
- rotatable bond count
- estimated molecular size
- functional group counts such as carboxylate, sulfonate, phosphate, hydroxyl, and amine groups
- simple 3D size proxies when conformers are available

This should be the default operational mode because it is fast enough for batch runs and for later web use.

#### Level 3. Optional quantum or semiempirical descriptors

Used only when more chemistry-specific discrimination is needed:

- dipole moment
- partial charge summaries
- frontier orbital proxies
- electrostatic descriptors
- conformer-sensitive energetic descriptors

This layer should be optional.

It is valuable, but it should not block the main pipeline because user-facing prediction must remain stable and reasonably fast.

### Layer C. Precedent Library

Purpose:

- store descriptor-ready host-guest experiment records
- support retrieval of similar known examples
- serve as the training table for lightweight prediction models

Each record should combine:

- paper identity
- host descriptors
- guest descriptors
- route labels
- condition fields
- evidence strength
- outcome labels

This library is the bridge between Stage 2 extraction and Stage 4 prediction.

### Layer D. Prediction and Recommendation Engine

Purpose:

- turn descriptors into usable experimental guidance

The prediction layer should be multi-part rather than a single black-box model.

#### D1. Similar-case retrieval

Given a host and guest pair:

- retrieve the nearest precedent cases
- show their routes, outcomes, and evidence

This is the most interpretable component and should exist even before any statistical model is trained.

#### D2. Feasibility scoring

Estimate whether intercalation is plausible for the queried host-guest pair.

Recommended output style:

- probability-like score
- mapped label such as likely, uncertain, or unlikely

#### D3. Route ranking

If feasibility is acceptable, rank plausible synthesis routes.

Recommended behavior:

- first estimate whether intercalation is realistic
- then recommend the route

This avoids pretending to optimize a route for a pair that is already a weak candidate.

#### D4. Condition hinting

This should not be framed as exact prediction.

Instead, it should be a retrieval-guided recommendation layer:

- typical pH range among similar cases
- common precursor anion choices
- whether carbonate forms should be avoided
- whether direct coprecipitation or ion exchange appears more plausible

## Handling the Negative-Sample Problem

A critical Stage 4 limitation is that the literature mostly reports successful intercalation cases.

Direct failure reports are sparse.

This means Stage 4 should not initially be framed as a clean binary classifier trained on balanced success and failure data.

Instead, the first implementation should be described more carefully:

- descriptor-based recommendation
- precedent similarity retrieval
- probability estimation under limited negative labels

Possible future strategies for weak negatives:

- ambiguous or low-evidence cases marked as uncertain
- non-intercalation adsorption papers considered only after manual review
- synthetic weak negatives generated from chemically implausible host-guest pairings, but clearly flagged as derived rather than observed

## Stage 4 Inputs From Earlier Stages

Stage 4 should reuse earlier outputs rather than reparse raw PDFs from scratch.

Primary inputs:

- `outputs/stage_2/extracted/structured_experiments.jsonl`
- `outputs/stage_2/extracted/evidence_chunks.jsonl`
- `outputs/stage_1/stage_1_filtered_records.json`

Useful existing fields from Stage 2 include:

- host material names
- host composition mentions
- guest species mentions
- synthesis method text
- intercalation evidence text
- basal spacing or d003 text
- characterization method text
- mechanistic interpretation text

These fields are not yet descriptor-ready, but they are the correct raw material for Stage 4.

## What Stage 4 Must Add Beyond Stage 2

Stage 2 gives extracted text and structured summaries.

Stage 4 still needs:

- canonical host identity
- canonical guest identity
- descriptor tables
- route label standardization
- explicit success or uncertainty labels
- similarity and prediction logic

## Minimum Viable Stage 4

The first workable Stage 4 implementation should not try to solve everything.

The minimum viable version should do the following:

1. Normalize guest identity
2. Compute default guest descriptors
3. Standardize a small host descriptor table
4. Build a precedent library at the host-guest record level
5. Retrieve similar precedent cases
6. Produce a lightweight feasibility score
7. Rank likely synthesis routes

This is enough to make Stage 4 demonstrable without overcommitting to full-scale quantum chemistry or a heavy ML stack.

## What Is Out of Scope for the First Pass

The first Stage 4 version should not require:

- full DFT for every guest
- perfect negative labels
- high-throughput ab initio screening
- a large end-to-end deep learning model
- instant web-scale throughput

These may be future enhancements, but they should not define the first implementation target.

## Recommended Next Document

The next Stage 4 document should define the official schema for one host-guest intercalation record.

That schema should specify:

- which columns come from Stage 2
- which columns come from descriptor computation
- which columns need manual review
- which columns act as labels for prediction

Once that schema is fixed, implementation can begin safely.
