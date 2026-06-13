# Stage 4 Prediction Layer

This document defines the prediction and recommendation logic for Stage 4.

It explains how Stage 4 should use curated host-guest records and descriptor packages to generate forward-looking guidance for a new or known candidate molecule.

## Goal

Given:

- a selected or inferred LDH host
- a known or new organic guest
- an optional preferred route or condition hint

Stage 4 should return:

1. a feasibility estimate for intercalation
2. a ranked list of plausible synthesis routes
3. the most relevant precedent cases
4. a compact explanation describing why the recommendation was made

## Why This Layer Exists

Stage 1 to Stage 3 are evidence-facing.

They answer:

- what papers exist
- what those papers reported
- what the extracted evidence says

Stage 4 adds a decision-facing layer.

It answers:

- what is likely to work next
- what known examples are most similar
- which route seems most plausible

## Core Design Principle

The first Stage 4 version should be a hybrid recommendation system, not a single opaque model.

This means the prediction layer should combine:

- precedent retrieval
- simple descriptor-based scoring
- route ranking
- evidence-grounded explanation

This design is more realistic and more defensible than claiming a high-confidence black-box predictor on a small, biased literature set.

## Official Prediction Outputs

Each Stage 4 prediction result should contain four blocks.

### 1. Feasibility block

Required fields:

- `feasibility_score`
- `feasibility_label`
- `feasibility_confidence`

Recommended labels:

- `likely`
- `uncertain`
- `unlikely`

### 2. Route recommendation block

Required fields:

- `route_rankings`
- `route_top_choice`
- `route_confidence`

Each route entry should ideally include:

- route class
- route score
- supporting rationale

### 3. Precedent block

Required fields:

- `similar_cases`
- `similar_case_count`

Each similar case should ideally include:

- record ID
- paper ID
- host
- guest
- route
- outcome label
- evidence strength
- similarity score

### 4. Explanation block

Required fields:

- `explanation_summary`
- `key_positive_factors`
- `key_risk_factors`
- `evidence_note`

This explanation should remain compact and readable.

## Prediction Layer Architecture

The prediction layer should be implemented as four connected modules.

## Module A. Precedent Retrieval

Purpose:

- find the most similar known host-guest cases from the Stage 4 precedent library

This is the anchor of the whole prediction layer.

Even if no trained model exists yet, precedent retrieval alone already produces a valuable chemistry recommendation workflow.

### Inputs

- normalized host identity
- guest descriptor vector
- optional route filter

### Retrieval logic

The first version should support similarity from:

- host identity match or partial match
- guest descriptor similarity
- optional route similarity
- optional evidence-quality weighting

### Similarity philosophy

Similarity should not be purely guest-based.

The same guest may behave differently in:

- ZnAl-LDH
- MgAl-LDH
- carbonate precursors
- nitrate precursors

So the system should combine:

- host-side compatibility
- guest-side similarity
- route context when needed

### Expected output

Return the top similar cases with:

- similarity score
- route
- outcome
- evidence strength
- short evidence summary

## Module B. Feasibility Scoring

Purpose:

- estimate whether intercalation is plausible for the queried host-guest pair

This should be conservative.

The first version should prefer calibrated recommendation behavior over aggressive certainty.

### Feasibility inputs

- host descriptors
- guest descriptors
- outcome distribution among similar precedent cases
- evidence strength of similar cases
- optional route context

### Recommended implementation strategy

The first-pass feasibility score should be hybrid:

1. precedent similarity contribution
2. simple learned or rule-based descriptor contribution
3. uncertainty penalty when data coverage is weak

This is better than relying only on:

- pure nearest-neighbor retrieval
- or a pure classifier trained on sparse labels

### Output interpretation

The raw score may be numeric, but the user-facing output should be mapped to:

- `likely`
- `uncertain`
- `unlikely`

### Confidence logic

Feasibility confidence should depend on:

- number of similar precedent cases
- agreement among those cases
- quality of the underlying evidence
- completeness of the guest descriptor package

This means a high feasibility score with weak evidence should not be presented as high-confidence.

## Module C. Route Ranking

Purpose:

- recommend which synthesis route is most plausible if the candidate appears intercalable

This is one of the most practically useful Stage 4 outputs.

### Route ranking inputs

- host descriptors
- guest descriptors
- route frequencies among similar precedent cases
- route success outcomes among similar precedent cases
- condition context when available

### Ranking philosophy

The system should first ask:

- is intercalation plausible at all

Only after that should it ask:

- which route is more plausible

This avoids producing overly confident route advice for poor candidates.

### First-pass route ranking logic

The first implementation can be simple and still valid:

1. gather similar precedent cases
2. group by route class
3. weight by similarity and evidence strength
4. downweight routes supported only by weak or ambiguous cases
5. rank the routes

### Output style

Each route recommendation should ideally include:

- route class
- relative score
- number of supporting cases
- one-line reason

Example reasons:

- similar aromatic carboxylates were usually inserted by coprecipitation
- ion exchange was more common for already expanded nitrate hosts
- carbonate precursors were rarely associated with successful insertion for similar bulky guests

## Module D. Explanation Generation

Purpose:

- translate the retrieval and scoring logic into a human-readable recommendation

This is a key demo feature.

A prediction without explanation will feel fragile.

### Explanation sources

The explanation should be generated from:

- similar precedent cases
- descriptor comparisons
- route support patterns
- uncertainty signals

### Explanation structure

The first-pass explanation should answer four questions:

1. Why does the system think this candidate is likely or unlikely?
2. Which precedent cases most strongly support that view?
3. Which route seems most plausible and why?
4. What are the main uncertainties or risks?

### Explanation tone

It should sound like:

- evidence-grounded recommendation
- not absolute truth

Good phrasing:

- similar dicarboxylate guests in MgAl-LDH were commonly reported as successful by ion exchange
- the current prediction is uncertain because the guest identity is resolved but no close precedent exists for this host composition

## Recommended Prediction Strategy for the First Version

The first Stage 4 version should use a layered recommendation strategy.

### Layer 1. Retrieval-first reasoning

Always retrieve the closest known cases first.

This is the minimum viable intelligence of the system.

### Layer 2. Lightweight scoring

Use a simple model or scoring formula to combine:

- host compatibility
- guest similarity
- route support
- evidence quality

Possible first-pass options:

- weighted nearest-neighbor scoring
- logistic regression
- random forest
- small gradient boosting model

The exact model matters less than the surrounding explanation and uncertainty handling.

### Layer 3. Uncertainty adjustment

Downweight confidence when:

- guest identity is only partially resolved
- advanced descriptors are missing for difficult molecules
- the precedent pool is tiny
- nearby cases disagree strongly

This is especially important because the literature is not a balanced dataset.

## Recommended Output Logic

The prediction layer should not emit only a single number.

A practical output should include:

- a top-line feasibility label
- one to three route suggestions
- three to five similar cases
- one short explanation paragraph
- one short warning paragraph when uncertainty is high

This makes the result usable for both:

- demo presentation
- actual scientific discussion

## Handling the Negative-Label Problem

The prediction layer must explicitly account for the fact that failed intercalation cases are underreported.

### Implication 1

A high density of successful precedent cases does not prove universal success.

It only indicates that the literature contains similar successful examples.

### Implication 2

An absence of precedent should not automatically mean `unlikely`.

It may simply mean:

- underexplored chemistry
- limited literature coverage
- unresolved guest identity

### Implication 3

The system should be more willing to output:

- `uncertain`

than to overclaim:

- `unlikely`

This is scientifically safer and more honest.

## Recommended Confidence Framework

The system should separate:

- prediction score
- confidence in that score

These are not the same.

### Example

A candidate may receive:

- moderate feasibility score
- low confidence

if:

- the nearest precedents are weakly similar
- evidence quality is mixed
- the descriptor package is incomplete

This distinction will make the demo much stronger.

## Interaction With Stage 3

Stage 4 should not replace Stage 3 answer generation.

Instead, Stage 3 and Stage 4 should complement each other.

### Stage 3

- answers literature questions
- cites extracted evidence

### Stage 4

- recommends candidate behavior
- cites similar precedent cases

The prediction layer may still reuse Stage 3 style explanation formatting, but its internal logic is different.

## Minimal Viable Stage 4 Prediction Engine

The first working version should be able to do the following:

1. accept a host and guest query
2. resolve or load the guest descriptor package
3. retrieve similar precedent cases
4. calculate a lightweight feasibility score
5. rank routes by weighted precedent support
6. emit a short explanation and an uncertainty note

That is enough for a serious demo.

It is not necessary in the first pass to train a large or highly optimized model.

## What Is Out of Scope for the First Pass

The first prediction layer should not try to do all of the following:

- exact basal-spacing regression
- exact success-probability calibration from large balanced datasets
- generative inverse design of new guests
- fully automated route-condition optimization
- strong claims about unexplored chemistry without precedent support

These can become future extensions, but they should not define the first implementation target.

## Recommended Next Document

The next Stage 4 document should define the implementation plan:

- which scripts or modules need to exist
- what each one reads and writes
- which components are batch-only
- which components must also support later web queries
