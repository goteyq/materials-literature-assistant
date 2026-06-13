# Stage 4 Guest Descriptor Engine

This document defines the Guest Descriptor Engine for Stage 4.

Its job is to convert an organic guest mention into a descriptor package that can be used for:

- precedent retrieval
- descriptor similarity comparison
- feasibility scoring
- route recommendation

This engine is required because literature extraction usually provides only:

- a guest name
- an abbreviation
- sometimes a formula

That is not sufficient for chemistry-aware prediction.

## Goal

Given a guest input, produce:

- normalized guest identity
- machine-readable structure representation
- descriptor set
- quality flags

The same engine should work for:

- guests extracted from literature
- new user-provided candidate molecules

## Why This Engine Exists

Stage 2 extracts text.

Stage 4 needs chemistry-aware features.

The guest descriptor engine is the layer that bridges those two worlds.

Without it, Stage 4 would remain a text-matching system rather than a molecular reasoning system.

## Supported Input Types

The engine should accept several kinds of input because real literature and user queries are messy.

### Type A. Name-based input

Examples:

- `cefadroxil`
- `gluconate`
- `4-biphenylacetate`

### Type B. Abbreviation-based input

Examples:

- `BPA`
- `HBS`
- `HBC`

### Type C. Formula-like input

Examples:

- `C7H5O3-`
- guest anion formulas reported in papers

### Type D. Structure-native input

Examples:

- SMILES
- MOL
- SDF

### Type E. Ambiguous text input

Examples:

- `organic acid`
- `dye`
- `drug anion`

These should be accepted but usually marked as unresolved.

## Core Output Package

For each guest, the engine should return a structured output block with four parts.

### Part 1. Identity block

- `guest_label_raw`
- `guest_name_normalized`
- `guest_aliases`
- `guest_formula`
- `guest_smiles`
- `guest_inchi_key`

### Part 2. Descriptor block

- basic descriptors
- cheminformatics descriptors
- optional quantum or semiempirical descriptors

### Part 3. Quality block

- `guest_structure_status`
  - `resolved`
  - `partially_resolved`
  - `unresolved`

- `guest_identity_confidence`
  - `high`
  - `medium`
  - `low`

- `guest_descriptor_level`
  - `basic`
  - `rdkit`
  - `quantum_enhanced`

### Part 4. Provenance block

- how the identity was resolved
- which tool or rule produced the structure
- whether any manual correction occurred

## Engine Architecture

The guest descriptor engine should be implemented as five sequential layers.

## Layer 1. Input Cleaning and Normalization

Purpose:

- clean the raw input text
- standardize spacing, punctuation, and formatting
- detect whether the input looks like a name, abbreviation, formula, or structure

Expected actions:

- trim whitespace
- unify dash and bracket forms
- remove obvious OCR noise where possible
- preserve the original raw label

Why this layer exists:

Even simple name resolution becomes unreliable if the raw text is noisy.

## Layer 2. Identity Resolution

Purpose:

- resolve the guest to a canonical chemical identity

Expected actions:

- attempt synonym matching
- expand known abbreviations
- distinguish acid form vs anion form vs salt form
- try to resolve a standard structure representation

Expected outputs:

- canonical guest name
- canonical SMILES where possible
- InChIKey where possible
- resolution confidence

Important chemistry rule:

The engine should preserve whether the literature is referring to:

- neutral molecule
- acid form
- deprotonated anion
- sodium or other counterion salt

This matters because intercalation usually concerns the charged guest form, not just the neutral parent molecule.

### Resolution outcomes

#### Resolved

A single chemically plausible structure is assigned.

#### Partially resolved

The guest family is known, but the exact structure or charge state is still uncertain.

#### Unresolved

The input is too generic or ambiguous to map reliably.

## Layer 3. Default Descriptor Computation

Purpose:

- compute the standard descriptor package for most rows

This should be the default operational mode for Stage 4.

The descriptor engine should not require quantum chemistry in order to be useful.

### 3A. Basic descriptors

These are low-cost and should be computed whenever the structure is resolved.

- molecular weight
- elemental composition
- heavy atom count
- formal charge
- ring count
- aromatic ring count
- hydrogen bond donor count
- hydrogen bond acceptor count

### 3B. Cheminformatics descriptors

These are the main descriptor set for first-pass modeling.

- TPSA
- logP
- rotatable bond count
- topological flexibility proxies
- simple size descriptors
- functional group counts

### 3C. Function-group features

These should be treated as first-class chemistry features because they are directly relevant to LDH intercalation behavior.

- carboxylate count
- sulfonate count
- phosphate count
- hydroxyl count
- amine count
- amide count

Why these matter:

Intercalation behavior is strongly tied to:

- charge state
- multidentate character
- hydrogen-bonding capacity
- steric size
- aromatic or aliphatic character

## Layer 4. Optional Geometry and Quantum Enhancement

Purpose:

- compute higher-value chemistry descriptors when needed

This layer should be optional and should never block the entire Stage 4 pipeline.

### 4A. Geometry descriptors

These may be estimated from generated conformers or simple 3D models:

- maximum molecular length
- minimum width
- estimated molecular volume
- aspect ratio proxies

These are relevant because interlayer accommodation depends partly on molecular size and shape.

### 4B. Electronic descriptors

These may be derived from lightweight semiempirical or quantum calculations:

- dipole moment
- partial charge summaries
- electrostatic polarity proxies
- frontier orbital proxies
- HOMO-LUMO gap proxy

### Recommended computation policy

The first Stage 4 implementation should prefer:

- default cheminformatics descriptors for all resolved guests
- optional advanced descriptors only for:
  - selected benchmark sets
  - user-requested deep analysis
  - ambiguous molecules where 2D descriptors seem insufficient

Why this policy is important:

The final demo will likely be used through a local web interface.

If every new molecule requires quantum calculation, the system becomes slow and fragile.

A stable default path is more important than maximal descriptor richness.

## Layer 5. Quality Control and Review Routing

Purpose:

- decide whether the descriptor package is trustworthy enough for downstream use

Expected checks:

- was the guest identity resolved cleanly
- does the charge state make chemical sense
- are descriptor values physically plausible
- is the structure missing or malformed

Expected outputs:

- `descriptor_vector_ready`
- `manual_review_required`
- `training_row_eligible`
- review notes

This layer is important because a wrong guest structure is worse than a missing one.

## Descriptor Tiers

The engine should explicitly support descriptor tiers rather than pretending every record is equally rich.

### Tier 1. Identity-basic

Used when only simple identity and low-cost descriptors are available.

Appropriate for:

- early curation
- unresolved or partially resolved molecules
- retrieval support only

### Tier 2. RDKit-ready

Used when a resolved structure exists and standard cheminformatics descriptors are available.

Appropriate for:

- most precedent retrieval
- first-pass feasibility modeling
- first-pass route recommendation

### Tier 3. Quantum-enhanced

Used when advanced descriptors were computed successfully.

Appropriate for:

- higher-value benchmark cases
- sensitivity analysis
- future model refinement

## Runtime Strategy for New User Molecules

The engine must eventually support user-provided molecules at query time.

Recommended runtime behavior:

### Fast path

If the user provides a resolvable name or SMILES:

- normalize identity
- compute default descriptors
- return retrieval and prediction results quickly

### Deep-analysis path

If the user requests a richer analysis:

- generate optional geometry descriptors
- optionally run lightweight electronic descriptor calculation
- update the recommendation with the enhanced descriptor set

This two-speed design is better than a single heavy pipeline.

It keeps the normal workflow practical while still allowing stronger chemistry analysis when needed.

## What Should Not Be Assumed

The engine should not assume:

- every literature name is already standardized
- every abbreviation is globally unique
- every paper reports the exact guest charge state
- every user input is chemically clean
- every descriptor needs DFT-level accuracy

These are unrealistic assumptions and would make the system brittle.

## Chemistry-Specific Considerations for LDH Intercalation

The guest descriptor engine should be aware of several domain-specific realities.

### 1. Charged form matters more than neutral parent name

For LDH intercalation, the relevant species is often the anionic form.

Example:

- a paper may mention an acid by name
- but the intercalated species is actually the deprotonated anion

The engine should preserve that distinction when possible.

### 2. Counterions may be irrelevant to the intercalated species

A sodium salt may simply be the precursor source of the guest anion.

The engine should separate:

- precursor salt identity
- actual guest species identity

### 3. Functional-group density matters

For LDH systems, one highly relevant question is not only molecular size, but also:

- how many charge-bearing groups exist
- how strongly hydrated the guest is likely to be
- how likely the guest is to interact electrostatically or through hydrogen bonding

### 4. Steric bulk matters, but simple molecular weight is not enough

Two guests with similar mass may behave differently because of:

- planarity
- rigidity
- aromaticity
- multidentate geometry

That is why geometry-aware descriptors are useful as an optional enhancement.

## Suggested Implementation Priorities

The first implementation should proceed in this order.

1. Input cleaning
2. Guest identity normalization
3. Standard structure representation
4. Default descriptor computation
5. Quality flags
6. Optional advanced descriptors

This order matters because advanced chemistry descriptors are only useful if the identity layer is already reliable.

## Failure Handling Policy

The engine should fail gracefully.

If identity resolution fails:

- keep the raw label
- mark the structure unresolved
- skip descriptor computation
- send the row to manual review

If advanced descriptors fail:

- keep the default descriptor package
- downgrade the descriptor tier
- do not fail the whole record

This policy keeps Stage 4 usable even with noisy literature data.

## Recommended Role in the Stage 4 System

The guest descriptor engine should be treated as a reusable subsystem rather than a one-off script.

It should eventually support:

- batch processing of literature-derived guests
- single-molecule query processing
- optional descriptor refresh when better structure resolution is available

That makes it useful for both:

- offline database construction
- online recommendation for new candidate molecules

## Recommended Next Document

The next Stage 4 document should define the prediction layer itself:

- precedent retrieval logic
- feasibility scoring logic
- route ranking logic
- explanation generation logic
