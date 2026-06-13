# Stage 4 Schema

This document defines the official record schema for Stage 4.

The schema is designed for one host-guest intercalation case.

It is the working bridge between:

- Stage 2 extracted evidence
- descriptor computation
- precedent retrieval
- lightweight predictive modeling

## Core Rule

One Stage 4 row should represent one experimentally meaningful host-guest intercalation record.

It should not represent:

- an entire paper
- an entire review of one guest family
- a mixed set of unrelated experiments

If one paper reports multiple guest species, multiple hosts, or multiple clearly distinct routes, it may generate multiple Stage 4 rows.

## Record Groups

The schema is divided into seven groups:

1. record identity
2. literature provenance
3. host descriptors
4. guest descriptors
5. route and condition fields
6. outcome and evidence labels
7. modeling support fields

## 1. Record Identity

These fields uniquely identify the Stage 4 row.

- `record_id`
  - unique Stage 4 row ID
  - example: `HXG_000001`

- `paper_id`
  - inherited from Stage 1 and Stage 2
  - example: `PAPER_0018`

- `record_version`
  - schema or row version if later corrections are made

- `record_status`
  - allowed values:
    - `draft`
    - `validated`
    - `needs_review`

## 2. Literature Provenance

These fields preserve the connection to source literature.

- `paper_title`
- `doi`
- `journal`
- `year`
- `source_database`
- `source_record_id`

- `supporting_chunk_ids`
  - list of Stage 2 chunk IDs supporting this row

- `supporting_section_types`
  - list such as `methods`, `results_discussion`, `abstract`

- `supporting_quotes_summary`
  - short human-readable note summarizing the evidence source

Purpose:

- make every Stage 4 row traceable
- support later QA and user-facing explanation

## 3. Host Descriptor Fields

These fields define the LDH host side.

### 3A. Host Identity

- `host_label_raw`
  - raw host text from Stage 2

- `host_family_normalized`
  - normalized host family name
  - example: `LDH`

- `host_composition_normalized`
  - normalized composition
  - example: `ZnAl-LDH`, `MgAl-LDH`

- `divalent_metal`
  - example: `Zn`, `Mg`, `Ni`

- `trivalent_metal`
  - example: `Al`, `Fe`, `Cr`

- `host_m2_m3_ratio_text`
  - raw ratio mention from literature

- `host_m2_m3_ratio_numeric`
  - standardized numeric ratio when available

### 3B. Host Structural State

- `host_initial_interlayer_anion`
  - example: `NO3-`, `Cl-`, `CO3^2-`

- `host_initial_basal_spacing_nm`
  - numeric value when resolvable

- `host_crystallinity_note`
  - optional qualitative note

- `host_morphology_note`
  - optional note on nanosheets, platelets, film, coating, etc.

### 3C. Host Descriptor Quality

- `host_identity_confidence`
  - `high`, `medium`, `low`

- `host_descriptor_source`
  - `stage2_text`
  - `manual_review`
  - `derived_standardization`

## 4. Guest Descriptor Fields

These fields define the organic guest side.

### 4A. Guest Identity

- `guest_label_raw`
  - raw guest name from Stage 2

- `guest_name_normalized`
  - canonical guest name after normalization

- `guest_aliases`
  - list of synonyms or abbreviations found

- `guest_formula`
  - molecular formula if known

- `guest_smiles`
  - canonical SMILES if resolvable

- `guest_inchi_key`
  - optional, if structure resolution is implemented

- `guest_charge_text`
  - raw literature charge description

- `guest_formal_charge`
  - standardized integer charge if resolvable

### 4B. Basic Molecular Descriptors

- `guest_molecular_weight`
- `guest_heavy_atom_count`
- `guest_hbond_donor_count`
- `guest_hbond_acceptor_count`
- `guest_rotatable_bond_count`
- `guest_ring_count`
- `guest_aromatic_ring_count`
- `guest_tpsa`
- `guest_logp`

These should come from the default cheminformatics layer rather than manual paper reading.

### 4C. Functional Group Descriptors

- `guest_carboxylate_count`
- `guest_sulfonate_count`
- `guest_phosphate_count`
- `guest_hydroxyl_count`
- `guest_amine_count`
- `guest_amide_count`

These are especially relevant because intercalation behavior is often tied to charge-bearing and hydrogen-bonding functional groups.

### 4D. Optional Geometry and Electronic Descriptors

- `guest_max_length_angstrom`
- `guest_min_width_angstrom`
- `guest_estimated_volume`
- `guest_dipole_moment`
- `guest_partial_charge_summary`
- `guest_homo_lumo_gap_proxy`

These fields are optional in the first implementation.

They should be allowed to remain null without invalidating the row.

### 4E. Guest Descriptor Quality

- `guest_identity_confidence`
  - `high`, `medium`, `low`

- `guest_structure_status`
  - `resolved`
  - `partially_resolved`
  - `unresolved`

- `guest_descriptor_level`
  - `basic`
  - `rdkit`
  - `quantum_enhanced`

- `guest_descriptor_source`
  - `manual_entry`
  - `name_resolution`
  - `rdkit`
  - `semiempirical`
  - `dft`

## 5. Route and Condition Fields

These fields describe how intercalation was attempted.

### 5A. Route Fields

- `route_label_raw`
  - raw synthesis wording from Stage 2

- `route_class`
  - normalized main class:
    - `coprecipitation`
    - `ion_exchange`
    - `reconstruction`
    - `hydrothermal_assisted`
    - `other`

- `route_subtype`
  - optional finer label

### 5B. Core Condition Fields

- `condition_pH_text`
- `condition_pH_numeric`

- `condition_temperature_text`
- `condition_temperature_c`

- `condition_time_text`
- `condition_time_hours`

- `condition_solvent`
- `condition_guest_loading_text`
- `condition_atmosphere`
- `condition_post_treatment`

### 5C. Condition Quality

- `condition_extraction_confidence`
  - `high`, `medium`, `low`

- `condition_missingness_note`
  - short note when important parameters are absent

## 6. Outcome and Evidence Fields

These fields are the most important for prediction labels.

### 6A. Intercalation Outcome

- `intercalation_outcome_label`
  - recommended values:
    - `success`
    - `uncertain`
    - `no_clear_evidence`
    - `failure_reported`

This is better than a forced binary label because the literature often lacks explicit failures.

- `intercalation_success_score`
  - optional numeric score for downstream modeling
  - example range: `0.0` to `1.0`

### 6B. Structural Evidence

- `xrd_evidence_present`
  - boolean

- `ftir_evidence_present`
  - boolean

- `elemental_analysis_evidence_present`
  - boolean

- `thermal_analysis_evidence_present`
  - boolean

- `microscopy_evidence_present`
  - boolean

- `spectroscopy_other_evidence_present`
  - boolean

- `basal_spacing_change_reported`
  - boolean

- `initial_basal_spacing_nm`
- `final_basal_spacing_nm`
- `basal_spacing_delta_nm`

- `orientation_or_arrangement_note`
  - text note about monolayer, bilayer, tilted arrangement, gallery packing, etc.

### 6C. Evidence Quality

- `evidence_strength`
  - recommended values:
    - `strong`
    - `moderate`
    - `weak`

- `evidence_summary`
  - one concise natural-language summary

- `outcome_label_source`
  - `stage2_extraction`
  - `manual_review`
  - `rule_based_assignment`

## 7. Modeling Support Fields

These fields exist for Stage 4 retrieval and prediction logic.

- `descriptor_vector_ready`
  - boolean

- `similarity_index_ready`
  - boolean

- `training_row_eligible`
  - boolean

- `training_exclusion_reason`
  - nullable text

- `manual_review_required`
  - boolean

- `manual_review_reason`
  - nullable text

- `notes`
  - free text for curation comments

## Required vs Optional Fields

### Required for a valid Stage 4 row

At minimum, these should exist:

- `record_id`
- `paper_id`
- `paper_title`
- `host_label_raw`
- `host_composition_normalized` or enough text to infer it later
- `guest_label_raw`
- `route_label_raw` or `route_class`
- `intercalation_outcome_label`
- `supporting_chunk_ids`

### Required for descriptor-based prediction eligibility

To be eligible for predictive modeling, a row should usually also have:

- resolved host identity
- resolved guest identity
- at least default guest descriptors
- route standardization
- evidence quality not equal to weak

### Optional in the first pass

These may remain null initially:

- `guest_dipole_moment`
- `guest_partial_charge_summary`
- `guest_homo_lumo_gap_proxy`
- `guest_max_length_angstrom`
- `guest_min_width_angstrom`
- `guest_estimated_volume`

## Field Sources

The schema intentionally mixes three source types.

### Type A. Direct Stage 2 carry-over

Examples:

- `paper_id`
- `paper_title`
- `guest_label_raw`
- `host_label_raw`
- `route_label_raw`
- `supporting_chunk_ids`
- `evidence_summary`

### Type B. Standardized or rule-derived fields

Examples:

- `host_composition_normalized`
- `route_class`
- `intercalation_outcome_label`
- `evidence_strength`
- `final_basal_spacing_nm`

### Type C. Computed descriptor fields

Examples:

- `guest_smiles`
- `guest_tpsa`
- `guest_logp`
- `guest_carboxylate_count`
- `guest_dipole_moment`

This separation matters because later QA should distinguish extracted facts from computed features.

## Label Philosophy

The first Stage 4 version should avoid overclaiming a clean success-failure classifier.

Because negative examples are sparse, the schema should preserve uncertainty explicitly.

That is why:

- `intercalation_outcome_label` includes `uncertain` and `no_clear_evidence`
- `evidence_strength` is stored separately
- `training_row_eligible` is stored separately

This gives the modeling layer room to be conservative and honest.

## Example Minimal Row

The following is only an illustrative shape.

```json
{
  "record_id": "HXG_000001",
  "paper_id": "PAPER_0071",
  "paper_title": "Controlled release of organic-inorganic nanohybrid:cefadroxil intercalated Zn-Al-layered double hydroxide",
  "host_label_raw": "Zn-Al-layered double hydroxide",
  "host_composition_normalized": "ZnAl-LDH",
  "guest_label_raw": "cefadroxil",
  "guest_name_normalized": "cefadroxil",
  "guest_smiles": "",
  "route_label_raw": "co-precipitation at constant pH",
  "route_class": "coprecipitation",
  "intercalation_outcome_label": "success",
  "xrd_evidence_present": true,
  "ftir_evidence_present": true,
  "basal_spacing_change_reported": true,
  "supporting_chunk_ids": ["CHUNK_00547", "CHUNK_00550"],
  "evidence_strength": "strong",
  "training_row_eligible": false,
  "training_exclusion_reason": "guest descriptors not yet computed"
}
```

## Recommended Next Document

The next Stage 4 document should define the transformation pipeline:

- how Stage 2 rows become Stage 4 rows
- how guest identity is normalized
- how descriptors are computed
- where manual review is inserted
- how modeling-ready tables are exported
