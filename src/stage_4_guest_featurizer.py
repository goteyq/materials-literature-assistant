from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence
from urllib.parse import quote

import requests

try:
    from rdkit import Chem
    from rdkit.Chem import Crippen
    from rdkit.Chem import Descriptors
    from rdkit.Chem import Lipinski
    from rdkit.Chem import rdMolDescriptors
    RDKIT_AVAILABLE = True
except ImportError:
    Chem = None
    Crippen = None
    Descriptors = None
    Lipinski = None
    rdMolDescriptors = None
    RDKIT_AVAILABLE = False

try:
    from src.text_cleaning import clean_text_for_display
except ModuleNotFoundError:
    from text_cleaning import clean_text_for_display


DEFAULT_INPUT_PATH = "outputs/stage_4/stage_4_guest_resolved_records.jsonl"
DEFAULT_OUTPUT_PATH = "outputs/stage_4/stage_4_descriptor_ready_records.jsonl"
DEFAULT_FAILURES_PATH = "outputs/stage_4/stage_4_guest_descriptor_failures.jsonl"
DEFAULT_REPORT_PATH = "outputs/stage_4/stage_4_guest_featurizer_report.json"

PUBCHEM_PROPERTIES = [
    "MolecularFormula",
    "MolecularWeight",
    "XLogP",
    "TPSA",
    "HBondDonorCount",
    "HBondAcceptorCount",
    "RotatableBondCount",
    "HeavyAtomCount",
    "InChIKey",
    "CanonicalSMILES",
    "ConnectivitySMILES",
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return clean_text_for_display(str(value)).strip()


def append_reason(existing: str, new_reason: str) -> str:
    reasons = [item.strip() for item in existing.split(";") if item.strip()]
    if new_reason not in reasons:
        reasons.append(new_reason)
    return "; ".join(reasons)


def unique_preserve_order(values: Iterable[str]) -> List[str]:
    seen = set()
    output: List[str] = []
    for value in values:
        normalized = clean_text(value)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        output.append(normalized)
    return output


def build_query_candidates(record: Dict[str, Any]) -> List[str]:
    candidates: List[str] = []
    normalized_name = clean_text(record.get("guest_name_normalized", ""))
    candidates.append(normalized_name)

    lowered = normalized_name.lower()
    if lowered.endswith("acetate"):
        candidates.append(normalized_name[:-7] + "acetic acid")
    if "carboxylate" in lowered:
        candidates.append(re.sub(r"carboxylate", "carboxylic acid", normalized_name, flags=re.IGNORECASE))
    if "sulfonate" in lowered:
        candidates.append(re.sub(r"sulfonate", "sulfonic acid", normalized_name, flags=re.IGNORECASE))
    if "sulfate" in lowered:
        candidates.append(re.sub(r"sulfate", "sulfuric acid ester", normalized_name, flags=re.IGNORECASE))

    candidates.append(clean_text(record.get("guest_label_raw", "")))
    candidates.extend(record.get("guest_aliases", []) or [])

    raw_label = clean_text(record.get("guest_label_raw", ""))
    for token in re.findall(r"\(([^()]*)\)", raw_label):
        cleaned = clean_text(token)
        if cleaned and not re.fullmatch(r"[A-Za-z0-9\-\+]{1,10}", cleaned):
            candidates.append(cleaned)

    if "presumably" in raw_label.lower():
        presumed = raw_label.split("presumably", 1)[-1]
        presumed = presumed.split("or similar", 1)[0]
        presumed = re.sub(r"based on.*", "", presumed, flags=re.IGNORECASE)
        candidates.append(clean_text(presumed.strip(" ()")))

    return unique_preserve_order(candidates)


def fetch_pubchem_properties(query_name: str, timeout_seconds: int = 20, max_attempts: int = 3) -> Dict[str, Any] | None:
    if not query_name:
        return None
    properties = ",".join(PUBCHEM_PROPERTIES)
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{quote(query_name)}/property/{properties}/JSON"
    )
    for attempt in range(max_attempts):
        try:
            response = requests.get(url, timeout=timeout_seconds)
        except requests.RequestException:
            if attempt < max_attempts - 1:
                time.sleep(1.2 * (attempt + 1))
                continue
            return None

        if response.status_code == 200:
            try:
                body = response.json()
            except ValueError:
                if attempt < max_attempts - 1:
                    time.sleep(1.2 * (attempt + 1))
                    continue
                return None
            rows = body.get("PropertyTable", {}).get("Properties", [])
            if not rows:
                return None
            return rows[0]

        if response.status_code in {408, 425, 429, 500, 502, 503, 504} and attempt < max_attempts - 1:
            time.sleep(1.2 * (attempt + 1))
            continue
        return None

    return None


def safe_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def infer_ring_counts(smiles: str) -> tuple[int | None, int | None]:
    if not smiles:
        return None, None
    ring_digits = set(re.findall(r"(?<!%)\d", smiles))
    if not ring_digits:
        return 0, 0
    ring_count = len(ring_digits)
    aromatic_like = bool(re.search(r"[cnops]", smiles)) or (ring_count > 0 and smiles.count("=C") >= 2)
    aromatic_ring_count = ring_count if aromatic_like else 0
    return ring_count, aromatic_ring_count


def count_substructure(smiles: str, patterns: Sequence[str]) -> int | None:
    if not smiles:
        return None
    return sum(len(re.findall(pattern, smiles)) for pattern in patterns)


def infer_functional_group_counts(smiles: str) -> Dict[str, int | None]:
    if not smiles:
        return {
            "guest_carboxylate_count": None,
            "guest_sulfonate_count": None,
            "guest_phosphate_count": None,
            "guest_hydroxyl_count": None,
            "guest_amine_count": None,
            "guest_amide_count": None,
        }

    carboxylate_count = count_substructure(smiles, [r"C\(=O\)\[O-\]", r"C\(=O\)O"])
    sulfonate_count = count_substructure(smiles, [r"S\(=O\)\(=O\)\[O-\]", r"S\(=O\)\(=O\)O"])
    phosphate_count = count_substructure(smiles, [r"P\(=O\)"])
    amide_count = count_substructure(smiles, [r"C\(=O\)N", r"NC\(=O\)"])

    nitrogen_atoms = len(re.findall(r"(?<![A-Za-z])N(?![a-z])", smiles))
    amine_count = max(nitrogen_atoms - (amide_count or 0), 0)

    hydroxyl_count = len(re.findall(r"(?<![=\[])(O)(?![A-Za-z0-9])", smiles))

    return {
        "guest_carboxylate_count": carboxylate_count,
        "guest_sulfonate_count": sulfonate_count,
        "guest_phosphate_count": phosphate_count,
        "guest_hydroxyl_count": hydroxyl_count,
        "guest_amine_count": amine_count,
        "guest_amide_count": amide_count,
    }


def is_pubchem_match_chemically_plausible(record: Dict[str, Any], properties: Dict[str, Any], matched_query: str) -> bool:
    smiles = clean_text(properties.get("ConnectivitySMILES", ""))
    if not smiles:
        return False

    normalized_name = clean_text(record.get("guest_name_normalized", "")).lower()
    raw_label = clean_text(record.get("guest_label_raw", "")).lower()
    text = f"{normalized_name} {raw_label} {matched_query.lower()}"
    functional_groups = infer_functional_group_counts(smiles)

    if any(token in text for token in ("acetate", "benzoate", "carboxylate", "gluconate", "glutamate", "citrate", "propionate", "butyrate", "formate")):
        if (functional_groups.get("guest_carboxylate_count") or 0) == 0:
            return False

    if any(token in text for token in ("sulfonate", "sulphate", "sulfate")):
        if (functional_groups.get("guest_sulfonate_count") or 0) == 0:
            return False

    if "phosphate" in text:
        if (functional_groups.get("guest_phosphate_count") or 0) == 0:
            return False

    return True


def resolve_descriptor_lookup(record: Dict[str, Any]) -> tuple[Dict[str, Any] | None, str]:
    for candidate in build_query_candidates(record):
        properties = fetch_pubchem_properties(candidate)
        if properties and is_pubchem_match_chemically_plausible(record, properties, candidate):
            return properties, candidate
    return None, ""


def count_rdkit_substructure(mol: Any, smarts: str) -> int:
    pattern = Chem.MolFromSmarts(smarts)
    if pattern is None:
        return 0
    return len(mol.GetSubstructMatches(pattern, uniquify=True))


def enrich_with_rdkit(smiles: str) -> Dict[str, Any] | None:
    if not smiles or not RDKIT_AVAILABLE:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    ring_info = mol.GetRingInfo()
    aromatic_ring_count = 0
    for ring in ring_info.AtomRings():
        if all(mol.GetAtomWithIdx(atom_idx).GetIsAromatic() for atom_idx in ring):
            aromatic_ring_count += 1

    return {
        "guest_formula": str(rdMolDescriptors.CalcMolFormula(mol)),
        "guest_molecular_weight": float(Descriptors.MolWt(mol)),
        "guest_heavy_atom_count": int(mol.GetNumHeavyAtoms()),
        "guest_hbond_donor_count": int(Lipinski.NumHDonors(mol)),
        "guest_hbond_acceptor_count": int(Lipinski.NumHAcceptors(mol)),
        "guest_rotatable_bond_count": int(Lipinski.NumRotatableBonds(mol)),
        "guest_ring_count": int(ring_info.NumRings()),
        "guest_aromatic_ring_count": int(aromatic_ring_count),
        "guest_tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "guest_logp": float(Crippen.MolLogP(mol)),
        "guest_carboxylate_count": int(count_rdkit_substructure(mol, "[CX3](=O)[O-,OH]")),
        "guest_sulfonate_count": int(count_rdkit_substructure(mol, "[SX4](=O)(=O)[O-,OH]")),
        "guest_phosphate_count": int(count_rdkit_substructure(mol, "[PX4](=O)([O-,OH])[O-,OH]")),
        "guest_hydroxyl_count": int(count_rdkit_substructure(mol, "[OX2H]")),
        "guest_amine_count": int(count_rdkit_substructure(mol, "[NX3;!$(NC=O)]")),
        "guest_amide_count": int(count_rdkit_substructure(mol, "[NX3][CX3](=O)[#6,#7,#8]")),
    }


def featurize_record(record: Dict[str, Any]) -> Dict[str, Any]:
    updated = dict(record)
    review_reason = clean_text(record.get("manual_review_reason", ""))

    explicit_smiles = clean_text(record.get("guest_smiles", ""))
    properties: Dict[str, Any] | None = None
    matched_query = ""
    descriptor_source = "query_smiles_plus_rdkit" if explicit_smiles else "pubchem_lookup"

    if explicit_smiles:
        smiles = explicit_smiles
        molecular_weight = None
        xlogp = None
        tpsa = None
        hbd = None
        hba = None
        rotatable = None
        heavy_atoms = None
    else:
        properties, matched_query = resolve_descriptor_lookup(record)
        if not properties:
            review_reason = append_reason(review_reason, "guest_descriptor_lookup_failed")
            updated["descriptor_vector_ready"] = False
            updated["guest_descriptor_level"] = clean_text(record.get("guest_descriptor_level", "")) or "basic"
            updated["manual_review_reason"] = review_reason
            updated["manual_review_required"] = True
            updated["record_status"] = "needs_review"
            updated["training_row_eligible"] = False
            updated["training_exclusion_reason"] = "guest_descriptor_lookup_failed"
            return updated

        smiles = clean_text(properties.get("CanonicalSMILES", "")) or clean_text(properties.get("ConnectivitySMILES", ""))
        molecular_weight = safe_float(properties.get("MolecularWeight"))
        xlogp = safe_float(properties.get("XLogP"))
        tpsa = safe_float(properties.get("TPSA"))
        hbd = safe_int(properties.get("HBondDonorCount"))
        hba = safe_int(properties.get("HBondAcceptorCount"))
        rotatable = safe_int(properties.get("RotatableBondCount"))
        heavy_atoms = safe_int(properties.get("HeavyAtomCount"))

    ring_count, aromatic_ring_count = infer_ring_counts(smiles)
    functional_groups = infer_functional_group_counts(smiles)
    rdkit_features = enrich_with_rdkit(smiles)

    if rdkit_features:
        updated["guest_formula"] = clean_text(updated.get("guest_formula", "")) or clean_text(rdkit_features.get("guest_formula", ""))
        molecular_weight = safe_float(rdkit_features.get("guest_molecular_weight")) or molecular_weight
        heavy_atoms = safe_int(rdkit_features.get("guest_heavy_atom_count")) or heavy_atoms
        hbd = safe_int(rdkit_features.get("guest_hbond_donor_count")) or hbd
        hba = safe_int(rdkit_features.get("guest_hbond_acceptor_count")) or hba
        rotatable = safe_int(rdkit_features.get("guest_rotatable_bond_count")) or rotatable
        ring_count = safe_int(rdkit_features.get("guest_ring_count"))
        aromatic_ring_count = safe_int(rdkit_features.get("guest_aromatic_ring_count"))
        tpsa = safe_float(rdkit_features.get("guest_tpsa")) or tpsa
        xlogp = safe_float(rdkit_features.get("guest_logp")) or xlogp
        functional_groups = {
            key: safe_int(rdkit_features.get(key))
            for key in (
                "guest_carboxylate_count",
                "guest_sulfonate_count",
                "guest_phosphate_count",
                "guest_hydroxyl_count",
                "guest_amine_count",
                "guest_amide_count",
            )
        }
        descriptor_source = "query_smiles_plus_rdkit" if explicit_smiles else "pubchem_smiles_plus_rdkit"

    if properties:
        updated["guest_formula"] = clean_text(updated.get("guest_formula", "")) or clean_text(properties.get("MolecularFormula", ""))
        updated["guest_inchi_key"] = clean_text(updated.get("guest_inchi_key", "")) or clean_text(properties.get("InChIKey", ""))

    updated["guest_smiles"] = smiles or clean_text(record.get("guest_smiles", ""))
    updated["guest_molecular_weight"] = molecular_weight
    updated["guest_heavy_atom_count"] = heavy_atoms
    updated["guest_hbond_donor_count"] = hbd
    updated["guest_hbond_acceptor_count"] = hba
    updated["guest_rotatable_bond_count"] = rotatable
    updated["guest_ring_count"] = ring_count
    updated["guest_aromatic_ring_count"] = aromatic_ring_count
    updated["guest_tpsa"] = tpsa
    updated["guest_logp"] = xlogp
    updated.update(functional_groups)
    updated["descriptor_vector_ready"] = True
    updated["guest_descriptor_level"] = "basic"
    updated["guest_descriptor_source"] = descriptor_source
    updated["training_row_eligible"] = False
    updated["training_exclusion_reason"] = "stage4_route_and_labeling_not_completed"

    notes = clean_text(record.get("notes", ""))
    lookup_note = f"descriptor_lookup_query={matched_query}"
    updated["notes"] = f"{notes}; {lookup_note}".strip("; ").strip()

    updated["manual_review_reason"] = review_reason
    updated["manual_review_required"] = bool(review_reason)
    if review_reason:
        updated["record_status"] = "needs_review"

    return updated


def build_report(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    ready = sum(1 for record in records if record.get("descriptor_vector_ready"))
    failures = len(records) - ready
    with_smiles = sum(1 for record in records if clean_text(record.get("guest_smiles", "")))
    with_logp = sum(1 for record in records if record.get("guest_logp") is not None)
    with_tpsa = sum(1 for record in records if record.get("guest_tpsa") is not None)
    return {
        "row_count": len(records),
        "descriptor_ready_count": ready,
        "descriptor_failed_count": failures,
        "rows_with_smiles": with_smiles,
        "rows_with_logp": with_logp,
        "rows_with_tpsa": with_tpsa,
        "manual_review_required_count": sum(1 for record in records if record.get("manual_review_required")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute first-pass guest descriptors for Stage 4 guest-resolved records.")
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help="Input JSONL path for guest-resolved Stage 4 rows.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="Output JSONL path for descriptor-ready Stage 4 rows.")
    parser.add_argument("--failures", default=DEFAULT_FAILURES_PATH, help="Output JSONL path for descriptor lookup failures.")
    parser.add_argument("--report", default=DEFAULT_REPORT_PATH, help="Output JSON report path.")
    args = parser.parse_args()

    input_records = load_jsonl(Path(args.input))
    output_records = [featurize_record(record) for record in input_records]
    failures = [record for record in output_records if not record.get("descriptor_vector_ready")]

    write_jsonl(Path(args.output), output_records)
    write_jsonl(Path(args.failures), failures)

    report = build_report(output_records)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "output": args.output,
                "failures": args.failures,
                "report": args.report,
                **report,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
