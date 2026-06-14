from __future__ import annotations

import re
from typing import Any, Dict, List


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


NEUTRAL_SOLVENT_NAMES = {
    "water",
    "h2o",
    "ethanol",
    "ethnol",
    "ethyl alcohol",
    "methanol",
    "propanol",
    "isopropanol",
    "acetone",
    "acetonitrile",
    "dmf",
    "dimethylformamide",
    "dmso",
    "dimethyl sulfoxide",
    "toluene",
    "hexane",
}

IONIZABLE_OR_ANION_HINTS = {
    "acid",
    "ate",
    "carboxylate",
    "sulfonate",
    "sulfate",
    "phosphate",
    "phosphonate",
    "anion",
    "salt",
}


def formula_has_explicit_charge(formula: str) -> bool:
    text = formula.replace(" ", "")
    return bool(re.search(r"([+-]\d*|\d+[+-])$", text))


def numeric_value(record: Dict[str, Any], key: str) -> float:
    value = record.get(key)
    if value in (None, ""):
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def text_has_any(text: str, hints: set[str]) -> bool:
    lowered = text.lower()
    for hint in hints:
        if hint == "ate":
            if re.search(r"\b[a-z0-9-]*ate\b", lowered):
                return True
            continue
        if re.search(rf"\b{re.escape(hint)}\b", lowered):
            return True
    return False


def has_anionic_or_ionizable_signal(record: Dict[str, Any]) -> bool:
    name = clean_text(record.get("guest_name_normalized", "")) or clean_text(record.get("guest_label_raw", ""))
    formula = clean_text(record.get("guest_formula", ""))
    charge = record.get("guest_formal_charge")
    if charge not in (None, ""):
        try:
            if float(charge) < 0:
                return True
        except (TypeError, ValueError):
            pass
    if formula_has_explicit_charge(formula):
        return True
    if text_has_any(name, IONIZABLE_OR_ANION_HINTS):
        return True
    return any(
        numeric_value(record, key) > 0
        for key in (
            "guest_carboxylate_count",
            "guest_sulfonate_count",
            "guest_phosphate_count",
        )
    )


def is_known_neutral_solvent_like(record: Dict[str, Any]) -> bool:
    name = (clean_text(record.get("guest_name_normalized", "")) or clean_text(record.get("guest_label_raw", ""))).lower()
    formula = clean_text(record.get("guest_formula", "")).replace(" ", "")
    smiles = clean_text(record.get("guest_smiles", "")).lower()
    if name in NEUTRAL_SOLVENT_NAMES:
        return True
    if formula in {"H2O", "C2H6O", "CH4O", "C3H8O", "C3H6O", "C2H3N"}:
        return True
    if smiles in {"o", "cco", "co", "cc(o)c", "cc(=o)c", "cc#n"}:
        return True
    return False


def is_small_neutral_nonionic(record: Dict[str, Any]) -> bool:
    if has_anionic_or_ionizable_signal(record):
        return False
    molecular_weight = numeric_value(record, "guest_molecular_weight")
    heavy_atoms = numeric_value(record, "guest_heavy_atom_count")
    if molecular_weight and molecular_weight <= 120:
        return True
    if heavy_atoms and heavy_atoms <= 8:
        return True
    return is_known_neutral_solvent_like(record)


def is_water_like(record: Dict[str, Any]) -> bool:
    name = (clean_text(record.get("guest_name_normalized", "")) or clean_text(record.get("guest_label_raw", ""))).lower()
    formula = clean_text(record.get("guest_formula", "")).replace(" ", "")
    smiles = clean_text(record.get("guest_smiles", "")).lower()
    return name in {"water", "h2o"} or formula == "H2O" or smiles == "o"


def build_blocked_neutral_guest_text(record: Dict[str, Any]) -> str:
    host = clean_text(record.get("host_composition_normalized", "")) or clean_text(record.get("host_label_raw", "LDH"))
    guest = clean_text(record.get("guest_name_normalized", "")) or clean_text(record.get("guest_label_raw", "the guest"))
    formula = clean_text(record.get("guest_formula", ""))
    formula_note = f" ({formula})" if formula else ""
    if is_water_like(record):
        return "\n".join(
            [
                "Recommendation Summary:",
                (
                    f"Water{formula_note} is commonly present in LDH interlayers as hydration/interlayer water, "
                    f"but it is not a target charge-balancing guest for {host} in the same sense as an organic anion."
                ),
                "",
                "How to interpret the question:",
                "- If you mean whether LDH can contain interlayer water, the answer is yes; hydrated LDH galleries commonly contain water.",
                "- If you mean whether water should be treated as the designed intercalated guest replacing anions, that is not the normal LDH intercalation model.",
                "- Route recommendations such as ion exchange are therefore not meaningful for water as the target guest.",
                "",
                "Suggested validation:",
                "- Use XRD/TGA and humidity or drying controls to distinguish reversible hydration changes from a stable guest-intercalated phase.",
            ]
        )
    return "\n".join(
        [
            "Recommendation Summary:",
            (
                f"{guest}{formula_note} is not a good target guest for stable ion-exchange intercalation into {host}. "
                "The chemically safer interpretation is solvent treatment, swelling, adsorption, or interlayer-water effects rather than true charge-balancing LDH intercalation."
            ),
            "",
            "Why this is not a typical LDH intercalation case:",
            "- LDH galleries are charge-balanced mainly by anions; a neutral small molecule does not replace interlayer anions in the usual ion-exchange sense.",
            "- The guest lacks a clear anionic or strongly ionizable group needed for stable host-guest charge compensation.",
            "- Similar successful LDH precedents with large organic anions should not be transferred directly to this neutral guest.",
            "",
            "Suggested route:",
            "- Do not start with ion exchange as a target intercalation route for this guest.",
            "- If you still want to test it, frame the experiment as solvent treatment or swelling behavior, not as a primary guest-intercalation experiment.",
            "",
            "Suggested validation:",
            "- Check XRD for any reversible basal-spacing change, then use TGA/FTIR to distinguish retained guest from residual solvent or surface adsorption.",
            "- Treat XRD or FTIR changes alone as insufficient unless loading/retention evidence supports a stable interlayer species.",
        ]
    )


def evaluate_stage4_chemistry_gate(record: Dict[str, Any]) -> Dict[str, Any]:
    reasons: List[str] = []
    if is_known_neutral_solvent_like(record):
        reasons.append("guest_is_known_neutral_solvent_or_water")
    if is_small_neutral_nonionic(record):
        reasons.append("guest_is_small_neutral_nonionic")

    if reasons and not has_anionic_or_ionizable_signal(record):
        return {
            "allow_prediction": False,
            "gate_label": "blocked_neutral_guest",
            "reasons": reasons,
            "recommendation_text": build_blocked_neutral_guest_text(record),
        }

    return {
        "allow_prediction": True,
        "gate_label": "passed",
        "reasons": [],
        "recommendation_text": "",
    }
