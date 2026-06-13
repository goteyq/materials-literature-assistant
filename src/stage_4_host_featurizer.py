from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

try:
    from src.text_cleaning import clean_text_for_display
except ModuleNotFoundError:
    from text_cleaning import clean_text_for_display


DEFAULT_INPUT_PATH = "outputs/stage_4/stage_4_labeled_records.jsonl"
DEFAULT_OUTPUT_PATH = "outputs/stage_4/stage_4_host_featured_records.jsonl"
DEFAULT_REPORT_PATH = "outputs/stage_4/stage_4_host_featurizer_report.json"

KNOWN_DIVALENT_METALS = ["Mg", "Zn", "Ni", "Cu", "Ca", "Co", "Mn"]
KNOWN_TRIVALENT_METALS = ["Al", "Fe", "Cr", "Ga", "Tb", "La"]
KNOWN_ANIONS = ["NO3-", "Cl-", "CO3^2-", "SO4^2-"]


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


def safe_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def normalize_ratio_for_model(value: Any) -> tuple[float | None, bool, bool]:
    numeric = safe_float(value)
    if numeric is not None:
        return numeric, True, False
    return 2.0, False, True


def one_hot(value: str, allowed_values: Sequence[str], prefix: str) -> Dict[str, int]:
    cleaned = clean_text(value)
    output = {f"{prefix}_{item.replace('^', '').replace('-', '_').replace('+', 'plus')}": 0 for item in allowed_values}
    if cleaned in allowed_values:
        key = f"{prefix}_{cleaned.replace('^', '').replace('-', '_').replace('+', 'plus')}"
        output[key] = 1
    else:
        output[f"{prefix}_other"] = 1 if cleaned else 0
    if f"{prefix}_other" not in output:
        output[f"{prefix}_other"] = 0 if cleaned in allowed_values else int(bool(cleaned))
    return output


def infer_anion_charge_magnitude(anion: str) -> int | None:
    cleaned = clean_text(anion)
    if not cleaned:
        return None
    if "2-" in cleaned:
        return 2
    if cleaned.endswith("-"):
        return 1
    return None


def summarize_host_features(record: Dict[str, Any]) -> str:
    parts: List[str] = []
    composition = clean_text(record.get("host_composition_normalized", ""))
    pair = clean_text(record.get("host_metal_pair_key", ""))
    anion = clean_text(record.get("host_initial_interlayer_anion", ""))
    ratio = record.get("host_ratio_for_model")
    if composition:
        parts.append(composition)
    if pair and pair != composition.replace("-LDH", ""):
        parts.append(pair)
    if anion:
        parts.append(f"anion={anion}")
    if ratio is not None:
        parts.append(f"m2/m3={ratio:g}")
    return "; ".join(parts)


def featurize_record(record: Dict[str, Any]) -> Dict[str, Any]:
    updated = dict(record)

    family = clean_text(record.get("host_family_normalized", ""))
    composition = clean_text(record.get("host_composition_normalized", ""))
    divalent = clean_text(record.get("divalent_metal", ""))
    trivalent = clean_text(record.get("trivalent_metal", ""))
    anion = clean_text(record.get("host_initial_interlayer_anion", ""))
    confidence = clean_text(record.get("host_identity_confidence", ""))

    ratio_value, ratio_known, ratio_imputed = normalize_ratio_for_model(record.get("host_m2_m3_ratio_numeric"))
    metal_pair_key = f"{divalent}{trivalent}" if divalent and trivalent else ""

    updated["host_is_ldh"] = int(family == "LDH")
    updated["host_identity_confidence_score"] = {"high": 1.0, "medium": 0.6, "low": 0.2}.get(confidence, 0.0)
    updated["host_metal_pair_key"] = metal_pair_key
    updated["host_metal_pair_known"] = bool(metal_pair_key)
    updated["host_ratio_for_model"] = ratio_value
    updated["host_ratio_known"] = ratio_known
    updated["host_ratio_imputed_default"] = ratio_imputed
    updated["host_interlayer_anion_known"] = bool(anion)
    updated["host_interlayer_anion_charge_magnitude"] = infer_anion_charge_magnitude(anion)
    updated["host_composition_feature_text"] = composition or metal_pair_key
    updated["host_structure_feature_summary"] = summarize_host_features(
        {
            **updated,
            "host_ratio_for_model": ratio_value,
            "host_metal_pair_key": metal_pair_key,
        }
    )

    for key, value in one_hot(divalent, KNOWN_DIVALENT_METALS, "host_divalent").items():
        updated[key] = value
    for key, value in one_hot(trivalent, KNOWN_TRIVALENT_METALS, "host_trivalent").items():
        updated[key] = value
    for key, value in one_hot(anion, KNOWN_ANIONS, "host_anion").items():
        updated[key] = value

    updated["host_feature_vector_ready"] = bool(family == "LDH" and metal_pair_key)

    if updated["host_feature_vector_ready"] and updated.get("descriptor_vector_ready"):
        updated["similarity_index_ready"] = True
    elif "similarity_index_ready" not in updated:
        updated["similarity_index_ready"] = False

    if not updated["host_feature_vector_ready"] and not clean_text(updated.get("training_exclusion_reason", "")):
        updated["training_exclusion_reason"] = "host_feature_vector_incomplete"

    return updated


def build_report(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    pair_counts: Dict[str, int] = {}
    for record in records:
        pair = clean_text(record.get("host_metal_pair_key", ""))
        if pair:
            pair_counts[pair] = pair_counts.get(pair, 0) + 1

    top_pairs = sorted(pair_counts.items(), key=lambda item: (-item[1], item[0]))[:10]
    return {
        "row_count": len(records),
        "host_feature_vector_ready_count": sum(1 for record in records if record.get("host_feature_vector_ready")),
        "host_ratio_known_count": sum(1 for record in records if record.get("host_ratio_known")),
        "host_ratio_imputed_count": sum(1 for record in records if record.get("host_ratio_imputed_default")),
        "host_interlayer_anion_known_count": sum(1 for record in records if record.get("host_interlayer_anion_known")),
        "similarity_index_ready_count": sum(1 for record in records if record.get("similarity_index_ready")),
        "top_host_pairs": [{"host_metal_pair_key": pair, "count": count} for pair, count in top_pairs],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Encode normalized host fields into modeling-ready Stage 4 host features.")
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help="Input JSONL path for labeled Stage 4 rows.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="Output JSONL path for host-featured Stage 4 rows.")
    parser.add_argument("--report", default=DEFAULT_REPORT_PATH, help="Output JSON report path.")
    args = parser.parse_args()

    input_records = load_jsonl(Path(args.input))
    output_records = [featurize_record(record) for record in input_records]
    write_jsonl(Path(args.output), output_records)

    report = build_report(output_records)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"output": args.output, "report": args.report, **report}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
