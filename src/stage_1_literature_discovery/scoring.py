from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

HIGH_VALUE_GUEST_SIGNALS = [
    "carboxylate",
    "dicarboxylate",
    "terephthalate",
    "isophthalate",
    "salicylate",
    "quinaldate",
    "mercaptobenzothiazolate",
    "dodecyl sulfate",
    "organic inhibitor",
    "organic inhibitors",
    "organic anion",
    "organic anions",
]
HIGH_VALUE_PROCESS_SIGNALS = [
    "intercalat",
    "anion-exchange",
    "anion exchange",
    "ion-exchange",
    "ion exchange",
    "coprecipitation",
    "co-precipitation",
    "reconstruction",
    "rehydration",
]
HIGH_VALUE_EVIDENCE_SIGNALS = [
    "xrd",
    "x-ray diffraction",
    "basal spacing",
    "interlayer",
    "loading",
    "release",
    "successful intercalation",
    "structural evidence",
]
CHARACTERIZATION_SIGNALS = [
    "xrd",
    "x-ray diffraction",
    "ftir",
    "infrared",
    "tem",
    "sem",
    "tga",
    "dsc",
    "uv-visible",
    "uv-vis",
    "spectroscopy",
    "microscopy",
    "chemical analysis",
]
QUANTITATIVE_DATA_SIGNALS = [
    "loading",
    "release",
    "capacity",
    "kinetic",
    "kinetics",
    "equilibrium",
    "rate",
    "amounts of adsorbed",
    "mequiv/g",
    "wt%",
    "temperature",
    "concentration",
]
INTERLAYER_STRUCTURE_SIGNALS = [
    "interlayer",
    "basal spacing",
    "gallery",
    "orientation",
    "arrangement",
    "staging",
    "stacking",
    "structural model",
    "vertical orientation",
    "monolayer",
]
GUEST_SPECIFIC_SIGNALS = [
    "carboxylate",
    "dicarboxylate",
    "terephthalate",
    "isophthalate",
    "salicylate",
    "quinaldate",
    "mercaptobenzothiazolate",
    "dodecyl sulfate",
    "methyl orange",
    "cyclodextrin",
    "organic inhibitor",
    "organic inhibitors",
    "organic anion",
    "organic anions",
]
PRIMARY_INTERCALATION_TITLE_SIGNALS = [
    "intercalation of",
    "intercalated",
    "loaded with",
    "hosted in",
    "guest organic",
]


def compute_relevance_score(record: Dict[str, Any], profile: Dict[str, Any]) -> float:
    text = _build_record_text(record)
    title = str(record.get("title", "") or "").lower()
    score = 0.0

    if _contains_any(text, ["ldh", "layered double hydroxide", "layered double hydroxides"]):
        score += 20
    if _contains_any(text, ["znal", "zn-al", "mgal", "mg-al"]):
        score += 15
    if _contains_any(text, HIGH_VALUE_PROCESS_SIGNALS):
        score += 20
    if _contains_any(text, GUEST_SPECIFIC_SIGNALS):
        score += 25
    elif _contains_any(text, ["organic", "anion", "guest", "molecule"]):
        score += 10
    if _contains_any(title, PRIMARY_INTERCALATION_TITLE_SIGNALS):
        score += 10
    if _contains_any(title, ["znal", "zn-al", "mgal", "mg-al"]) and _contains_any(
        title,
        ["intercalat", "loaded with", "anion exchange", "ion exchange"],
    ):
        score += 10
    if _contains_any(text, CHARACTERIZATION_SIGNALS):
        score += 15
    if _contains_any(text, QUANTITATIVE_DATA_SIGNALS):
        score += 10
    if _contains_any(text, INTERLAYER_STRUCTURE_SIGNALS):
        score += 20

    return max(0.0, min(score, 100.0))


def compute_paper_quality_score(record: Dict[str, Any]) -> float:
    score = 0.0
    if record.get("title"):
        score += 15
    if record.get("abstract"):
        score += 20
    if record.get("doi"):
        score += 15
    if record.get("year"):
        score += 10
    if record.get("journal"):
        score += 10
    if record.get("source_url"):
        score += 10
    if record.get("open_access_url"):
        score += 10
    if record.get("impact_factor"):
        score += 10

    return min(score, 100.0)


def compute_citation_impact_score(record: Dict[str, Any]) -> float:
    citation_count = _safe_int(record.get("citation_count"))
    if citation_count <= 0:
        return 0.0
    if citation_count >= 200:
        return 100.0
    if citation_count >= 100:
        return 85.0
    if citation_count >= 50:
        return 70.0
    if citation_count >= 20:
        return 50.0
    if citation_count >= 5:
        return 30.0
    return 10.0


def compute_freshness_score(record: Dict[str, Any], profile: Dict[str, Any]) -> float:
    year = _safe_int(record.get("year"))
    if year <= 0:
        return 0.0

    current_year = datetime.now(timezone.utc).year
    preferred_start = _safe_int(profile.get("preferred_year_start")) or max(current_year - 10, 1900)
    preferred_end = _safe_int(profile.get("preferred_year_end")) or current_year

    if preferred_start <= year <= preferred_end:
        span = max(preferred_end - preferred_start, 1)
        distance_from_end = preferred_end - year
        return round(max(40.0, 100.0 - (distance_from_end / span) * 60.0), 2)

    if year > preferred_end:
        return 85.0

    year_gap = preferred_start - year
    if year_gap <= 2:
        return 55.0
    if year_gap <= 5:
        return 35.0
    if year_gap <= 10:
        return 20.0
    return 5.0


def compute_final_score(record: Dict[str, Any], profile: Dict[str, Any]) -> Dict[str, float]:
    relevance_score = compute_relevance_score(record, profile)
    paper_quality_score = compute_paper_quality_score(record)
    citation_impact_score = compute_citation_impact_score(record)
    freshness_score = compute_freshness_score(record, profile)

    weights = profile.get("ranking_weights", {})
    final_score = (
        relevance_score * float(weights.get("relevance", 0.5))
        + paper_quality_score * float(weights.get("paper_quality", 0.2))
        + citation_impact_score * float(weights.get("citation_impact", 0.15))
        + freshness_score * float(weights.get("freshness", 0.15))
    )

    return {
        "relevance_score": round(relevance_score, 2),
        "paper_quality_score": round(paper_quality_score, 2),
        "citation_impact_score": round(citation_impact_score, 2),
        "freshness_score": round(freshness_score, 2),
        "final_score": round(final_score, 2),
    }


def rank_records(records: List[Dict[str, Any]], profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    ranked_records: List[Dict[str, Any]] = []
    for record in records:
        enriched_record = dict(record)
        enriched_record["scores"] = compute_final_score(record, profile)
        ranked_records.append(enriched_record)

    ranked_records.sort(
        key=lambda item: (
            item["scores"]["final_score"],
            item["scores"]["relevance_score"],
            _safe_int(item.get("citation_count")),
        ),
        reverse=True,
    )
    return ranked_records


def _build_record_text(record: Dict[str, Any]) -> str:
    fields = [
        record.get("title", ""),
        record.get("abstract", ""),
        record.get("keywords", ""),
        record.get("journal", ""),
    ]
    return " ".join(str(value).lower() for value in fields if value)


def _contains_any(text: str, patterns: List[str]) -> bool:
    return any(pattern in text for pattern in patterns)


def _safe_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0
