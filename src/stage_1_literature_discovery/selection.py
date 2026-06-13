from __future__ import annotations

from typing import Any, Dict, List


EXCLUDED_DOCUMENT_TYPES = {
    "review",
    "editorial",
    "commentary",
    "news",
    "letter",
}
HIGH_CITATION_EXCEPTION_THRESHOLD = 50
HIGH_IMPACT_FACTOR_EXCEPTION_THRESHOLD = 10.0
CORE_MATERIAL_SIGNAL_PATTERNS = [
    "ldh",
    "layered double hydroxide",
    "layered double hydroxides",
]
HOST_SYSTEM_SIGNAL_PATTERNS = [
    "znal",
    "zn-al",
    "mgal",
    "mg-al",
]
PROCESS_SIGNAL_PATTERNS = [
    "intercalat",
    "anion-exchange",
    "anion exchange",
    "ion-exchange",
    "ion exchange",
    "coprecipitation",
    "co-precipitation",
    "reconstruction",
    "rehydration",
    "memory effect",
    "synthesized",
    "synthesis route",
    "preparation route",
    "prepared",
]
GUEST_SIGNAL_PATTERNS = [
    "organic",
    "anion",
    "anions",
    "carboxylate",
    "dicarboxylate",
    "benzoate",
    "salicylate",
    "terephthalate",
    "isophthalate",
    "mercaptobenzothiazolate",
    "quinaldate",
    "inhibitor",
    "inhibitors",
    "surfactant",
    "drug",
    "molecule",
    "molecules",
    "guest",
    "guests",
]


def filter_record(record: Dict[str, Any], profile: Dict[str, Any]) -> Dict[str, Any]:
    title = str(record.get("title", "") or "").strip()
    document_type = str(record.get("document_type", "") or "").strip().lower()
    text = _build_record_text(record)
    citation_count = _safe_int(record.get("citation_count"))
    impact_factor = _safe_float(record.get("impact_factor"))

    rejection_reasons: List[str] = []
    warnings: List[str] = []

    if not title:
        rejection_reasons.append("missing_title")

    if document_type in EXCLUDED_DOCUMENT_TYPES:
        rejection_reasons.append(f"excluded_document_type:{document_type}")

    core_material_matches = _match_signal_patterns(
        text,
        profile.get("core_material_terms", []),
        CORE_MATERIAL_SIGNAL_PATTERNS,
    )
    if not core_material_matches:
        rejection_reasons.append("missing_core_material_signal")

    process_matches = _match_signal_patterns(
        text,
        profile.get("process_terms", []),
        PROCESS_SIGNAL_PATTERNS,
    )
    if not process_matches:
        rejection_reasons.append("missing_process_signal")

    guest_matches = _match_signal_patterns(
        text,
        profile.get("guest_terms", []),
        GUEST_SIGNAL_PATTERNS,
    )
    if not guest_matches:
        rejection_reasons.append("missing_guest_or_organic_signal")

    must_include_matches = _match_signal_patterns(
        text,
        profile.get("must_include_terms", []),
        CORE_MATERIAL_SIGNAL_PATTERNS + HOST_SYSTEM_SIGNAL_PATTERNS + PROCESS_SIGNAL_PATTERNS + GUEST_SIGNAL_PATTERNS,
    )
    if profile.get("must_include_terms") and not must_include_matches:
        rejection_reasons.append("missing_must_include_terms")

    exclusion_matches = _match_terms(text, profile.get("exclusion_terms", []))
    if exclusion_matches:
        rejection_reasons.append("matched_exclusion_terms")

    missing_quality_fields: List[str] = []
    if not record.get("year"):
        missing_quality_fields.append("year")
    if not record.get("doi"):
        missing_quality_fields.append("doi")
    if not record.get("abstract"):
        missing_quality_fields.append("abstract")

    if missing_quality_fields:
        if (
            citation_count > HIGH_CITATION_EXCEPTION_THRESHOLD
            or impact_factor > HIGH_IMPACT_FACTOR_EXCEPTION_THRESHOLD
        ):
            warnings.append(
                "missing_critical_metadata_but_kept_for_high_impact_exception"
            )
        else:
            rejection_reasons.append(
                "missing_critical_metadata:" + ",".join(missing_quality_fields)
            )

    if not record.get("source_url"):
        warnings.append("missing_source_url")

    return {
        "keep": len(rejection_reasons) == 0,
        "rejection_reasons": rejection_reasons,
        "warnings": warnings,
        "matched_terms": {
            "core_material_terms": core_material_matches,
            "process_terms": process_matches,
            "guest_terms": guest_matches,
            "must_include_terms": must_include_matches,
            "exclusion_terms": exclusion_matches,
        },
    }


def should_keep_record(record: Dict[str, Any], profile: Dict[str, Any]) -> bool:
    return filter_record(record, profile)["keep"]


def _build_record_text(record: Dict[str, Any]) -> str:
    fields = [
        record.get("title", ""),
        record.get("abstract", ""),
        record.get("keywords", ""),
        record.get("journal", ""),
    ]
    return " ".join(str(value).lower() for value in fields if value)


def _match_terms(text: str, terms: List[str]) -> List[str]:
    matches: List[str] = []
    for term in terms:
        normalized_term = str(term).strip().lower()
        if normalized_term and normalized_term in text:
            matches.append(term)
    return matches


def _match_signal_patterns(
    text: str,
    preferred_terms: List[str],
    fallback_patterns: List[str],
) -> List[str]:
    matches = _match_terms(text, preferred_terms)
    if matches:
        return matches

    fallback_matches: List[str] = []
    for pattern in fallback_patterns:
        normalized_pattern = pattern.strip().lower()
        if normalized_pattern and normalized_pattern in text:
            fallback_matches.append(pattern)
    return fallback_matches


def _safe_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
