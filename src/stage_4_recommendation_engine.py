from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import requests

try:
    from src.llm_router import get_route
    from src.stage_4_feasibility_model import build_result as build_feasibility_result
    from src.stage_4_route_ranker import build_result as build_route_result
    from src.stage_4_precedent_retriever import load_json, load_query_record, retrieve_similar_cases
except ModuleNotFoundError:
    from llm_router import get_route
    from stage_4_feasibility_model import build_result as build_feasibility_result
    from stage_4_route_ranker import build_result as build_route_result
    from stage_4_precedent_retriever import load_json, load_query_record, retrieve_similar_cases


DEFAULT_MANIFEST_PATH = "outputs/stage_4/stage_4_precedent_index_manifest.json"
DEFAULT_PRIMARY_INDEX_PATH = "outputs/stage_4/stage_4_precedent_index_primary.json"
DEFAULT_SECONDARY_INDEX_PATH = "outputs/stage_4/stage_4_precedent_index_secondary.json"
DEFAULT_QUERY_SOURCE_PATH = "outputs/stage_4/stage_4_host_featured_records.jsonl"
DEFAULT_OUTPUT_PATH = "outputs/stage_4/stage_4_recommendation_result.json"


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def clean_answer_text(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"<think>.*?</think>", " ", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def request_ollama_text(
    prompt: str,
    model: str,
    base_url: str,
    timeout_seconds: int,
    num_predict: int,
    temperature: float,
) -> str:
    payload = {
        "model": model,
        "stream": False,
        "prompt": prompt,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }
    response = requests.post(
        f"{base_url.rstrip('/')}/api/generate",
        json=payload,
        timeout=(10, timeout_seconds),
    )
    response.raise_for_status()
    body = response.json()
    if "response" not in body:
        raise ValueError("Ollama response does not contain a response field.")
    return clean_answer_text(str(body["response"]))


def build_recommendation_prompt(result: Dict[str, Any]) -> str:
    query = result.get("query", {})
    similar_cases = result.get("similar_cases", [])
    route_rankings = result.get("route_rankings", [])

    similar_case_blocks: List[str] = []
    for index, case in enumerate(similar_cases[:5], start=1):
        metadata = case.get("metadata", {})
        similar_case_blocks.append(
            "\n".join(
                [
                    f"[Similar Case {index}]",
                    f"record_id: {case.get('record_id', '')}",
                    f"pool: {case.get('pool', '')}",
                    f"similarity_score: {case.get('similarity_score', 0.0)}",
                    f"host: {metadata.get('host_composition_normalized', '')}",
                    f"guest: {metadata.get('guest_name_normalized', '')}",
                    f"route: {metadata.get('route_label_raw', '')}",
                    f"outcome: {metadata.get('intercalation_outcome_label', '')}",
                    f"evidence_strength: {metadata.get('evidence_strength', '')}",
                    f"evidence_summary: {metadata.get('evidence_summary', '')}",
                ]
            )
        )

    route_blocks: List[str] = []
    for index, route in enumerate(route_rankings[:4], start=1):
        route_blocks.append(
            "\n".join(
                [
                    f"[Route {index}]",
                    f"route_label: {route.get('route_label', '')}",
                    f"route_score: {route.get('route_score', 0.0)}",
                    f"support_case_count: {route.get('support_case_count', 0)}",
                    f"success_ratio: {route.get('success_ratio', 0.0)}",
                    f"rationale: {route.get('rationale', '')}",
                ]
            )
        )

    return (
        "You are writing a Stage 4 prediction explanation for an LDH intercalation assistant.\n"
        "Use only the provided structured evidence.\n"
        "Do not invent chemistry beyond the retrieved precedents.\n"
        "Answer in English.\n"
        "Write like a careful technical researcher, not like a chatbot list.\n"
        "Be explicit about what is direct support and what is cross-system extrapolation.\n"
        "The goal is to make the reasoning chain believable and easy to audit.\n"
        "Use this exact structure:\n"
        "Recommendation Summary:\n"
        "1. One short paragraph giving the final judgement in plain language.\n"
        "2. Why this is plausible:\n"
        "- 2 to 3 bullets explaining the logic behind the prediction.\n"
        "3. What is direct evidence vs indirect evidence:\n"
        "- 1 bullet for direct host support if available.\n"
        "- 1 bullet for indirect support from related hosts or related guests.\n"
        "4. Main uncertainty:\n"
        "- 1 bullet explaining exactly what is missing.\n"
        "5. Suggested first route:\n"
        "- 1 bullet naming the route and why it is the best first experiment.\n"
        "6. Suggested validation:\n"
        "- 1 bullet naming the minimum experiments needed to confirm success.\n"
        "- End with a Sources line listing exact record IDs used\n"
        "Rules:\n"
        "- Mention host system and guest identity.\n"
        "- Mention whether the result is likely, uncertain, or unlikely, and briefly justify that level.\n"
        "- Mention the top route choice only if route_rankings is not empty.\n"
        "- If evidence comes mainly from deferred precedents, say so.\n\n"
        "Query:\n"
        + json.dumps(query, ensure_ascii=False, indent=2)
        + "\n\nFeasibility block:\n"
        + json.dumps(
            {
                "feasibility_score": result.get("feasibility_score"),
                "feasibility_label": result.get("feasibility_label"),
                "feasibility_confidence": result.get("feasibility_confidence"),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n\nSimilar precedents:\n"
        + "\n\n".join(similar_case_blocks)
        + "\n\nRoute rankings:\n"
        + "\n\n".join(route_blocks)
    )


def build_fallback_explanation(result: Dict[str, Any]) -> str:
    query = result.get("query", {})
    similar_cases = result.get("similar_cases", [])
    route_rankings = result.get("route_rankings", [])
    host = query.get("host_composition_normalized", "")
    guest = query.get("guest_name_normalized", "")
    feasibility_label = result.get("feasibility_label", "uncertain")
    feasibility_score = result.get("feasibility_score", 0.0)
    feasibility_confidence = result.get("feasibility_confidence", 0.0)

    lines = ["Recommendation Summary:"]
    lines.append(
        f"For {guest} in {host}, the current Stage 4 engine judges intercalation as {feasibility_label} "
        f"(score={feasibility_score:.3f}, confidence={feasibility_confidence:.3f}). "
        f"This is not a direct literature proof for the exact pair; it is a prediction based on descriptor similarity and precedent transfer."
    )
    lines.append("")
    lines.append("Why this is plausible:")

    for case in similar_cases[:3]:
        metadata = case.get("metadata", {})
        lines.append(
            f"- Similar precedent {case.get('record_id', '')} shows {metadata.get('guest_name_normalized', '')} in "
            f"{metadata.get('host_composition_normalized', '')} with route {metadata.get('route_label_raw', '')}; "
            f"the evidence strength is {metadata.get('evidence_strength', '')} and the reported outcome is "
            f"{metadata.get('intercalation_outcome_label', '')}."
        )

    lines.append("")
    lines.append("What is direct evidence vs indirect evidence:")
    direct_cases = [case for case in similar_cases if case.get("metadata", {}).get("host_composition_normalized", "") == host]
    if direct_cases:
        direct = direct_cases[0]
        md = direct.get("metadata", {})
        lines.append(
            f"- Direct host support: {host} itself appears in precedent {direct.get('record_id', '')}, where "
            f"{md.get('guest_name_normalized', '')} was associated with a {md.get('intercalation_outcome_label', '')} outcome "
            f"using {md.get('route_label_raw', '')}."
        )
    else:
        lines.append(f"- Direct host support: no exact precedent for {host} is present in the retrieved set.")

    indirect_cases = [case for case in similar_cases if case not in direct_cases]
    if indirect_cases:
        indirect = indirect_cases[0]
        md = indirect.get("metadata", {})
        lines.append(
            f"- Indirect support: related Al-LDH precedent {indirect.get('record_id', '')} links "
            f"{md.get('guest_name_normalized', '')} with {md.get('host_composition_normalized', '')}, "
            f"which is why the model does not treat this query as a completely novel chemistry space."
        )

    lines.append("")
    lines.append("Main uncertainty:")
    lines.append(
        f"- The missing piece is a direct literature precedent for {guest} in {host}, so the current answer depends on transfer from related guests and related LDH hosts rather than exact proof."
    )

    lines.append("")
    lines.append("Suggested first route:")
    if route_rankings:
        top_route = route_rankings[0]
        lines.append(
            f"- Start with {top_route.get('route_label', '')} because it has the strongest support across the nearest successful precedents "
            f"(support cases={top_route.get('support_case_count', 0)}, success ratio={top_route.get('success_ratio', 0.0):.2f})."
        )
    else:
        lines.append("- No route can be prioritized confidently because the current precedent set does not separate route success clearly enough.")

    lines.append("")
    lines.append("Suggested validation:")
    lines.append(
        "- Confirm the first experiment with XRD basal-spacing change plus FTIR band shifts, and add elemental analysis or loading data if the first-pass evidence is ambiguous."
    )

    sources = ", ".join(case.get("record_id", "") for case in similar_cases[:5]) or "none"
    lines.append("")
    lines.append(f"Sources: {sources}")
    return "\n".join(lines)


def explanation_has_required_structure(text: str) -> bool:
    required_markers = [
        "Recommendation Summary:",
        "Why this is plausible:",
        "What is direct evidence vs indirect evidence:",
        "Main uncertainty:",
        "Suggested first route:",
        "Suggested validation:",
        "Sources:",
    ]
    lowered = text.lower()
    return all(marker.lower() in lowered for marker in required_markers)


def build_structured_explanation(result: Dict[str, Any]) -> str:
    query = result.get("query", {})
    similar_cases = result.get("similar_cases", [])
    route_rankings = result.get("route_rankings", [])
    host = str(query.get("host_composition_normalized", "") or "")
    guest = str(query.get("guest_name_normalized", "") or "")
    feasibility_label = str(result.get("feasibility_label", "uncertain") or "uncertain")
    feasibility_score = float(result.get("feasibility_score", 0.0) or 0.0)
    confidence = float(result.get("feasibility_confidence", 0.0) or 0.0)

    direct_cases = [case for case in similar_cases if str(case.get("metadata", {}).get("host_composition_normalized", "") or "") == host]
    indirect_cases = [case for case in similar_cases if case not in direct_cases]

    lines = ["Recommendation Summary:"]
    lines.append(
        f"For the specific query of {guest} in {host}, the current Stage 4 engine judges intercalation to be {feasibility_label} "
        f"(score={feasibility_score:.2f}, confidence={confidence:.2f}). "
        f"This should be read as a prediction supported by similar successful precedents, not as direct proof for the exact host-guest pair."
    )
    lines.append("")
    lines.append("Why this is plausible:")
    if direct_cases:
        case = direct_cases[0]
        md = case.get("metadata", {})
        lines.append(
            f"- The strongest support comes from the same host family: {host} already appears in precedent {case.get('record_id', '')}, "
            f"where {md.get('guest_name_normalized', '')} was associated with a {md.get('intercalation_outcome_label', '')} outcome using "
            f"{md.get('route_label_raw', '')}."
        )
    if indirect_cases:
        case = indirect_cases[0]
        md = case.get("metadata", {})
        lines.append(
            f"- The model also sees related support from other Al-containing LDH hosts. In precedent {case.get('record_id', '')}, "
            f"{md.get('guest_name_normalized', '')} was linked to {md.get('host_composition_normalized', '')}, which reduces the novelty of the current query."
        )
    if len(indirect_cases) > 1:
        case = indirect_cases[1]
        md = case.get("metadata", {})
        lines.append(
            f"- Additional support comes from broader organic-anion intercalation behavior: precedent {case.get('record_id', '')} connects "
            f"{md.get('guest_name_normalized', '')} with {md.get('host_composition_normalized', '')}, indicating that comparable guests can be accommodated in related LDH frameworks."
        )

    lines.append("")
    lines.append("What is direct evidence vs indirect evidence:")
    if direct_cases:
        case = direct_cases[0]
        md = case.get("metadata", {})
        lines.append(
            f"- Direct support: {host} itself is present in the retrieved evidence, but with {md.get('guest_name_normalized', '')} rather than {guest}. "
            f"So the host compatibility signal is direct, while the exact guest match is not."
        )
    else:
        lines.append(f"- Direct support: no exact precedent for {host} is present in the retrieved set.")
    if indirect_cases:
        case = indirect_cases[0]
        md = case.get("metadata", {})
        lines.append(
            f"- Indirect support: the rest of the evidence comes from related LDH hosts such as {md.get('host_composition_normalized', '')}, "
            f"which means part of the argument is an extrapolation across host composition rather than exact literature repetition."
        )
    else:
        lines.append("- Indirect support: there are no meaningful related-host precedents, so the prediction is weak.")

    lines.append("")
    lines.append("Main uncertainty:")
    lines.append(
        f"- The missing link is a direct literature case for {guest} specifically in {host}. "
        f"That means the prediction depends on transfer from similar guests and related LDH hosts, so the conclusion is useful for prioritization but not yet experimentally verified."
    )

    lines.append("")
    lines.append("Suggested first route:")
    if route_rankings:
        top_route = route_rankings[0]
        lines.append(
            f"- Start with {top_route.get('route_label', '')}. It is ranked first because it has the strongest support across the nearest successful precedents "
            f"(support cases={top_route.get('support_case_count', 0)}, success ratio={float(top_route.get('success_ratio', 0.0) or 0.0):.2f}), "
            f"and it is also consistent with the direct host support when {host} appears in the literature."
        )
        template_case = None
        top_route_label = _clean(top_route.get("route_label", "")).lower()
        for case in direct_cases + indirect_cases:
            md = case.get("metadata", {}) or {}
            route_raw = _clean(md.get("route_label_raw", "")).lower()
            if top_route_label and top_route_label.split("_")[0] in route_raw:
                template_case = case
                break
        if template_case is None and (direct_cases or indirect_cases):
            template_case = (direct_cases or indirect_cases)[0]

        if template_case is not None:
            md = template_case.get("metadata", {}) or {}
            template_bits: List[str] = []
            synthesis_method = _clean(md.get("stage2_synthesis_method", ""))
            if synthesis_method:
                template_bits.append(f"start from a route analogous to `{synthesis_method}`")
            host_anion = _clean(md.get("host_initial_interlayer_anion", ""))
            if host_anion:
                template_bits.append(f"use a host with initial interlayer anion `{host_anion}`")
            solvent = _clean(md.get("condition_solvent", ""))
            if solvent:
                template_bits.append(f"solvent/media `{solvent}`")
            pH_text = _clean(md.get("condition_pH_text", ""))
            if pH_text:
                template_bits.append(f"target pH around `{pH_text}`")
            temperature_text = _clean(md.get("condition_temperature_text", ""))
            if temperature_text:
                template_bits.append(f"temperature around `{temperature_text}`")
            time_text = _clean(md.get("condition_time_text", ""))
            if time_text:
                template_bits.append(f"contact/aging time around `{time_text}`")
            post_treatment = _clean(md.get("condition_post_treatment", ""))
            if post_treatment:
                template_bits.append(f"post-treatment `{post_treatment}`")

            if template_bits:
                lines.append(
                    "- First-pass route template: "
                    + "; ".join(template_bits)
                    + f". This template is adapted from precedent {template_case.get('record_id', '')}, so it should be treated as a starting experiment rather than an optimized recipe."
                )
    else:
        lines.append("- No route can be prioritized confidently from the current precedent set.")

    lines.append("")
    lines.append("Suggested validation:")
    validation_methods = ["XRD basal-spacing change"]
    query_guest = result.get("query", {}) or {}
    guest_name_lower = _clean(query_guest.get("guest_name_normalized", "")).lower()
    if any(token in guest_name_lower for token in ("carboxylate", "acid", "benzoate", "terephthalate", "acetate")):
        validation_methods.append("FTIR shifts from carboxylate/carboxylic bands")
    elif any(token in guest_name_lower for token in ("sulfonate", "sulfate")):
        validation_methods.append("FTIR shifts from sulfonate/sulfate bands")
    elif any(token in guest_name_lower for token in ("phosphate", "phosphonate")):
        validation_methods.append("FTIR shifts from phosphate/phosphonate bands")
    else:
        validation_methods.append("guest-specific FTIR or spectroscopy changes")
    lines.append(
        f"- For a first-pass experiment, confirm intercalation with {' plus '.join(validation_methods)}. "
        "If those are promising, add loading analysis and morphology checks to separate true intercalation from surface adsorption."
    )

    sources = ", ".join(case.get("record_id", "") for case in similar_cases[:5]) or "none"
    lines.append("")
    lines.append(f"Sources: {sources}")
    return "\n".join(lines)


def generate_explanation(result: Dict[str, Any], model_override: str = "") -> Dict[str, Any]:
    route = get_route("stage4_recommendation_generation", model_override=model_override or None)
    deterministic = build_structured_explanation(result)
    try:
        explanation = deterministic
        status = "deterministic_structured"
    except Exception as exc:
        explanation = deterministic
        status = f"fallback:{exc}"
    return {
        "recommendation_text": explanation,
        "recommendation_status": status,
        "model_route": {
            "task_name": route.task_name,
            "model": route.model,
            "base_url": route.base_url,
            "timeout_seconds": route.timeout_seconds,
            "temperature": route.temperature,
            "num_predict": route.num_predict,
        },
    }


def build_engine_result(route_result: Dict[str, Any], explanation_block: Dict[str, Any]) -> Dict[str, Any]:
    return {**route_result, **explanation_block}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a Stage 4 end-to-end recommendation result with LLM-formatted explanation.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST_PATH, help="Path to precedent index manifest JSON.")
    parser.add_argument("--primary-index", default=DEFAULT_PRIMARY_INDEX_PATH, help="Path to primary precedent index JSON.")
    parser.add_argument("--secondary-index", default=DEFAULT_SECONDARY_INDEX_PATH, help="Path to secondary precedent index JSON.")
    parser.add_argument("--query-source", default=DEFAULT_QUERY_SOURCE_PATH, help="Source JSONL path when using --query-record-id.")
    parser.add_argument("--query-record-id", default="", help="Existing Stage 4 record ID to use as recommendation query.")
    parser.add_argument("--query-json", default="", help="Path to a JSON file containing a record-like query payload.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of similar cases to use.")
    parser.add_argument("--model", default="", help="Optional model override for recommendation explanation generation.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="Output JSON path for recommendation result.")
    args = parser.parse_args()

    manifest = load_json(Path(args.manifest))
    feature_names = manifest.get("feature_names", [])
    primary_index = load_json(Path(args.primary_index))
    secondary_index = load_json(Path(args.secondary_index))
    query_record = load_query_record(args)

    similar_cases = retrieve_similar_cases(
        query_record=query_record,
        feature_names=feature_names,
        primary_entries=primary_index.get("entries", []),
        secondary_entries=secondary_index.get("entries", []),
        top_k=args.top_k,
    )
    feasibility_result = build_feasibility_result(query_record, similar_cases)
    route_result = build_route_result(feasibility_result)
    explanation_block = generate_explanation(route_result, model_override=args.model)
    final_result = build_engine_result(route_result, explanation_block)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(final_result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "output": args.output,
                "feasibility_label": final_result.get("feasibility_label", ""),
                "route_top_choice": final_result.get("route_top_choice", ""),
                "recommendation_status": final_result.get("recommendation_status", ""),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
