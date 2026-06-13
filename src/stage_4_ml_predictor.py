from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from src.stage_4_precedent_index import build_feature_schema, build_feature_vector, load_jsonl
    from src.stage_4_route_ranker import normalize_route_label
except ModuleNotFoundError:
    from stage_4_precedent_index import build_feature_schema, build_feature_vector, load_jsonl
    from stage_4_route_ranker import normalize_route_label


DEFAULT_TRAINING_PATH = "outputs/stage_4/stage_4_host_featured_records.jsonl"


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def map_feasibility_label(score: float) -> str:
    if score >= 0.68:
        return "likely"
    if score >= 0.42:
        return "uncertain"
    return "unlikely"


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def is_training_candidate(record: Dict[str, Any]) -> bool:
    return (
        bool(record.get("descriptor_vector_ready"))
        and bool(record.get("host_feature_vector_ready"))
        and clean_text(record.get("guest_project_fit", "")) == "target_organic_guest"
        and clean_text(record.get("stage4_placement_layer", "")) != "context_only"
    )


def score_target(record: Dict[str, Any]) -> float:
    raw = record.get("intercalation_success_score")
    if raw is None or raw == "":
        outcome = clean_text(record.get("intercalation_outcome_label", "")).lower()
        if outcome == "success":
            return 0.85
        if outcome == "uncertain":
            return 0.5
        if outcome == "failure_reported":
            return 0.1
        return 0.2
    try:
        return clamp(float(raw))
    except (TypeError, ValueError):
        return 0.2


def route_target(record: Dict[str, Any]) -> str:
    normalized = normalize_route_label(record)
    if normalized in {"", "unspecified", "not specified"}:
        return ""
    return normalized


def build_training_rows(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [record for record in records if is_training_candidate(record)]


def build_feature_matrix(records: Sequence[Dict[str, Any]], feature_names: Sequence[str]) -> np.ndarray:
    rows = [build_feature_vector(record, feature_names) for record in records]
    return np.asarray(rows, dtype="float64")


def build_neighbor_summary(
    query_record: Dict[str, Any],
    training_records: Sequence[Dict[str, Any]],
    feature_names: Sequence[str],
    k: int = 5,
) -> Dict[str, Any]:
    x_train = build_feature_matrix(training_records, feature_names)
    x_query = np.asarray([build_feature_vector(query_record, feature_names)], dtype="float64")
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_query_scaled = scaler.transform(x_query)

    neighbor_k = min(k, len(training_records))
    nn = NearestNeighbors(n_neighbors=neighbor_k, metric="euclidean")
    nn.fit(x_train_scaled)
    distances, indices = nn.kneighbors(x_query_scaled)

    neighbor_rows: List[Dict[str, Any]] = []
    neighbor_source_records: List[Dict[str, Any]] = []
    for distance, index in zip(distances[0], indices[0]):
        record = training_records[int(index)]
        neighbor_source_records.append(record)
        similarity = 1.0 / (1.0 + float(distance))
        neighbor_rows.append(
            {
                "record_id": clean_text(record.get("record_id", "")),
                "paper_id": clean_text(record.get("paper_id", "")),
                "paper_title": clean_text(record.get("paper_title", "")),
                "host_composition_normalized": clean_text(record.get("host_composition_normalized", "")),
                "guest_name_normalized": clean_text(record.get("guest_name_normalized", "")),
                "route_label_raw": clean_text(record.get("route_label_raw", "")),
                "intercalation_outcome_label": clean_text(record.get("intercalation_outcome_label", "")),
                "evidence_strength": clean_text(record.get("evidence_strength", "")),
                "distance": round(float(distance), 6),
                "similarity": round(similarity, 6),
            }
        )

    train_neighbor_distances = nn.kneighbors(x_train_scaled, return_distance=True)[0][:, 1:] if len(training_records) > 1 else np.array([[0.0]])
    baseline_mean = float(np.mean(train_neighbor_distances)) if train_neighbor_distances.size else 0.0
    baseline_std = float(np.std(train_neighbor_distances)) if train_neighbor_distances.size else 0.0
    query_mean = float(np.mean(distances[0])) if len(distances[0]) else 0.0
    novelty_ratio = query_mean / baseline_mean if baseline_mean > 1e-9 else 1.0
    novelty_score = clamp(1.0 / (1.0 + max(0.0, novelty_ratio - 1.0)))
    out_of_distribution = bool(query_mean > baseline_mean + 1.5 * baseline_std) if len(training_records) > 3 else False

    return {
        "neighbors": neighbor_rows,
        "neighbor_source_records": neighbor_source_records,
        "query_mean_distance": round(query_mean, 6),
        "baseline_mean_distance": round(baseline_mean, 6),
        "baseline_std_distance": round(baseline_std, 6),
        "novelty_score": round(novelty_score, 6),
        "out_of_distribution": out_of_distribution,
    }


def fit_feasibility_model(
    training_records: Sequence[Dict[str, Any]],
    feature_names: Sequence[str],
) -> Pipeline:
    x_train = build_feature_matrix(training_records, feature_names)
    y_train = np.asarray([score_target(record) for record in training_records], dtype="float64")
    n_neighbors = min(5, len(training_records))
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("knn", KNeighborsRegressor(n_neighbors=n_neighbors, weights="distance")),
        ]
    )
    model.fit(x_train, y_train)
    return model


def fit_route_model(
    training_records: Sequence[Dict[str, Any]],
    feature_names: Sequence[str],
) -> tuple[Pipeline | None, List[str]]:
    route_rows = [
        record
        for record in training_records
        if clean_text(record.get("intercalation_outcome_label", "")).lower() == "success" and route_target(record)
    ]
    labels = sorted({route_target(record) for record in route_rows})
    if len(route_rows) < 3 or len(labels) < 2:
        return None, labels

    x_train = build_feature_matrix(route_rows, feature_names)
    y_train = np.asarray([route_target(record) for record in route_rows], dtype=object)
    n_neighbors = min(5, len(route_rows))
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=n_neighbors, weights="distance")),
        ]
    )
    model.fit(x_train, y_train)
    return model, labels


def predict_ml(
    query_record: Dict[str, Any],
    training_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    if len(training_records) < 5:
        raise ValueError("Not enough Stage 4 training rows to build the lightweight ML predictor.")

    feature_names = build_feature_schema(training_records)
    query_vector = np.asarray([build_feature_vector(query_record, feature_names)], dtype="float64")
    neighbor_summary = build_neighbor_summary(query_record, training_records, feature_names)

    feasibility_model = fit_feasibility_model(training_records, feature_names)
    feasibility_score = clamp(float(feasibility_model.predict(query_vector)[0]))

    neighbor_scores = [score_target(record) for record in neighbor_summary["neighbor_source_records"]]
    if neighbor_scores:
        spread = float(np.std(np.asarray(neighbor_scores, dtype="float64")))
        consensus = clamp(1.0 - spread)
    else:
        consensus = 0.35

    confidence = clamp(0.55 * neighbor_summary["novelty_score"] + 0.45 * consensus)
    if neighbor_summary["out_of_distribution"]:
        confidence = clamp(confidence - 0.18)

    route_model, route_labels = fit_route_model(training_records, feature_names)
    route_rankings: List[Dict[str, Any]] = []
    route_top_choice = ""
    route_confidence = 0.0
    if route_model is not None:
        probabilities = route_model.predict_proba(query_vector)[0]
        classes = route_model.named_steps["knn"].classes_
        ranked = sorted(zip(classes, probabilities), key=lambda item: item[1], reverse=True)
        route_rankings = [
            {
                "route_label": str(label),
                "model_probability": round(float(probability), 6),
            }
            for label, probability in ranked
        ]
        if route_rankings:
            route_top_choice = route_rankings[0]["route_label"]
            route_confidence = route_rankings[0]["model_probability"]
            if neighbor_summary["out_of_distribution"]:
                route_confidence = clamp(route_confidence - 0.15)
    elif route_labels:
        route_top_choice = route_labels[0]
        route_confidence = 0.35
        route_rankings = [{"route_label": route_labels[0], "model_probability": 0.35}]

    return {
        "training_row_count": len(training_records),
        "feature_count": len(feature_names),
        "feasibility_score_ml": round(feasibility_score, 6),
        "feasibility_label_ml": map_feasibility_label(feasibility_score),
        "feasibility_confidence_ml": round(confidence, 6),
        "route_top_choice_ml": route_top_choice,
        "route_confidence_ml": round(route_confidence, 6),
        "route_rankings_ml": route_rankings,
        "novelty_score_ml": neighbor_summary["novelty_score"],
        "out_of_distribution_ml": neighbor_summary["out_of_distribution"],
        "neighbor_cases_ml": neighbor_summary["neighbors"],
        "distance_diagnostics_ml": {
            "query_mean_distance": neighbor_summary["query_mean_distance"],
            "baseline_mean_distance": neighbor_summary["baseline_mean_distance"],
            "baseline_std_distance": neighbor_summary["baseline_std_distance"],
        },
    }


def load_training_records(training_path: str = DEFAULT_TRAINING_PATH) -> List[Dict[str, Any]]:
    all_records = load_jsonl(Path(training_path))
    return build_training_rows(all_records)


def build_prediction(
    query_record: Dict[str, Any],
    training_path: str = DEFAULT_TRAINING_PATH,
) -> Dict[str, Any]:
    training_records = load_training_records(training_path)
    return predict_ml(query_record=query_record, training_records=training_records)


def build_stage4_result_from_ml(
    query_record: Dict[str, Any],
    ml_prediction: Dict[str, Any],
    similar_cases: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    route_rankings = [
        {
            "route_label": row.get("route_label", ""),
            "route_score": row.get("model_probability", 0.0),
            "support_case_count": len(similar_cases),
            "success_case_count": sum(
                1
                for case in similar_cases
                if clean_text(case.get("metadata", {}).get("intercalation_outcome_label", "")).lower() == "success"
            ),
            "success_ratio": round(
                (
                    sum(
                        1
                        for case in similar_cases
                        if clean_text(case.get("metadata", {}).get("intercalation_outcome_label", "")).lower() == "success"
                    )
                    / len(similar_cases)
                )
                if similar_cases
                else 0.0,
                6,
            ),
            "supporting_case_ids": [clean_text(case.get("record_id", "")) for case in similar_cases[:5]],
            "rationale": "descriptor-based route ranking supported by nearest precedent neighbors",
        }
        for row in ml_prediction.get("route_rankings_ml", [])
    ]

    return {
        "query": {
            "record_id": clean_text(query_record.get("record_id", "")),
            "host_composition_normalized": clean_text(query_record.get("host_composition_normalized", "")),
            "host_metal_pair_key": clean_text(query_record.get("host_metal_pair_key", "")),
            "guest_label_raw": clean_text(query_record.get("guest_label_raw", "")),
            "guest_name_normalized": clean_text(query_record.get("guest_name_normalized", "")),
            "route_label_raw": clean_text(query_record.get("route_label_raw", "")),
            "stage4_placement_layer": clean_text(query_record.get("stage4_placement_layer", "")),
        },
        "similar_case_count": len(similar_cases),
        "similar_cases": list(similar_cases),
        "feasibility_score": ml_prediction.get("feasibility_score_ml", 0.0),
        "feasibility_label": ml_prediction.get("feasibility_label_ml", "uncertain"),
        "feasibility_confidence": ml_prediction.get("feasibility_confidence_ml", 0.0),
        "route_rankings": route_rankings,
        "route_top_choice": ml_prediction.get("route_top_choice_ml", ""),
        "route_confidence": ml_prediction.get("route_confidence_ml", 0.0),
        "diagnostics": {
            "prediction_mode": "descriptor_based_ml",
            "training_row_count": ml_prediction.get("training_row_count", 0),
            "feature_count": ml_prediction.get("feature_count", 0),
            "novelty_score_ml": ml_prediction.get("novelty_score_ml", 0.0),
            "out_of_distribution_ml": ml_prediction.get("out_of_distribution_ml", False),
            "neighbor_cases_ml": ml_prediction.get("neighbor_cases_ml", []),
            "distance_diagnostics_ml": ml_prediction.get("distance_diagnostics_ml", {}),
        },
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run the lightweight Stage 4 descriptor-based ML predictor.")
    parser.add_argument("--query-json", required=True, help="Path to a JSON file containing the query record.")
    parser.add_argument("--training-jsonl", default=DEFAULT_TRAINING_PATH, help="Path to Stage 4 training rows JSONL.")
    args = parser.parse_args()

    query_record = json.loads(Path(args.query_json).read_text(encoding="utf-8"))
    result = build_prediction(query_record=query_record, training_path=args.training_jsonl)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
