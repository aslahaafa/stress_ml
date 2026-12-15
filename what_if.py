"""What-If lifestyle simulation and model-driven improvement recommendations."""

from collections.abc import Mapping

try:
    from .digital_twin import (
        load_model,
        normalize_feature_name,
        predict_stress,
        validate_user_data,
    )
except ImportError:
    from digital_twin import (
        load_model,
        normalize_feature_name,
        predict_stress,
        validate_user_data,
    )


def _normalize_changes(changes, valid_features):
    """Validate and normalize feature changes for What-If simulation."""
    if not isinstance(changes, Mapping):
        raise TypeError("changes must be a dictionary of feature overrides.")

    normalized = {}
    for key, val in changes.items():
        canonical = normalize_feature_name(key)
        if canonical is None or canonical not in valid_features:
            raise ValueError(
                f"Unknown feature in changes: {key!r}. Valid features: {list(valid_features)}"
            )
        if val is None:
            raise ValueError(f"Change value for '{canonical}' cannot be None.")
        if (isinstance(key, str) and key.strip() == canonical) or canonical not in normalized:
            normalized[canonical] = val

    return normalized


def what_if_simulation(user_data, changes, verbose=True):
    """Simulate lifestyle/work changes and compare predicted stress before and after."""
    _, features = load_model()
    clean_user = validate_user_data(user_data, features=features)
    normalized_changes = _normalize_changes(changes, features)

    before = predict_stress(clean_user)

    candidate_data = clean_user.copy()
    candidate_data.update(normalized_changes)
    modified_data = validate_user_data(candidate_data, features=features)

    after = predict_stress(modified_data)

    prediction_changed = before["predicted_stress_level"] != after["predicted_stress_level"]
    risk_score_delta = round(after["risk_score"] - before["risk_score"], 2)

    applied_changes = {
        feat: {
            "from": clean_user[feat],
            "to": modified_data[feat],
            "delta": round(float(modified_data[feat]) - float(clean_user[feat]), 4),
        }
        for feat in normalized_changes
    }

    if prediction_changed:
        summary = (
            f"Stress prediction changed from {before['predicted_stress_level']} "
            f"to {after['predicted_stress_level']} "
            f"(risk score delta: {risk_score_delta:+.2f})."
        )
    elif risk_score_delta < 0:
        summary = (
            f"Stress level remained {after['predicted_stress_level']}, "
            f"with estimated risk score improved by {abs(risk_score_delta):.2f} points "
            f"({before['risk_score']} -> {after['risk_score']})."
        )
    elif risk_score_delta > 0:
        summary = (
            f"Stress level remained {after['predicted_stress_level']}, "
            f"with estimated risk score increased by {risk_score_delta:.2f} points "
            f"({before['risk_score']} -> {after['risk_score']})."
        )
    else:
        summary = f"Stress prediction remained {after['predicted_stress_level']} with no risk shift."

    if verbose:
        print("\n========== WHAT-IF SIMULATION ==========")
        print("\nBEFORE CHANGES")
        print("Stress Level:", before["predicted_stress_level"])
        print("Confidence:", before["confidence"], "%")
        print("Risk Score:", before["risk_score"], "/ 100")

        print("\nAFTER CHANGES")
        print("Stress Level:", after["predicted_stress_level"])
        print("Confidence:", after["confidence"], "%")
        print("Risk Score:", after["risk_score"], "/ 100")
        print("\n" + summary)
        print("\n========================================")

    return {
        "before": before,
        "after": after,
        "modified_data": modified_data,
        "prediction_changed": prediction_changed,
        "risk_score_delta": risk_score_delta,
        "applied_changes": applied_changes,
        "summary": summary,
    }


def recommend_what_if_improvements(user_data, max_recommendations=4):
    """Evaluate single-factor improvements on StressInput features using the trained model."""
    _, features = load_model()
    clean_user = validate_user_data(user_data, features=features)
    baseline = predict_stress(clean_user)

    candidates = []
    if clean_user["sleep_hours"] < 8.0:
        candidates.append(("sleep_hours", 8.0))
    if clean_user["working_hours"] > 7.0:
        candidates.append(("working_hours", max(6.0, clean_user["working_hours"] - 2.5)))
    if clean_user["night_shifts"] > 0:
        candidates.append(("night_shifts", max(0, clean_user["night_shifts"] - 2)))
    if clean_user["workload"] > 4.0:
        candidates.append(("workload", max(3.0, clean_user["workload"] - 3.0)))
    if clean_user["rest_days"] < 3:
        candidates.append(("rest_days", min(4, clean_user["rest_days"] + 2)))
    if clean_user["fatigue"] > 3.5:
        candidates.append(("fatigue", max(2.0, clean_user["fatigue"] - 3.5)))
    if clean_user["self_reported_stress"] > 3.5:
        candidates.append(("self_reported_stress", max(2.0, clean_user["self_reported_stress"] - 3.5)))

    single_results = []
    for feat, target_val in candidates:
        sim = what_if_simulation(clean_user, {feat: target_val}, verbose=False)
        reduction = round(baseline["risk_score"] - sim["after"]["risk_score"], 2)
        if reduction > 0:
            single_results.append(
                {
                    "feature": feat,
                    "current_value": clean_user[feat],
                    "recommended_value": target_val,
                    "risk_reduction": reduction,
                    "resulting_stress_level": sim["after"]["predicted_stress_level"],
                    "resulting_risk_score": sim["after"]["risk_score"],
                }
            )

    single_results.sort(key=lambda item: item["risk_reduction"], reverse=True)
    top_recs = single_results[:max_recommendations]

    combined_changes = {rec["feature"]: rec["recommended_value"] for rec in top_recs}
    combined_simulation = (
        what_if_simulation(clean_user, combined_changes, verbose=False)
        if combined_changes
        else None
    )

    return {
        "baseline": baseline,
        "recommendations": top_recs,
        "combined_simulation": combined_simulation,
    }


if __name__ == "__main__":
    sample_user = {
        "working_hours": 12.0,
        "night_shifts": 4,
        "sleep_hours": 4.5,
        "workload": 9.0,
        "rest_days": 0,
        "fatigue": 8.5,
        "self_reported_stress": 9.0,
    }

    sample_changes = {
        "working_hours": 7.0,
        "night_shifts": 0,
        "sleep_hours": 8.5,
        "workload": 3.0,
        "rest_days": 3,
        "fatigue": 2.5,
        "self_reported_stress": 2.5,
    }

    what_if_simulation(sample_user, sample_changes)
