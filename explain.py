"""Global and per-prediction explainability for the Random Forest stress model."""

import numpy as np
import pandas as pd

try:
    from .digital_twin import (
        MODEL_PATH,
        RISK_CLASS_WEIGHTS,
        load_model_bundle,
        predict_stress,
        validate_user_data,
    )
except ImportError:
    from digital_twin import (
        MODEL_PATH,
        RISK_CLASS_WEIGHTS,
        load_model_bundle,
        predict_stress,
        validate_user_data,
    )


def get_global_feature_importance():
    """Return sorted global Random Forest feature importance as JSON-serializable records."""
    saved_data = load_model_bundle(MODEL_PATH)
    model = saved_data["model"]
    features = saved_data["features"]

    if not hasattr(model, "feature_importances_"):
        raise AttributeError("Loaded model does not expose feature_importances_.")

    importance = model.feature_importances_
    records = [
        {
            "feature": str(feat),
            "importance": round(float(imp), 6),
            "importance_pct": round(float(imp) * 100.0, 2),
        }
        for feat, imp in zip(features, importance)
    ]
    records.sort(key=lambda item: item["importance"], reverse=True)
    return records


def _compute_tree_path_contributions(model, features, clean_data):
    """Compute exact additive per-feature class and risk-score contributions across trees."""
    x = np.array([[clean_data[feat] for feat in features]], dtype=float)
    n_trees = len(model.estimators_)
    n_classes = len(model.classes_)

    class_contribs = np.zeros((len(features), n_classes), dtype=float)
    base_probs = np.zeros(n_classes, dtype=float)

    for estimator in model.estimators_:
        tree = estimator.tree_
        base_probs += tree.value[0, 0]
        path = estimator.decision_path(x).indices
        for idx in range(len(path) - 1):
            parent = path[idx]
            child = path[idx + 1]
            feat_idx = int(tree.feature[parent])
            if feat_idx >= 0:
                class_contribs[feat_idx] += tree.value[child, 0] - tree.value[parent, 0]

    class_contribs /= n_trees
    base_probs /= n_trees

    risk_weights = np.array(
        [RISK_CLASS_WEIGHTS.get(str(cls), 50.0) for cls in model.classes_],
        dtype=float,
    )
    risk_contribs = class_contribs @ risk_weights
    base_risk = float(base_probs @ risk_weights)

    return base_risk, risk_contribs, class_contribs


def explain_prediction(user_data, verbose=False):
    """Explain an individual stress prediction using exact Random Forest tree-path contributions."""
    saved_data = load_model_bundle(MODEL_PATH)
    model = saved_data["model"]
    features = saved_data["features"]
    feature_stats = saved_data.get("feature_stats", {})

    clean_data = validate_user_data(user_data, features=features)
    prediction = predict_stress(clean_data)
    global_importance = get_global_feature_importance()
    global_pct_map = {item["feature"]: item["importance_pct"] for item in global_importance}

    base_risk, risk_contribs, _ = _compute_tree_path_contributions(
        model, features, clean_data
    )

    contributions = []
    for idx, feat in enumerate(features):
        delta_risk = round(float(risk_contribs[idx]), 2)
        if delta_risk > 0.25:
            direction = "increases_stress"
        elif delta_risk < -0.25:
            direction = "reduces_stress"
        else:
            direction = "neutral"

        dataset_mean = (
            feature_stats[feat]["mean"]
            if isinstance(feature_stats.get(feat), dict) and "mean" in feature_stats[feat]
            else None
        )

        contributions.append(
            {
                "feature": feat,
                "value": clean_data[feat],
                "dataset_mean": dataset_mean,
                "risk_contribution": delta_risk,
                "direction": direction,
                "global_importance_pct": global_pct_map.get(feat, 0.0),
            }
        )

    contributions.sort(key=lambda item: abs(item["risk_contribution"]), reverse=True)

    stress_drivers = [c for c in contributions if c["risk_contribution"] > 0]
    protective_factors = [c for c in contributions if c["risk_contribution"] < 0]

    if verbose:
        print("\n===== INDIVIDUAL STRESS EXPLANATION =====")
        print(
            f"Prediction: {prediction['predicted_stress_level']} "
            f"(Confidence: {prediction['confidence']}%, Risk Score: {prediction['risk_score']}/100)"
        )
        print(f"Model Base Risk: {round(base_risk, 2)}/100")
        for item in contributions:
            sign = "+" if item["risk_contribution"] >= 0 else ""
            print(
                f"  {item['feature']}={item['value']} -> {sign}{item['risk_contribution']} pts "
                f"({item['direction']})"
            )

    return {
        "prediction": prediction,
        "base_risk_score": round(base_risk, 2),
        "top_drivers": stress_drivers[:3],
        "protective_factors": protective_factors[:3],
        "contributions": contributions,
        "global_importance": global_importance,
    }


def explain_stress(user_data=None, verbose=True):
    """Explain global model importance (DataFrame) or a specific user's prediction (dict)."""
    if user_data is not None:
        return explain_prediction(user_data, verbose=verbose)

    records = get_global_feature_importance()
    results = pd.DataFrame(
        {
            "Feature": [r["feature"] for r in records],
            "Importance": [r["importance"] for r in records],
        }
    )

    if verbose:
        print("\n===== STRESS MODEL EXPLANATION =====")
        for r in records:
            print(r["feature"], "->", r["importance_pct"], "%")
        if records:
            print("\nMost influential model feature:")
            print(records[0]["feature"])

    return results


if __name__ == "__main__":
    explain_stress()
