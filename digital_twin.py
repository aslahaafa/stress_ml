"""Personalized Stress Digital Twin prediction, profile storage, and pattern analysis."""

from collections.abc import Mapping
from datetime import datetime, timezone
import json
import math
import os
import re

import joblib
import numpy as np
import pandas as pd

try:
    from .generate_data import FEATURE_BOUNDS, FEATURES, INTEGER_FEATURES, STRESS_LEVELS
except ImportError:
    from generate_data import FEATURE_BOUNDS, FEATURES, INTEGER_FEATURES, STRESS_LEVELS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "saved_models", "stress_model.pkl")
PROFILE_PATH = os.path.join(BASE_DIR, "saved_models", "digital_twin_profile.json")
PROFILES_DIR = os.path.join(BASE_DIR, "saved_models", "profiles")

FEATURE_ALIASES = {
    "work_hours": "working_hours",
    "work": "working_hours",
    "study_hours": "working_hours",
    "sleep_duration": "sleep_hours",
    "sleep": "sleep_hours",
    "workload_score": "workload",
    "stress": "self_reported_stress",
    "perceived_stress": "self_reported_stress",
    "shifts": "night_shifts",
    "rest": "rest_days",
}

# Weights aligned with Backend Contract bands: Low (<30), Moderate (30-60), High (>=60)
RISK_CLASS_WEIGHTS = {
    "Low": 15.0,
    "Moderate": 45.0,
    "High": 80.0,
}

_MODEL_CACHE = {}


def normalize_feature_name(key):
    """Return canonical feature name for a canonical key or known alias, else None."""
    if not isinstance(key, str):
        return None
    stripped = key.strip()
    if stripped in FEATURES:
        return stripped
    return FEATURE_ALIASES.get(stripped.lower())


def load_model_bundle(model_path=MODEL_PATH):
    """Load the saved model bundle with mtime-aware caching."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Trained model not found. Run train_model.py first."
        )

    mtime_ns = os.stat(model_path).st_mtime_ns
    cached = _MODEL_CACHE.get(model_path)
    if cached is not None and cached["mtime_ns"] == mtime_ns:
        return cached["bundle"]

    saved_data = joblib.load(model_path)
    if not isinstance(saved_data, dict) or "model" not in saved_data or "features" not in saved_data:
        raise ValueError(f"Corrupt or invalid model bundle at {model_path}.")

    _MODEL_CACHE[model_path] = {
        "mtime_ns": mtime_ns,
        "bundle": saved_data,
    }
    return saved_data


def load_model():
    """Load and return (model, features) from the trained Random Forest bundle."""
    saved_data = load_model_bundle(MODEL_PATH)
    return saved_data["model"], saved_data["features"]


def validate_user_data(user_data, features=None):
    """Validate, normalize aliases, coerce types, and range-check user lifestyle/work inputs."""
    if not isinstance(user_data, Mapping):
        raise TypeError("user_data must be a dictionary of lifestyle and work features.")

    target_features = list(features) if features is not None else list(FEATURES)
    normalized = {}

    for key, val in user_data.items():
        if isinstance(key, str) and key.strip() in target_features:
            normalized[key.strip()] = val

    for key, val in user_data.items():
        canonical = normalize_feature_name(key)
        if canonical in target_features and canonical not in normalized:
            normalized[canonical] = val

    missing = [
        feat for feat in target_features
        if feat not in normalized or normalized[feat] is None
    ]
    if missing:
        raise ValueError(f"Missing required feature(s): {missing}")

    cleaned = {}
    for feat in target_features:
        raw = normalized[feat]
        if isinstance(raw, bool):
            raise ValueError(f"Invalid numeric value for '{feat}': {raw!r}")
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric value for '{feat}': {raw!r}") from exc

        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"Value for '{feat}' must be a finite number, got {raw!r}.")

        if feat in FEATURE_BOUNDS:
            low, high = FEATURE_BOUNDS[feat]
            if value < low:
                raise ValueError(f"Value for '{feat}' must be at least {low}, got {value}.")
            if high is not None and value > high:
                raise ValueError(
                    f"Value for '{feat}' must be between {low} and {high}, got {value}."
                )

        if feat in INTEGER_FEATURES:
            if value % 1 != 0:
                raise ValueError(f"Value for '{feat}' must be a whole integer, got {raw!r}.")
            cleaned[feat] = int(round(value))
        else:
            cleaned[feat] = value

    return cleaned


def compute_risk_score(classes, probabilities):
    """Convert predicted class probabilities into a continuous 0-100 risk score."""
    score = 0.0
    for cls, prob in zip(classes, probabilities):
        score += float(prob) * RISK_CLASS_WEIGHTS.get(str(cls), 45.0)
    return round(float(max(0.0, min(100.0, score))), 2)


def predict_stress(user_data):
    """Predict stress level, risk_level, confidence, class probabilities, and risk score."""
    model, features = load_model()
    clean_data = validate_user_data(user_data, features=features)

    input_data = pd.DataFrame([clean_data], columns=features, dtype=float)
    prediction = str(model.predict(input_data)[0])
    probabilities = model.predict_proba(input_data)[0]

    prob_map = {
        str(cls): round(float(prob) * 100.0, 2)
        for cls, prob in zip(model.classes_, probabilities)
    }
    confidence = round(float(np.max(probabilities) * 100.0), 2)
    risk_score = compute_risk_score(model.classes_, probabilities)

    return {
        "predicted_stress_level": prediction,
        "risk_level": prediction,
        "confidence": confidence,
        "probabilities": prob_map,
        "risk_score": risk_score,
    }


def _resolve_profile_path(user_id=None):
    """Resolve safe profile path for default user or specific user_id."""
    if user_id is None:
        return PROFILE_PATH
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(user_id).strip())
    if not safe_id:
        raise ValueError("user_id must contain at least one alphanumeric character.")
    return os.path.join(PROFILES_DIR, f"{safe_id}.json")


def _compute_baseline(history):
    """Compute per-feature historical mean, min, max, and latest values."""
    if not history:
        return {}
    baseline = {}
    for feat in FEATURES:
        vals = [
            float(entry["user_data"][feat])
            for entry in history
            if isinstance(entry.get("user_data"), dict) and feat in entry["user_data"]
        ]
        if vals:
            baseline[feat] = {
                "mean": round(float(np.mean(vals)), 2),
                "min": round(float(np.min(vals)), 2),
                "max": round(float(np.max(vals)), 2),
                "latest": round(vals[-1], 2),
            }
    return baseline


def _compute_patterns(history):
    """Analyze stress trends, class counts, and personal lifestyle correlations."""
    if not history:
        return {
            "total_records": 0,
            "stress_level_counts": {lbl: 0 for lbl in STRESS_LEVELS},
            "average_risk_score": None,
            "latest_risk_score": None,
            "risk_trend": "insufficient_data",
            "personal_correlations": {},
        }

    counts = {lbl: 0 for lbl in STRESS_LEVELS}
    risk_scores = []
    for entry in history:
        pred = entry.get("prediction", {})
        lvl = pred.get("predicted_stress_level") or pred.get("risk_level")
        if lvl in counts:
            counts[lvl] += 1
        if "risk_score" in pred:
            risk_scores.append(float(pred["risk_score"]))

    avg_risk = round(float(np.mean(risk_scores)), 2) if risk_scores else None
    latest_risk = round(risk_scores[-1], 2) if risk_scores else None

    if len(risk_scores) < 2:
        trend = "insufficient_data"
    else:
        mid = len(risk_scores) // 2
        earlier = float(np.mean(risk_scores[:mid]))
        recent = float(np.mean(risk_scores[mid:]))
        delta = recent - earlier
        if delta <= -3.0:
            trend = "improving"
        elif delta >= 3.0:
            trend = "worsening"
        else:
            trend = "stable"

    personal_corr = {}
    if len(history) >= 3 and len(risk_scores) == len(history):
        risk_arr = np.array(risk_scores, dtype=float)
        if np.std(risk_arr) > 1e-9:
            for feat in FEATURES:
                if not all(feat in entry.get("user_data", {}) for entry in history):
                    continue
                feat_arr = np.array(
                    [float(entry["user_data"][feat]) for entry in history],
                    dtype=float,
                )
                if np.std(feat_arr) > 1e-9:
                    corr = float(np.corrcoef(feat_arr, risk_arr)[0, 1])
                    if not math.isnan(corr):
                        personal_corr[feat] = round(corr, 4)

    return {
        "total_records": len(history),
        "stress_level_counts": counts,
        "average_risk_score": avg_risk,
        "latest_risk_score": latest_risk,
        "risk_trend": trend,
        "personal_correlations": personal_corr,
    }


def load_user_profile(user_id=None):
    """Load an existing Digital Twin profile JSON."""
    path = _resolve_profile_path(user_id)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Digital twin profile not found at {path}.")
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_user_profile(user_data, user_id=None, record_history=True):
    """Validate user inputs, record prediction history, update baseline/patterns, and save."""
    clean_data = validate_user_data(user_data)
    prediction = predict_stress(clean_data)
    path = _resolve_profile_path(user_id)

    existing_profile = {}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as file:
                loaded = json.load(file)
                if isinstance(loaded, dict):
                    existing_profile = loaded
        except (json.JSONDecodeError, OSError):
            existing_profile = {}

    history = existing_profile.get("history", [])
    if not isinstance(history, list):
        history = []

    # Ignore incompatible pre-contract history entries cleanly if schema changed
    history = [
        entry for entry in history
        if isinstance(entry, dict)
        and isinstance(entry.get("user_data"), dict)
        and all(feat in entry["user_data"] for feat in FEATURES)
    ]

    timestamp = datetime.now(timezone.utc).isoformat()
    if record_history:
        history.append(
            {
                "timestamp": timestamp,
                "user_data": clean_data,
                "prediction": prediction,
            }
        )

    profile = {
        "user_id": user_id if user_id is not None else existing_profile.get("user_id", "default"),
        "updated_at": timestamp,
        "user_data": clean_data,
        "latest_prediction": prediction,
        "baseline": _compute_baseline(history),
        "patterns": _compute_patterns(history),
        "history": history,
    }

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(profile, file, indent=4)

    return profile


def update_digital_twin(user_data, user_id=None):
    """Update the user's Digital Twin and compare current lifestyle inputs vs baseline."""
    profile = save_user_profile(user_data, user_id=user_id, record_history=True)
    clean_data = profile["user_data"]
    baseline = profile["baseline"]

    baseline_comparison = {}
    for feat, val in clean_data.items():
        if feat in baseline:
            mean_val = baseline[feat]["mean"]
            baseline_comparison[feat] = {
                "current": round(float(val), 2),
                "baseline_mean": mean_val,
                "delta": round(float(val) - mean_val, 2),
            }

    return {
        "user_id": profile["user_id"],
        "prediction": profile["latest_prediction"],
        "baseline_comparison": baseline_comparison,
        "patterns": profile["patterns"],
    }


def analyze_stress_patterns(user_id=None):
    """Analyze stored stress history and patterns over time for a user profile."""
    profile = load_user_profile(user_id=user_id)
    history = [
        entry for entry in profile.get("history", [])
        if isinstance(entry, dict)
        and isinstance(entry.get("user_data"), dict)
        and all(feat in entry["user_data"] for feat in FEATURES)
    ]
    if not history and isinstance(profile.get("user_data"), dict):
        clean_data = validate_user_data(profile["user_data"])
        pred = predict_stress(clean_data)
        history = [{"timestamp": profile.get("updated_at"), "user_data": clean_data, "prediction": pred}]

    baseline = _compute_baseline(history)
    patterns = _compute_patterns(history)

    return {
        "user_id": profile.get("user_id", "default"),
        "latest_prediction": profile.get("latest_prediction") or (history[-1]["prediction"] if history else None),
        "baseline": baseline,
        "patterns": patterns,
        "recent_history": history[-5:],
    }


if __name__ == "__main__":
    sample_user = {
        "working_hours": 10.5,
        "night_shifts": 3,
        "sleep_hours": 5.0,
        "workload": 8.0,
        "rest_days": 1,
        "fatigue": 8.0,
        "self_reported_stress": 8.0,
    }

    twin_update = update_digital_twin(sample_user)
    print("Digital twin profile saved successfully!")
    print("\nPersonalised Digital Twin Prediction:")
    print(twin_update["prediction"])
    print("\nStress Pattern Summary:")
    print(twin_update["patterns"])
