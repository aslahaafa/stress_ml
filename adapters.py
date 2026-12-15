"""Contract adapters connecting Frontend (index.html) and Backend (FastAPI) schemas to ML."""

from collections.abc import Mapping
import math

try:
    from .digital_twin import predict_stress
    from .explain import explain_prediction
except ImportError:
    from digital_twin import predict_stress
    from explain import explain_prediction

FRONTEND_BOUNDS = {
    "sleep": (0.0, 12.0),
    "work": (0.0, 14.0),
    "breaks": (0.0, 180.0),
    "activity": (0.0, 120.0),
    "mood": (1.0, 5.0),
}


def _validate_frontend_number(data, key, default=None):
    """Validate and coerce a finite float within Frontend UI bounds."""
    if key not in data or data[key] is None:
        if default is not None:
            val = float(default)
        else:
            raise ValueError(f"Missing required frontend field: '{key}'")
    else:
        raw = data[key]
        if isinstance(raw, bool):
            raise ValueError(f"Invalid numeric value for '{key}': {raw!r}")
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric value for '{key}': {raw!r}") from exc

    if math.isnan(val) or math.isinf(val):
        raise ValueError(f"Field '{key}' must be finite, got {val!r}.")

    low, high = FRONTEND_BOUNDS[key]
    if val < low or val > high:
        raise ValueError(f"Field '{key}' must be between {low} and {high}, got {val}.")
    return val


def adapt_frontend_routine(frontend_data, default_mood=3.0):
    """Translate active index.html routine/simulator values into Backend StressInput features."""
    if not isinstance(frontend_data, Mapping):
        raise TypeError("frontend_data must be a dictionary.")

    sleep = _validate_frontend_number(frontend_data, "sleep")
    work = _validate_frontend_number(frontend_data, "work")
    breaks = _validate_frontend_number(frontend_data, "breaks")
    activity = _validate_frontend_number(frontend_data, "activity")
    mood = _validate_frontend_number(frontend_data, "mood", default=default_mood)

    workload = min(10.0, max(0.0, (work / 14.0) * 8.0 + 2.0 - (breaks / 180.0) * 2.5))
    fatigue = min(
        10.0,
        max(
            0.0,
            (8.0 - sleep) * 0.9
            + (work / 14.0) * 4.5
            - (activity / 120.0) * 2.5
            - (breaks / 180.0) * 1.5,
        ),
    )
    rest_days = int(round(min(7.0, max(0.0, (breaks / 60.0) + (activity / 60.0)))))
    self_reported_stress = (mood - 1.0) * 2.5

    return {
        "working_hours": round(work, 2),
        "night_shifts": 0,
        "sleep_hours": round(sleep, 2),
        "workload": round(workload, 2),
        "rest_days": rest_days,
        "fatigue": round(fatigue, 2),
        "self_reported_stress": round(self_reported_stress, 2),
    }


def format_frontend_prediction(prediction_result):
    """Format ML prediction into the exact strings and 0-100 score expected by index.html."""
    score = int(round(float(prediction_result["risk_score"])))
    score = max(0, min(100, score))

    if score >= 70:
        label = "Higher estimated stress"
        insight = (
            "Your estimate is on the higher side. Consider trying a little more rest, "
            "short breaks, or a lighter workload where possible."
        )
        advice = (
            "This scenario gives a higher estimate. Try increasing rest or breaks, "
            "or reducing workload, and compare again."
        )
    elif score >= 40:
        label = "Moderate estimated stress"
        insight = (
            "Your estimate is moderate. A consistent sleep schedule and regular breaks "
            "may be useful habits to explore."
        )
        advice = (
            "This scenario gives a moderate estimate. Experiment with one small routine "
            "change at a time."
        )
    else:
        label = "Lower estimated stress"
        insight = (
            "Your estimate is lower in this demonstration. Keep observing your routine "
            "and notice which habits feel helpful."
        )
        advice = (
            "This scenario gives a lower estimate in the demonstration formula. "
            "Continue observing what works for you."
        )

    return {
        "score": score,
        "label": label,
        "insight": insight,
        "advice": advice,
        "risk_score": prediction_result["risk_score"],
        "risk_level": prediction_result["risk_level"],
        "confidence": prediction_result["confidence"],
        "probabilities": prediction_result["probabilities"],
    }


def predict_for_backend(stress_input):
    """Return exact Backend POST /predict response: {'risk_score', 'risk_level'}."""
    res = predict_stress(stress_input)
    return {
        "risk_score": res["risk_score"],
        "risk_level": res["risk_level"],
    }


def simulate_for_backend(current_input, simulated_input):
    """Return exact Backend POST /simulate response shape and change strings."""
    cur_res = predict_for_backend(current_input)
    sim_res = predict_for_backend(simulated_input)
    difference = round(float(sim_res["risk_score"]) - float(cur_res["risk_score"]), 2)

    if difference < 0:
        change = "Stress risk decreased"
    elif difference > 0:
        change = "Stress risk increased"
    else:
        change = "No change in stress risk"

    return {
        "current": cur_res,
        "simulated": sim_res,
        "difference": difference,
        "change": change,
    }


def predict_for_frontend(frontend_data):
    """Predict stress directly from index.html routine inputs and include explanation."""
    adapted = adapt_frontend_routine(frontend_data, default_mood=3.0)
    prediction = predict_stress(adapted)
    formatted = format_frontend_prediction(prediction)
    explanation = explain_prediction(adapted, verbose=False)
    return {
        **formatted,
        "adapted_input": adapted,
        "explanation": explanation,
    }


def simulate_for_frontend(baseline_frontend, simulated_frontend):
    """Simulate What-If directly from index.html baseline and simulator slider inputs."""
    adapted_base = adapt_frontend_routine(baseline_frontend, default_mood=3.0)
    adapted_sim = adapt_frontend_routine(simulated_frontend, default_mood=3.0)

    base_pred = format_frontend_prediction(predict_stress(adapted_base))
    sim_pred = format_frontend_prediction(predict_stress(adapted_sim))
    diff = sim_pred["score"] - base_pred["score"]

    if diff < 0:
        change_text = f"The scenario estimate is {abs(diff)} points lower than baseline."
    elif diff > 0:
        change_text = f"The scenario estimate is {abs(diff)} points higher than baseline."
    else:
        change_text = "The scenario estimate is the same as baseline."

    return {
        "baseline": base_pred,
        "scenario": sim_pred,
        "difference": diff,
        "change_text": change_text,
        "advice": sim_pred["advice"],
        "adapted_baseline": adapted_base,
        "adapted_scenario": adapted_sim,
    }
