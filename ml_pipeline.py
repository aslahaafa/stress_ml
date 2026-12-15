"""End-to-end ML pipeline orchestrating prediction, explanation, What-If, and Digital Twin."""

try:
    from .digital_twin import predict_stress, update_digital_twin
    from .explain import explain_prediction, explain_stress
    from .what_if import recommend_what_if_improvements, what_if_simulation
except ImportError:
    from digital_twin import predict_stress, update_digital_twin
    from explain import explain_prediction, explain_stress
    from what_if import recommend_what_if_improvements, what_if_simulation


DEFAULT_USER_DATA = {
    "working_hours": 12.0,
    "night_shifts": 4,
    "sleep_hours": 4.5,
    "workload": 9.0,
    "rest_days": 0,
    "fatigue": 8.5,
    "self_reported_stress": 9.0,
}

DEFAULT_CHANGES = {
    "working_hours": 7.0,
    "night_shifts": 0,
    "sleep_hours": 8.5,
    "workload": 3.0,
    "rest_days": 3,
    "fatigue": 2.5,
    "self_reported_stress": 2.5,
}


def run_ml_pipeline(
    user_data=None,
    changes=None,
    user_id=None,
    save_profile=False,
    verbose=True,
):
    """Run prediction, explainability, What-If simulation, and optional Digital Twin update."""
    active_user = dict(DEFAULT_USER_DATA) if user_data is None else dict(user_data)
    active_changes = dict(DEFAULT_CHANGES) if changes is None else dict(changes)

    if verbose:
        print("\n========== ML PIPELINE ==========")
        print("\n1. CURRENT STRESS PREDICTION")

    prediction = predict_stress(active_user)
    if verbose:
        print(prediction)

    if verbose:
        print("\n2. PREDICTION EXPLANATION")
    local_explanation = explain_prediction(active_user, verbose=verbose)

    if verbose:
        print("\n3. WHAT-IF SIMULATION")
    simulation = what_if_simulation(active_user, active_changes, verbose=verbose)
    recommendations = recommend_what_if_improvements(active_user)

    if verbose:
        print("\n4. GLOBAL MODEL EXPLANATION")
    global_df = explain_stress(verbose=verbose)

    twin_status = None
    if save_profile or user_id is not None:
        twin_status = update_digital_twin(active_user, user_id=user_id)
        if verbose:
            print("\n5. DIGITAL TWIN PROFILE UPDATED")
            print(twin_status["patterns"])

    if verbose:
        print("\n========== PIPELINE COMPLETED ==========")

    return {
        "prediction": prediction,
        "explanation": local_explanation,
        "what_if": simulation,
        "recommendations": recommendations,
        "global_importance": global_df.to_dict(orient="records"),
        "digital_twin": twin_status,
    }


if __name__ == "__main__":
    run_ml_pipeline()
