"""Personalized Stress Digital Twin Machine Learning Models Package."""

from .adapters import (
    adapt_frontend_routine,
    format_frontend_prediction,
    predict_for_backend,
    predict_for_frontend,
    simulate_for_backend,
    simulate_for_frontend,
)
from .digital_twin import (
    analyze_stress_patterns,
    load_model,
    load_model_bundle,
    load_user_profile,
    predict_stress,
    save_user_profile,
    update_digital_twin,
    validate_user_data,
)
from .explain import (
    explain_prediction,
    explain_stress,
    get_global_feature_importance,
)
from .generate_data import (
    FEATURES,
    FEATURE_BOUNDS,
    STRESS_LEVELS,
    generate_balanced_dataset,
    perform_eda,
    validate_dataset,
)
from .ml_pipeline import run_ml_pipeline
from .train_model import load_and_clean_dataset, train_and_evaluate
from .what_if import recommend_what_if_improvements, what_if_simulation

__version__ = "1.2.0"
__author__ = "Stress Digital Twin Team"

__all__ = [
    "FEATURES",
    "FEATURE_BOUNDS",
    "STRESS_LEVELS",
    "adapt_frontend_routine",
    "analyze_stress_patterns",
    "explain_prediction",
    "explain_stress",
    "format_frontend_prediction",
    "generate_balanced_dataset",
    "get_global_feature_importance",
    "load_and_clean_dataset",
    "load_model",
    "load_model_bundle",
    "load_user_profile",
    "perform_eda",
    "predict_for_backend",
    "predict_for_frontend",
    "predict_stress",
    "recommend_what_if_improvements",
    "run_ml_pipeline",
    "save_user_profile",
    "simulate_for_backend",
    "simulate_for_frontend",
    "train_and_evaluate",
    "update_digital_twin",
    "validate_dataset",
    "validate_user_data",
    "what_if_simulation",
]
