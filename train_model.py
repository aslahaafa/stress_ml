"""Train, tune, evaluate, and persist the Random Forest stress classification model."""

import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

try:
    from .generate_data import (
        DATA_PATH as DEFAULT_DATA_PATH,
        FEATURE_BOUNDS,
        FEATURES,
        STRESS_LEVELS,
        TARGET,
    )
except ImportError:
    from generate_data import (
        DATA_PATH as DEFAULT_DATA_PATH,
        FEATURE_BOUNDS,
        FEATURES,
        STRESS_LEVELS,
        TARGET,
    )

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = DEFAULT_DATA_PATH
MODEL_DIR = BASE_DIR / "saved_models"
MODEL_PATH = MODEL_DIR / "stress_model.pkl"
METRICS_PATH = MODEL_DIR / "evaluation_metrics.json"
PLOTS_DIR = MODEL_DIR / "plots"


def load_and_clean_dataset(data_path=DATA_PATH):
    """Load the CSV dataset, enforce schema/bounds, remove duplicates, and return X, y."""
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Run generate_data.py first."
        )

    df = pd.read_csv(data_path)
    required_columns = FEATURES + [TARGET]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    clean_df = df[required_columns].copy()
    for feat in FEATURES:
        clean_df[feat] = pd.to_numeric(clean_df[feat], errors="coerce")

    clean_df[TARGET] = clean_df[TARGET].astype(str).str.strip()
    clean_df = clean_df[clean_df[TARGET].isin(STRESS_LEVELS)]
    clean_df = clean_df.dropna().drop_duplicates()

    for feat, (low, high) in FEATURE_BOUNDS.items():
        clean_df = clean_df[clean_df[feat] >= low]
        if high is not None:
            clean_df = clean_df[clean_df[feat] <= high]

    if clean_df.empty:
        raise ValueError("No usable records remaining after cleaning and validation.")

    if clean_df[TARGET].nunique() < 2:
        raise ValueError("Dataset must contain at least 2 distinct stress_level classes.")

    X = clean_df[FEATURES].astype(float)
    y = clean_df[TARGET]
    return X, y, clean_df


def _compute_feature_stats(X_train):
    """Compute training-set summary statistics without test leakage."""
    stats = {}
    for feat in FEATURES:
        col = X_train[feat]
        stats[feat] = {
            "mean": round(float(col.mean()), 4),
            "std": round(float(col.std(ddof=0)), 4),
            "min": round(float(col.min()), 4),
            "median": round(float(col.median()), 4),
            "max": round(float(col.max()), 4),
        }
    return stats


def _save_evaluation_plots(matrix, labels, model, output_dir=PLOTS_DIR):
    """Save confusion matrix and feature importance visualizations."""
    os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    # 1. Confusion Matrix plot
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        ax=ax,
    )
    ax.set_title("Stress Prediction Confusion Matrix")
    ax.set_ylabel("Actual Stress Level")
    ax.set_xlabel("Predicted Stress Level")
    plt.tight_layout()
    cm_path = output_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=120)
    plt.close(fig)
    saved.append(str(cm_path))

    # 2. Feature Importance plot
    importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    importances.plot(kind="barh", color="#7c3aed", ax=ax, edgecolor="black")
    ax.set_title("Random Forest Feature Importance")
    ax.set_xlabel("Relative Importance")
    plt.tight_layout()
    fi_path = output_dir / "feature_importance.png"
    fig.savefig(fi_path, dpi=120)
    plt.close(fig)
    saved.append(str(fi_path))

    return saved


def train_and_evaluate(
    data_path=DATA_PATH,
    model_path=MODEL_PATH,
    metrics_path=METRICS_PATH,
    plots_dir=PLOTS_DIR,
    save_plots=True,
    test_size=0.2,
    random_state=42,
    verbose=True,
):
    """Train and tune RandomForestClassifier with Stratified CV and save model bundle."""
    X, y, clean_df = load_and_clean_dataset(data_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    min_class_train = int(y_train.value_counts().min())
    n_splits = min(5, max(2, min_class_train))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    param_grid = {
        "n_estimators": [200],
        "criterion": ["gini", "entropy"],
        "max_depth": [12, None],
        "min_samples_leaf": [1, 2],
        "max_features": ["sqrt"],
        "class_weight": ["balanced"],
    }

    base_rf = RandomForestClassifier(random_state=random_state)
    search = GridSearchCV(
        estimator=base_rf,
        param_grid=param_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=1,
        refit=True,
    )

    if verbose:
        print(f"Loaded dataset: {clean_df.shape} | Classes: {y.value_counts().to_dict()}")
        print(f"Tuning RandomForestClassifier with {n_splits}-fold Stratified CV...")

    search.fit(X_train, y_train)
    best_model = search.best_estimator_
    predictions = best_model.predict(X_test)

    accuracy = float(accuracy_score(y_test, predictions))
    macro_precision = float(precision_score(y_test, predictions, average="macro", zero_division=0))
    macro_recall = float(recall_score(y_test, predictions, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_test, predictions, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, predictions, average="weighted", zero_division=0))

    active_labels = [lbl for lbl in STRESS_LEVELS if lbl in set(y)]
    matrix = confusion_matrix(y_test, predictions, labels=active_labels)
    report_dict = classification_report(
        y_test,
        predictions,
        labels=active_labels,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_test,
        predictions,
        labels=active_labels,
        zero_division=0,
    )

    metrics = {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "cv_best_macro_f1": round(float(search.best_score_), 4),
        "best_params": search.best_params_,
        "confusion_matrix_labels": active_labels,
        "confusion_matrix": matrix.tolist(),
        "per_class": {
            lbl: {
                "precision": round(float(report_dict[lbl]["precision"]), 4),
                "recall": round(float(report_dict[lbl]["recall"]), 4),
                "f1_score": round(float(report_dict[lbl]["f1-score"]), 4),
                "support": int(report_dict[lbl]["support"]),
            }
            for lbl in active_labels
        },
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
    }

    feature_stats = _compute_feature_stats(X_train)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "features": FEATURES,
            "target": TARGET,
            "classes": [str(c) for c in best_model.classes_],
            "accuracy": accuracy,
            "metrics": metrics,
            "best_params": search.best_params_,
            "feature_stats": feature_stats,
        },
        model_path,
    )

    if metrics_path is not None:
        metrics_path = Path(metrics_path)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metrics_path, "w", encoding="utf-8") as fp:
            json.dump(metrics, fp, indent=4)

    saved_plots = []
    if save_plots:
        saved_plots = _save_evaluation_plots(matrix, active_labels, best_model, output_dir=plots_dir)

    if verbose:
        print("\nBest Parameters:", search.best_params_)
        print(f"CV Macro F1: {metrics['cv_best_macro_f1'] * 100:.2f}%")
        print(f"Holdout Accuracy: {accuracy * 100:.2f}% | Macro F1: {macro_f1 * 100:.2f}%")
        print("\nClassification Report:")
        print(report_text)
        print(f"Confusion Matrix (rows/cols = {active_labels}):")
        print(matrix)
        print(f"\nModel saved to: {model_path}")
        if saved_plots:
            print("Saved evaluation plots:", saved_plots)

    return {
        "model": best_model,
        "features": FEATURES,
        "metrics": metrics,
        "model_path": str(model_path),
        "saved_plots": saved_plots,
    }


def main():
    train_and_evaluate()


if __name__ == "__main__":
    main()
