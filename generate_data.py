"""Dataset generation, validation, balancing, and exploratory data analysis."""

from pathlib import Path
import os
import tempfile

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "stress_dataset.csv"
EDA_DIR = BASE_DIR / "saved_models" / "plots"

# Canonical features aligned 1-to-1 with Backend Contract StressInput
FEATURES = [
    "working_hours",
    "night_shifts",
    "sleep_hours",
    "workload",
    "rest_days",
    "fatigue",
    "self_reported_stress",
]

INTEGER_FEATURES = {"night_shifts", "rest_days"}

TARGET = "stress_level"
STRESS_LEVELS = ["Low", "Moderate", "High"]

FEATURE_BOUNDS = {
    "working_hours": (0.0, 24.0),
    "night_shifts": (0, None),
    "sleep_hours": (0.0, 24.0),
    "workload": (0.0, 10.0),
    "rest_days": (0, None),
    "fatigue": (0.0, 10.0),
    "self_reported_stress": (0.0, 10.0),
}

GENERATION_RANGES = {
    "working_hours": (2.0, 16.0),
    "night_shifts": (0, 7),
    "sleep_hours": (3.0, 10.0),
    "workload": (1.0, 10.0),
    "rest_days": (0, 7),
    "fatigue": (1.0, 10.0),
    "self_reported_stress": (1.0, 10.0),
}


def compute_stress_score(record):
    """Compute synthetic stress score (0-100) aligned with Backend risk bands."""
    raw = (
        24.0
        + 1.8 * float(record["working_hours"])
        + 2.8 * float(record["night_shifts"])
        - 4.0 * float(record["sleep_hours"])
        + 2.0 * float(record["workload"])
        - 2.5 * float(record["rest_days"])
        + 2.2 * float(record["fatigue"])
        + 2.4 * float(record["self_reported_stress"])
    )
    return float(max(0.0, min(100.0, raw)))


def score_to_stress_level(score):
    """Map continuous stress score to Backend contract labels (<30 Low, <60 Moderate, >=60 High)."""
    if score < 30.0:
        return "Low"
    if score < 60.0:
        return "Moderate"
    return "High"


def validate_dataset(df, require_stress_score=False):
    """Validate dataset schema, types, missing values, bounds, and class balance."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Dataset must be a pandas DataFrame.")

    required = list(FEATURES) + [TARGET]
    if require_stress_score:
        required.append("stress_score")

    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if df.empty:
        raise ValueError("Dataset is empty.")

    issues = []
    missing_counts = df[required].isnull().sum().to_dict()
    total_missing = int(sum(missing_counts.values()))
    if total_missing > 0:
        issues.append(f"Found {total_missing} missing values across columns.")

    dup_count = int(df.duplicated(subset=FEATURES + [TARGET]).sum())
    if dup_count > 0:
        issues.append(f"Found {dup_count} duplicate feature-target rows.")

    out_of_bounds = {}
    for col, (low, high) in FEATURE_BOUNDS.items():
        series = pd.to_numeric(df[col], errors="coerce")
        invalid_mask = series.isna() | (series < low)
        if high is not None:
            invalid_mask = invalid_mask | (series > high)
        if col in INTEGER_FEATURES:
            invalid_mask = invalid_mask | ((series % 1) != 0)
        invalid_count = int(invalid_mask.sum())
        if invalid_count > 0:
            out_of_bounds[col] = invalid_count
            issues.append(f"Column '{col}' has {invalid_count} out-of-range/invalid entries.")

    invalid_labels = sorted(set(df[TARGET].dropna().astype(str)) - set(STRESS_LEVELS))
    if invalid_labels:
        issues.append(f"Unexpected target labels: {invalid_labels}")

    class_counts = df[TARGET].value_counts().to_dict()
    min_count = min((class_counts.get(lbl, 0) for lbl in STRESS_LEVELS), default=0)
    max_count = max((class_counts.get(lbl, 0) for lbl in STRESS_LEVELS), default=0)
    imbalance_ratio = round(max_count / min_count, 2) if min_count > 0 else float("inf")
    if min_count == 0 or imbalance_ratio > 2.0:
        issues.append(
            f"Severe class imbalance detected (counts={class_counts}, ratio={imbalance_ratio})."
        )

    return {
        "valid": len(issues) == 0,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_values": missing_counts,
        "duplicate_rows": dup_count,
        "out_of_bounds": out_of_bounds,
        "class_distribution": {lbl: int(class_counts.get(lbl, 0)) for lbl in STRESS_LEVELS},
        "imbalance_ratio": imbalance_ratio,
        "issues": issues,
    }


def _sample_batch(rng, batch_size=4000):
    """Draw a vectorized batch of realistic StressInput records."""
    wh = np.round(rng.uniform(*GENERATION_RANGES["working_hours"], size=batch_size), 2)
    ns = rng.integers(GENERATION_RANGES["night_shifts"][0], GENERATION_RANGES["night_shifts"][1] + 1, size=batch_size)
    sl = np.round(rng.uniform(*GENERATION_RANGES["sleep_hours"], size=batch_size), 2)
    wl = np.round(rng.uniform(*GENERATION_RANGES["workload"], size=batch_size), 2)
    rd = rng.integers(GENERATION_RANGES["rest_days"][0], GENERATION_RANGES["rest_days"][1] + 1, size=batch_size)
    fat = np.round(rng.uniform(*GENERATION_RANGES["fatigue"], size=batch_size), 2)
    srs = np.round(rng.uniform(*GENERATION_RANGES["self_reported_stress"], size=batch_size), 2)

    raw_scores = (
        24.0 + 1.8 * wh + 2.8 * ns - 4.0 * sl + 2.0 * wl - 2.5 * rd + 2.2 * fat + 2.4 * srs
    )
    scores = np.round(np.clip(raw_scores, 0.0, 100.0), 2)

    records = []
    for i in range(batch_size):
        sc = float(scores[i])
        records.append(
            {
                "working_hours": float(wh[i]),
                "night_shifts": int(ns[i]),
                "sleep_hours": float(sl[i]),
                "workload": float(wl[i]),
                "rest_days": int(rd[i]),
                "fatigue": float(fat[i]),
                "self_reported_stress": float(srs[i]),
                "stress_score": sc,
                TARGET: score_to_stress_level(sc),
            }
        )
    return records


def generate_balanced_dataset(
    output_path=DATA_PATH,
    samples_per_class=800,
    seed=42,
    preserve_existing=True,
):
    """Generate or balance the stress dataset so Low, Moderate, and High are evenly represented."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    buckets = {lbl: [] for lbl in STRESS_LEVELS}
    seen_keys = set()

    if preserve_existing and output_path.exists():
        existing_df = pd.read_csv(output_path)
        required = FEATURES + [TARGET]
        if all(col in existing_df.columns for col in required):
            cleaned = existing_df.dropna(subset=required).drop_duplicates(subset=FEATURES)
            for _, row in cleaned.iterrows():
                lbl = str(row[TARGET])
                if lbl not in buckets or len(buckets[lbl]) >= samples_per_class:
                    continue
                rec = {feat: float(row[feat]) for feat in FEATURES}
                for int_feat in INTEGER_FEATURES:
                    rec[int_feat] = int(round(rec[int_feat]))
                key = tuple(round(rec[feat], 8) for feat in FEATURES)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                rec["stress_score"] = (
                    float(row["stress_score"])
                    if "stress_score" in existing_df.columns and pd.notna(row["stress_score"])
                    else compute_stress_score(rec)
                )
                rec[TARGET] = lbl
                buckets[lbl].append(rec)

    rng = np.random.default_rng(seed)
    max_rounds = 100
    rounds = 0
    while any(len(buckets[lbl]) < samples_per_class for lbl in STRESS_LEVELS):
        rounds += 1
        if rounds > max_rounds:
            raise RuntimeError("Exceeded maximum attempts while sampling balanced dataset.")
        for rec in _sample_batch(rng, batch_size=4000):
            lbl = rec[TARGET]
            if len(buckets[lbl]) >= samples_per_class:
                continue
            key = tuple(round(rec[feat], 8) for feat in FEATURES)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            buckets[lbl].append(rec)
            if all(len(buckets[c]) >= samples_per_class for c in STRESS_LEVELS):
                break

    ordered_cols = FEATURES + ["stress_score", TARGET]
    all_rows = buckets["Low"] + buckets["Moderate"] + buckets["High"]
    df = pd.DataFrame(all_rows)[ordered_cols]
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.to_csv(output_path, index=False)
    return df


def perform_eda(df, output_dir=EDA_DIR, save_plots=True):
    """Compute EDA statistics and optionally save distribution and correlation plots."""
    numeric_cols = FEATURES + (["stress_score"] if "stress_score" in df.columns else [])
    summary_stats = df[numeric_cols].describe().round(3).to_dict()
    class_means = df.groupby(TARGET)[FEATURES].mean().round(3).to_dict()

    if "stress_score" in df.columns:
        correlations = (
            df[numeric_cols].corr()["stress_score"].drop("stress_score").round(4).to_dict()
        )
    else:
        encoded = df[TARGET].map({"Low": 0, "Moderate": 1, "High": 2})
        correlations = {
            feat: round(float(df[feat].corr(encoded)), 4) for feat in FEATURES
        }

    saved_plots = []
    if save_plots:
        os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        sns.set_theme(style="whitegrid")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Class distribution plot
        fig, ax = plt.subplots(figsize=(6, 4))
        counts = df[TARGET].value_counts().reindex(STRESS_LEVELS, fill_value=0)
        colors = ["#22c55e", "#f59e0b", "#ef4444"]
        sns.barplot(
            x=counts.index,
            y=counts.values,
            hue=counts.index,
            palette=colors,
            legend=False,
            ax=ax,
            edgecolor="black",
        )
        ax.set_title("Stress Level Distribution")
        ax.set_xlabel("Stress Level")
        ax.set_ylabel("Sample Count")
        plt.tight_layout()
        dist_path = output_dir / "class_distribution.png"
        fig.savefig(dist_path, dpi=120)
        plt.close(fig)
        saved_plots.append(str(dist_path))

        # 2. Feature correlation bar plot
        fig, ax = plt.subplots(figsize=(7, 4))
        corr_series = pd.Series(correlations).sort_values()
        bar_colors = ["#3b82f6" if val < 0 else "#a855f7" for val in corr_series.values]
        corr_series.plot(kind="barh", color=bar_colors, ax=ax, edgecolor="black")
        ax.axvline(0, color="gray", linewidth=0.8)
        ax.set_title("Feature Correlation with Stress")
        ax.set_xlabel("Correlation")
        plt.tight_layout()
        corr_path = output_dir / "feature_correlations.png"
        fig.savefig(corr_path, dpi=120)
        plt.close(fig)
        saved_plots.append(str(corr_path))

        # 3. Full feature correlation heatmap
        fig, ax = plt.subplots(figsize=(8, 6))
        corr_matrix = df[numeric_cols].corr()
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="Purples", linewidths=0.5, ax=ax)
        ax.set_title("Feature Correlation Heatmap")
        plt.tight_layout()
        heatmap_path = output_dir / "correlation_heatmap.png"
        fig.savefig(heatmap_path, dpi=120)
        plt.close(fig)
        saved_plots.append(str(heatmap_path))

    return {
        "shape": df.shape,
        "summary_stats": summary_stats,
        "class_means": class_means,
        "correlations": correlations,
        "saved_plots": saved_plots,
    }


def main():
    """Validate existing dataset, regenerate if schema/balance invalid, and run EDA."""
    needs_regen = True
    if DATA_PATH.exists():
        raw_df = pd.read_csv(DATA_PATH)
        try:
            report = validate_dataset(raw_df)
            print("Initial dataset validation:", report)
            if report["valid"]:
                df = raw_df
                needs_regen = False
        except (ValueError, TypeError) as exc:
            print(f"Existing dataset schema mismatch ({exc}); regenerating contract dataset...")

    if needs_regen:
        print("Generating balanced contract-aligned dataset...")
        df = generate_balanced_dataset(DATA_PATH, samples_per_class=800, seed=42, preserve_existing=True)

    final_report = validate_dataset(df)
    print("\nFinal Dataset Shape:", df.shape)
    print("Class Distribution:", final_report["class_distribution"])
    print("Imbalance Ratio:", final_report["imbalance_ratio"])

    eda = perform_eda(df, save_plots=True)
    print("\nFeature Correlations with Stress:")
    for feat, corr in sorted(eda["correlations"].items(), key=lambda x: abs(x[1]), reverse=True):
        print(f"  {feat}: {corr:+.4f}")
    print("\nSaved EDA plots:", eda["saved_plots"])


if __name__ == "__main__":
    main()
