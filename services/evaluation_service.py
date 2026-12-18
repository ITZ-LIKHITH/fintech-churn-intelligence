"""Read saved evaluations and audit them without model inference or training."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix)
from database.connection import ROOT

METRICS = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC (AP)"]


def load_evaluation(root=ROOT):
    config = json.loads((root / "models/model_config.json").read_text())
    files = {"final": "final_model_performance.csv", "validation": "model_comparison.csv",
             "tuning": "tuned_model_comparison.csv", "thresholds": "threshold_analysis.csv",
             "importance": "feature_importance.csv", "test": "customer_risk_report.csv"}
    data = {key: pd.read_csv(root / "outputs" / filename) for key, filename in files.items()}
    required = {"final": ["Model", "Threshold"] + METRICS, "validation": ["Model"] + METRICS,
                "tuning": ["Model"] + METRICS, "thresholds": ["Threshold"] + METRICS[:4],
                "importance": ["Feature", "Importance", "Std"],
                "test": ["customer_id", "actual_churn", "predicted_churn", "churn_probability", "risk_category"]}
    for key, columns in required.items():
        if data[key].empty or not set(columns) <= set(data[key]):
            raise ValueError(f"{files[key]} is empty or missing required columns.")
    for key in ["final", "validation", "tuning", "thresholds"]:
        columns = [name for name in METRICS if name in data[key]]
        values = data[key][columns].to_numpy(dtype=float)
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f"Invalid metric values in {files[key]}.")
    if not np.isfinite(data["importance"][["Importance", "Std"]].to_numpy(dtype=float)).all() or (data["importance"].Std < 0).any():
        raise ValueError("Invalid permutation importance values.")
    thresholds = data["thresholds"].Threshold
    if thresholds.duplicated().any() or not thresholds.between(0,1).all():
        raise ValueError("Invalid or duplicate threshold values.")
    if len(data["final"]) != 1:
        raise ValueError("Expected one final-model evaluation row.")
    test = data["test"]
    if test.customer_id.isna().any() or test.customer_id.duplicated().any():
        raise ValueError("Historical customer IDs are missing or duplicated.")
    if not test.actual_churn.isin([0,1]).all() or not test.predicted_churn.isin([0,1]).all():
        raise ValueError("Historical labels must be binary.")
    probability = test.churn_probability.to_numpy(dtype=float)
    if not np.isfinite(probability).all() or not ((probability >= 0) & (probability <= 1)).all():
        raise ValueError("Historical probabilities must be finite and in [0,1].")
    y, predicted = test.actual_churn, test.predicted_churn
    if y.nunique() != 2:
        raise ValueError("Both actual classes are required for ROC-AUC evaluation.")
    computed = dict(zip(METRICS, [accuracy_score(y,predicted), precision_score(y,predicted,zero_division=0),
        recall_score(y,predicted,zero_division=0), f1_score(y,predicted,zero_division=0),
        roc_auc_score(y,probability), average_precision_score(y,probability)]))
    issues = []
    final = data["final"].iloc[0]
    for metric in METRICS:
        for label, value in [("final CSV", final[metric]), ("configuration", config["test_metrics"][metric])]:
            if not np.isclose(computed[metric], value, atol=1e-8, rtol=1e-6):
                issues.append(f"{metric}: recomputed {computed[metric]:.10g} differs from {label} {value:.10g}.")
    if final.Model != config["model_name"]:
        issues.append("Final model name differs from configuration.")
    if not np.isclose(final.Threshold, config["classification_threshold"]):
        issues.append("Final CSV threshold differs from configuration.")
    mismatches = int((predicted != (probability >= config["classification_threshold"]).astype(int)).sum())
    if mismatches:
        issues.append(f"{mismatches} saved classes disagree with the configured threshold.")
    risk = np.select([probability >= config["high_risk_threshold"], probability >= config["medium_risk_threshold"]], ["High Risk", "Medium Risk"], default="Low Risk")
    if (risk != test.risk_category).any():
        issues.append("Saved risk categories differ from configured thresholds.")
    importance = data["importance"]
    if importance.Feature.duplicated().any() or set(importance.Feature) != set(config["selected_features"]):
        issues.append("Permutation importance feature list differs from configured inputs.")
    best = data["thresholds"].loc[data["thresholds"]["F1-Score"].idxmax()]
    if not np.isclose(best.Threshold, config["classification_threshold"]):
        issues.append(f"Validation F1 optimum {best.Threshold:g} differs from deployed threshold.")
    for _, row in data["validation"].iterrows():
        matched = data["tuning"].loc[data["tuning"].Model == row.Model]
        if len(matched) != 1 or not np.allclose(row[METRICS].to_numpy(dtype=float), matched.iloc[0][METRICS].to_numpy(dtype=float), atol=1e-8):
            issues.append(f"Baseline validation metrics for {row.Model} differ between comparison files.")
    data.update(config=config, computed=computed, issues=issues,
                confusion=confusion_matrix(y,predicted,labels=[0,1]), prevalence=float(y.mean()), best_threshold=best)
    return data


def tuning_pairs(comparison):
    rows = []
    for _, tuned in comparison.loc[comparison.Model.str.endswith(" (Tuned)")].iterrows():
        base = tuned.Model.removesuffix(" (Tuned)")
        original = comparison.loc[comparison.Model == base]
        if len(original) != 1:
            raise ValueError(f"Missing unique untuned comparison for {base}.")
        for stage, row in [("Before tuning", original.iloc[0]), ("After tuning", tuned)]:
            rows.append({"Model": base, "Stage": stage, **{metric: row[metric] for metric in METRICS}})
    return pd.DataFrame(rows)
