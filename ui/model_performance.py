"""Read-only model evaluation; never changes deployed thresholds."""
import plotly.express as px
import streamlit as st
from services.evaluation_service import load_evaluation, tuning_pairs, METRICS
from ui.components import kpis, percent, notice


def styled(figure):
    figure.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)",
                         plot_bgcolor="rgba(0,0,0,0)", font_color="#14243B",
                         colorway=["#2563EB", "#10223D", "#64748B", "#93B4DF"])
    return figure


def render():
    st.title("Model Performance")
    st.caption("Read-only saved evaluation. No training, model replacement or threshold changes are available here.")
    try:
        with st.spinner("Loading and checking saved evaluation outputs..."):
            data = load_evaluation()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        notice("Evaluation unavailable", str(exc))
        return
    config = data["config"]
    final = data["final"].iloc[0]
    st.subheader(f"Final model: {config['model_name']}")
    st.write(f"Calibration applied: {'Yes' if config['calibration_applied'] else 'No'}")
    st.subheader("Final held-out test evaluation")
    st.caption(f"{len(data['test']):,} historical test customers. Source: final_model_performance.csv. Validation comparisons below use a different split and evaluation stage.")
    for metrics in [METRICS[:3], METRICS[3:]]:
        kpis([(name.replace("PR-AUC (AP)", "Average precision"), percent(final[name]) if name in METRICS[:3] else f"{final[name]:.4f}", "Saved final test metric") for name in metrics])
    majority = 1 - data["prevalence"]
    tn, fp, fn, tp = data["confusion"].ravel()
    st.write(f"Always predicting no churn achieves {majority:.2%} accuracy, exceeding the final model's {final['Accuracy']:.2%}. Accuracy alone is misleading with this class imbalance. The model identifies {tp:,} of {tp+fn:,} actual churn customers (recall {data['computed']['Recall']:.2%}), whereas that majority-class baseline identifies none. Average precision {data['computed']['PR-AUC (AP)']:.4f} exceeds the {data['prevalence']:.2%} prevalence baseline.")
    st.caption("Recall remains limited. Predictions are estimates, not guarantees; performance is historical and does not establish production effectiveness.")
    st.markdown("#### Final test confusion matrix")
    matrix = px.imshow(data["confusion"], x=["Predicted no churn", "Predicted churn"],
                       y=["Actual no churn", "Actual churn"], text_auto=True,
                       color_continuous_scale="Blues", labels={"color": "Customers"}, aspect="auto")
    st.plotly_chart(styled(matrix), width="stretch")
    st.caption(f"Derived directly from saved actual_churn and predicted_churn: TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}. Probability thresholds are checked separately.")
    st.subheader("Validation model comparison")
    st.caption("Source: model_comparison.csv. Notebook confirms evaluation on X_val/y_val using each model's original classification rule; these are not final calibrated test metrics.")
    metric = st.selectbox("Validation metric", METRICS, index=5)
    st.plotly_chart(styled(px.bar(data["validation"], x="Model", y=metric, color_discrete_sequence=["#2563EB"])), width="stretch")
    st.dataframe(data["validation"], hide_index=True)
    st.markdown("#### Before and after hyperparameter tuning (validation)")
    pairs = tuning_pairs(data["tuning"])
    st.plotly_chart(styled(px.bar(pairs, x="Model", y=metric, color="Stage", barmode="group", color_discrete_sequence=["#64748B", "#2563EB"])), width="stretch")
    st.dataframe(data["tuning"], hide_index=True)
    st.caption("Only Logistic Regression and XGBoost have saved tuned variants. CV PR-AUC is a cross-validation search score, distinct from the displayed validation AP. Blank CV values are unavailable, not zero. Tuning does not necessarily improve every metric.")
    st.subheader("Threshold optimization on validation data")
    threshold = data["thresholds"].melt(id_vars="Threshold", value_vars=["Precision", "Recall", "F1-Score"], var_name="Metric", value_name="Score")
    figure = px.line(threshold, x="Threshold", y="Score", color="Metric", color_discrete_sequence=["#2563EB", "#10223D", "#64748B"])
    figure.add_vline(x=config["classification_threshold"], line_dash="dash", line_color="#10223D", annotation_text="Deployed threshold")
    st.plotly_chart(styled(figure), width="stretch")
    st.caption(f"Source: threshold_analysis.csv, evaluated on y_val in the notebook. Maximum saved validation F1 is {data['best_threshold']['F1-Score']:.4f} at threshold {data['best_threshold']['Threshold']:g}. The marker is informational; deployed configuration cannot be edited here.")
    st.subheader("Permutation feature importance (validation)")
    importance = data["importance"].sort_values("Importance")
    figure = px.bar(importance, x="Importance", y="Feature", error_x="Std", orientation="h", color_discrete_sequence=["#2563EB"])
    figure.update_layout(height=520)
    st.plotly_chart(styled(figure), width="stretch")
    st.caption("Source: feature_importance.csv. Notebook uses validation data, average_precision scoring and 5 repeats. Bars show mean AP decrease after permutation; error bars show standard deviation, not confidence intervals. Negative values are retained. Importance does not establish causation.")
    st.subheader("Deployed model inputs and thresholds")
    st.write(f"Classification: {config['classification_threshold']:g}; high risk: probability >= {config['high_risk_threshold']:g}; medium risk: {config['medium_risk_threshold']:g} <= probability < {config['high_risk_threshold']:g}; low risk: probability < {config['medium_risk_threshold']:g}.")
    st.dataframe({"Input order": list(range(1,len(config['selected_features'])+1)), "Feature": config["selected_features"]}, hide_index=True)
    st.subheader("Saved-file consistency audit")
    if data["issues"]:
        for issue in data["issues"]:
            notice("Evaluation inconsistency", issue)
    else:
        notice("Saved evaluation checks passed", "Recomputed test metrics agree with the final CSV and configuration within atol=1e-8, rtol=1e-6. Saved classes and risk categories agree with configured thresholds; validation baselines and feature lists are consistent.")
    st.caption("The earlier 2,301 small probability differences concern fresh model inference versus saved predictions. This audit compares saved files with each other and does not remove that separate reproducibility finding. No ROC or precision-recall curve points are fabricated.")
