"""Executive view of observed customers and the historical test cohort."""
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from ui.data import overview_data, artifact_version, evaluation_data
from ui.components import kpis, number, percent, bar_chart, notice


def render():
    st.caption("PORTFOLIO INTELLIGENCE / EXECUTIVE VIEW")
    st.title("Executive Overview")
    st.write("A clear view of observed churn and the historical model assessment.")
    if st.button("Refresh database data", icon=":material/refresh:"):
        overview_data.clear()
    try:
        with st.spinner("Loading customer and historical prediction summaries?"):
            data = overview_data(artifact_version())
    except (SQLAlchemyError, ValueError, OSError):
        notice("Database data unavailable", "Check that MySQL is running and the local database configuration is valid. Use Refresh database data to retry. No customer figures are shown until the connection succeeds.")
        return
    st.caption(f"Database snapshot | {data['loaded_at']:%d %b %Y, %H:%M:%S} UTC | Read cache: 60 seconds")
    customers, cohort = data["customers"], data["cohort"]
    st.subheader("Full customer dataset")
    st.caption("Observed customer outcomes from the customers table. This population is separate from the historical test prediction cohort below.")
    if not customers["total"]:
        notice("No customer data", "Run the database import before reviewing customer metrics.")
    else:
        kpis([("Customers", number(customers["total"]), "Full imported dataset"),
              ("Observed churn", number(customers["churned"]), "Customers with churn_90d = 1"),
              ("Actual churn rate", percent(customers["churned"] / customers["total"]), "Denominator: all imported customers")])
    st.divider()
    st.subheader("Historical test prediction cohort")
    st.caption("Saved historical_test predictions for the current model artifact and imported test report. These are historical evaluations, not new application predictions.")
    if not cohort["total"]:
        notice("No historical test predictions", "No matching test report was found for the current model artifact. Full-dataset metrics remain available above.")
    else:
        kpis([("Test customers", number(cohort["unique_customers"]), "Historical test cohort only"),
              ("Flagged for churn", number(cohort["flagged"]), "Saved predicted_churn = 1"),
              ("Outside this test cohort", number(customers["total"] - cohort["unique_customers"]), "Not assigned this cohort's risk estimates")])
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("#### Historical test risk distribution")
            if data["risks"].empty:
                st.write("No risk records to chart.")
            else:
                st.plotly_chart(bar_chart(data["risks"], "risk_category", "customers", risk=True,
                                         labels={"risk_category": "Risk category", "customers": "Test customers"}), width="stretch")
            st.caption("Risk colors describe saved model risk categories, not observed churn outcomes.")
    with right:
        with st.container(border=True):
            st.markdown("#### Full dataset by region")
            if data["regions"].empty:
                st.write("No regional records to chart.")
            else:
                st.plotly_chart(bar_chart(data["regions"], "region", "customers",
                                         labels={"region": "Region", "customers": "Customers"}), width="stretch")
            st.caption("Population counts across the full customer dataset.")
    st.subheader("Saved model evaluation")
    try:
        config, metrics = evaluation_data()
        st.caption(f"Calibrated {config['model_name']} | Classification threshold {config['classification_threshold']:g} | Medium risk | {config['medium_risk_threshold']:g} | High risk | {config['high_risk_threshold']:g}")
        kpis([("ROC-AUC", f"{metrics['ROC-AUC']:.4f}", "Saved test evaluation"),
              ("Precision", percent(metrics["Precision"]), "Saved test evaluation"),
              ("Recall", percent(metrics["Recall"]), "Saved test evaluation"),
              ("Average precision", f"{metrics['PR-AUC (AP)']:.4f}", "Saved test evaluation")])
        st.caption("Source: outputs/final_model_performance.csv, checked against models/model_config.json. Metrics are not recalculated from application predictions.")
    except (OSError, ValueError, KeyError, TypeError):
        notice("Evaluation unavailable", "The saved evaluation file is missing, invalid, or differs from the model configuration.")
    with st.expander("Data scope and interpretation"):
        st.write("The historical cohort is a subset of the full dataset; do not add the two populations. Risk is a model estimate, not a confirmed future outcome. Recommendations require human review.")
        st.write("A prior verification found 2,301 small differences between regenerated and saved historical probabilities. This overview preserves the original historical outputs.")
        st.dataframe(data["sources"].rename(columns={"prediction_source": "Prediction source", "records": "Stored records"}), hide_index=True, width="stretch")
