from utils.csv_io import export_csv
"""Latest-per-customer risk view, separated by prediction source."""
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError
from database.repository import RetentionRepository
from services.retention_service import RetentionService, filter_risks
from ui.data import database_engine
from ui.components import kpis, number, notice


def retention_service():
    return RetentionService(RetentionRepository(database_engine()))


@st.cache_data(ttl=30, show_spinner=False)
def risk_data(sources):
    return retention_service().risks(sources)


def risk_selector(prefix):
    scope = st.radio("Prediction cohort", ["Current application predictions", "Historical test predictions"], key=f"{prefix}_scope")
    if scope == "Historical test predictions":
        sources = ("historical_test",)
        st.caption("Historical evaluation only. Prediction dates are unknown; latest import time and ID break ties. These records do not establish current customer risk.")
    else:
        sources = tuple(st.multiselect("Prediction sources", ["live", "batch"], default=["live", "batch"], key=f"{prefix}_sources"))
        st.caption("Latest prediction per customer across the selected application sources, ordered by prediction time. Historical test records are excluded.")
    return risk_data(sources)


def render():
    st.title("Risk Intelligence")
    st.caption("Predictions are estimates, not guarantees. Low risk does not rule out churn.")
    if st.button("Refresh risk data"):
        risk_data.clear()
    try:
        with st.spinner("Loading latest customer predictions..."):
            data = risk_selector("risk")
    except (SQLAlchemyError, ValueError):
        notice("Risk data unavailable", "Check MySQL and refresh to retry.")
        return
    if data.empty:
        notice("No predictions in this cohort", "Choose another source or generate and explicitly save application predictions.")
        return
    categories = st.multiselect("Risk categories", ["Low Risk", "Medium Risk", "High Risk"], default=["Low Risk", "Medium Risk", "High Risk"])
    regions = st.multiselect("Regions", sorted(data.region.unique()), default=sorted(data.region.unique()))
    probability = st.slider("Churn probability range", 0.0, 1.0, (0.0, 1.0), step=0.01)
    filtered = filter_risks(data, categories, regions, probability)
    kpis([(risk, number((filtered.risk_category == risk).sum()), "Customers after all filters") for risk in ["Low Risk", "Medium Risk", "High Risk"]])
    st.caption("Latest-per-customer selection happens before risk, region and probability filtering. Ranked by decreasing churn probability.")
    columns = ["customer_id", "prediction_id", "prediction_source", "prediction_timestamp", "imported_at", "region", "churn_probability", "risk_category", "recommended_action", "model_version"]
    st.dataframe(filtered[columns], hide_index=True, width="stretch")
    if filtered.empty:
        notice("No matching customers", "Broaden the filters to see matching predictions.")
    st.download_button("Download filtered risks", export_csv(filtered[columns]), "customer_risks.csv", "text/csv")
