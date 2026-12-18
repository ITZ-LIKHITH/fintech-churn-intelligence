"""Streamlit entry point and shared navigation."""
import streamlit as st
from ui.overview import render
from ui.customer_analytics import render as render_analytics
from ui.model_performance import render as render_performance
from ui.risk_intelligence import render as render_risk
from ui.retention_management import render as render_retention
from ui.single_prediction import render as render_single
from ui.batch_prediction import render as render_batch

st.set_page_config(page_title="FinTech Churn Intelligence", page_icon=":material/account_balance:", layout="wide")

with st.sidebar:
    st.markdown("## FinTech Intelligence")
    st.caption("CUSTOMER CHURN & RETENTION")
    st.divider()


pages = [st.Page(render, title="Executive Overview", icon=":material/dashboard:", default=True),
         st.Page(render_analytics, title="Customer Analytics", url_path="customer-analytics"),
         st.Page(render_single, title="Single Prediction", url_path="single-prediction"),
         st.Page(render_batch, title="Batch Prediction", url_path="batch-prediction"),
         st.Page(render_risk, title="Risk Intelligence", url_path="risk-intelligence"),
         st.Page(render_performance, title="Model Performance", url_path="model-performance"),
         st.Page(render_retention, title="Retention Management", url_path="retention-management")]
navigation = st.navigation(pages, position="sidebar")
with st.sidebar:
    st.divider()
    st.caption("Decision-support prototype")
    st.caption("Customer analytics, predictions, risk, retention and model evaluation.")
navigation.run()
st.caption("FinTech Churn Intelligence | Decision-support prototype | Human review required")
