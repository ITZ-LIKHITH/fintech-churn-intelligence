"""Filtered descriptive analytics for the full customer dataset."""
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from services.analytics_service import FILTER_COLUMNS, filter_customers, summary, analysis_groups, customer_csv
from ui.data import analytics_customers
from ui.components import kpis, number, percent, notice, bar_chart

LABELS = {"region": "Region", "employment_type": "Employment type", "app_plan": "App plan",
          "age_band": "Age (years)", "tenure_band": "Account tenure (months)",
          "failed_payments_6m": "Failed payments in 6 months", "support_tickets_6m": "Support tickets in 6 months",
          "inactivity_band": "Days since last login", "has_savings_goal": "Savings goal", "auto_save_enabled": "Auto-save"}


def rate_panel(groups, column, title):
    data = groups[column]
    with st.container(border=True):
        st.markdown(f"#### {title}")
        figure = bar_chart(data, column, "churn_rate", labels={column: LABELS[column], "churn_rate": "Observed churn rate"})
        figure.update_traces(customdata=data[["customers", "churned"]].to_numpy(),
                              text=[f"n={count:,}" for count in data.customers], textposition="outside",
                              hovertemplate="%{x}<br>Churn rate: %{y:.2%}<br>Customers: %{customdata[0]:,}<br>Churned: %{customdata[1]:,}<extra></extra>")
        figure.update_yaxes(tickformat=".0%")
        st.plotly_chart(figure, width="stretch", key=f"analytics_{column}")
        display = data.rename(columns={column: LABELS[column], "customers": "Customers", "churned": "Churned", "churn_rate": "Churn rate"}).copy()
        display["Churn rate"] = display["Churn rate"].map(percent)
        st.dataframe(display, hide_index=True, width="stretch")


def render():
    st.caption("PORTFOLIO INTELLIGENCE / CUSTOMER ANALYTICS")
    st.title("Customer Analytics")
    st.write("Explore observed historical churn across the full customer dataset. These are actual churn_90d outcomes, not model predictions or the 20,000-customer test cohort.")
    st.caption("Associations are descriptive and do not establish causation. Small groups can have unstable churn rates; compare sample counts alongside percentages.")
    if st.button("Refresh customer data", key="refresh_analytics"):
        analytics_customers.clear()
    try:
        with st.spinner("Loading customer analytics from MySQL..."):
            customers = analytics_customers()
    except (SQLAlchemyError, ValueError, OSError):
        notice("Customer data unavailable", "Check the MySQL connection and local configuration, then refresh customer data.")
        return
    if customers.empty:
        notice("No customer data", "Import the cleaned customer dataset before using analytics.")
        return
    st.caption("Database reads are cached for up to 60 seconds. Refresh to retrieve current records.")
    selections = {}
    for container, column in zip(st.columns(3), FILTER_COLUMNS):
        with container:
            options = sorted(customers[column].dropna().unique().tolist())
            selections[column] = st.multiselect(LABELS[column], options, default=options, key=f"filter_{column}")
    st.caption("All values are selected initially. Clearing a filter selects no customers. Filters apply to every chart, table and download below.")
    selected = filter_customers(customers, selections)
    stats = summary(selected)
    kpis([("Filtered customers", number(stats["count"]), f"From {len(customers):,} database customers"),
          ("Observed churn", number(stats["churned"]), "Filtered customers with churn_90d = 1"),
          ("Actual historical churn rate", percent(stats["churn_rate"]) if stats["count"] else "N/A", "Denominator: filtered customers")])
    if selected.empty:
        notice("No matching customers", "Select at least one value in each filter or broaden the combination. No churn rate can be calculated for an empty selection.")
        st.dataframe(selected, hide_index=True)
        st.download_button("Download filtered customers (CSV)", customer_csv(selected), "filtered_customers.csv", "text/csv", disabled=True)
        return
    groups = analysis_groups(selected)
    st.subheader("Customer segments")
    for column in FILTER_COLUMNS:
        rate_panel(groups, column, f"Churn rate by {LABELS[column].lower()}")
    st.subheader("Age and account tenure")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Age distribution")
        st.plotly_chart(bar_chart(groups["age_band"], "age_band", "customers", labels={"age_band": "Age (years)", "customers": "Customers"}), width="stretch")
        st.caption("Age bands include all source values, including ages below 18 and above 64.")
        rate_panel(groups, "age_band", "Churn rate by age")
    with right:
        rate_panel(groups, "tenure_band", "Account tenure analysis")
    st.subheader("Activity and service experience")
    for column, title in [("failed_payments_6m", "Failed payment analysis"),
                          ("support_tickets_6m", "Support ticket analysis"),
                          ("inactivity_band", "Login inactivity analysis")]:
        rate_panel(groups, column, title)
    st.subheader("Savings features")
    left, right = st.columns(2)
    with left:
        rate_panel(groups, "has_savings_goal", "Savings goal analysis")
    with right:
        rate_panel(groups, "auto_save_enabled", "Auto-save analysis")
    st.subheader("Filtered customer records")
    st.caption(f"All {len(selected):,} matching records are included in this table and CSV. No sampling is applied.")
    st.dataframe(selected, hide_index=True, width="stretch", height=400)
    st.download_button("Download filtered customers (CSV)", customer_csv(selected), "filtered_customers.csv", "text/csv")
