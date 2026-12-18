"""Human-managed retention workflow; completion is not a churn outcome."""
import uuid
import pandas as pd
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from services.retention_service import STATUS_LABELS, ACTION_TYPES
from ui.risk_intelligence import retention_service, risk_selector, risk_data
from ui.components import kpis, number, percent, notice


def render():
    st.title("Retention Management")
    notice("Action tracking, not outcome attribution", "Completed means the action was marked finished. Without follow-up outcome data, it does not demonstrate that churn was prevented. Creating a record does not send outreach.")
    try:
        service = retention_service()
        actions = service.repository.actions()
    except (SQLAlchemyError, ValueError):
        notice("Retention data unavailable", "Check MySQL and run the retention migration if required.")
        return
    if "retention_message" in st.session_state:
        notice("Action saved", st.session_state.pop("retention_message"))
    completed = int((actions.status == "completed").sum())
    kpis([(label, number((actions.status == status).sum()), "All action records") for status, label in STATUS_LABELS.items()])
    st.metric("Completion rate", percent(completed / len(actions)) if len(actions) else "N/A")
    st.caption("Completed actions / all actions, including cancelled actions. This is a workflow rate, not retention effectiveness.")
    st.subheader("Create an action for a prediction")
    try:
        predictions = risk_selector("retention")
    except (SQLAlchemyError, ValueError):
        notice("Predictions unavailable", "Refresh after checking the database.")
        return
    customer = st.text_input("Customer ID to select a prediction", key="action_customer")
    candidates = predictions.loc[predictions.customer_id == customer] if customer else predictions.iloc[:0]
    if candidates.empty:
        st.caption("Enter a customer ID with a prediction in the selected cohort.")
    else:
        st.dataframe(candidates[["prediction_id", "customer_id", "prediction_source", "risk_category", "recommended_action"]], hide_index=True)
        if "action_request_key" not in st.session_state:
            st.session_state.action_request_key = uuid.uuid4().hex
        with st.form("create_action"):
            prediction_id = st.selectbox("Selected prediction", candidates.prediction_id.tolist())
            kind = st.selectbox("Action type", ACTION_TYPES)
            notes = st.text_area("Action notes", max_chars=5000)
            confirmed = st.checkbox("Create a Pending action for this selected prediction")
            create = st.form_submit_button("Create retention action")
        if create:
            if not confirmed:
                notice("Confirmation required", "Confirm the selected prediction before creating an action.")
            else:
                try:
                    action_id = service.create(int(prediction_id), kind, notes, st.session_state.action_request_key)
                    st.session_state.action_request_key = uuid.uuid4().hex
                    st.session_state.retention_message = f"Action {action_id} is Pending."
                    st.rerun()
                except (ValueError, SQLAlchemyError) as exc:
                    notice("Action not created", str(exc) if isinstance(exc, ValueError) else "Database write failed. Refresh and retry.")
    st.subheader("Action register")
    if actions.empty:
        notice("No retention actions", "Create an action for a selected prediction to begin tracking work.")
        return
    shown = actions.copy()
    shown["status"] = shown.status.map(STATUS_LABELS)
    st.caption("All timestamps are UTC. Source labels distinguish historical evaluation records from application predictions.")
    st.dataframe(shown, hide_index=True, width="stretch")
    action_id = st.selectbox("Action to update", actions.action_id.tolist())
    row = actions.loc[actions.action_id == action_id].iloc[0]
    snapshot_key = f"retention_edit_{action_id}"
    if snapshot_key not in st.session_state:
        st.session_state[snapshot_key] = row.to_dict()
    if st.button("Reload selected action"):
        st.session_state[snapshot_key] = row.to_dict()
    snapshot = st.session_state[snapshot_key]
    version = str(snapshot["updated_at"])
    with st.form(f"update_action_{action_id}_{version}"):
        status = st.selectbox("Status", list(STATUS_LABELS.values()), index=list(STATUS_LABELS).index(snapshot["status"]))
        notes = st.text_area("Update notes", value=snapshot["notes"] or "", max_chars=5000)
        update = st.form_submit_button("Save status and notes")
    st.caption("Pending may move to In Progress, Completed or Cancelled. In Progress may finish or cancel. Terminal actions cannot be reopened; their notes remain editable.")
    if update:
        try:
            timestamp = None if pd.isna(snapshot["updated_at"]) else pd.Timestamp(snapshot["updated_at"]).to_pydatetime()
            service.update(int(action_id), status, notes, timestamp)
            st.session_state.pop(snapshot_key, None)
            st.session_state.retention_message = f"Action {action_id} updated to {status}."
            st.rerun()
        except (ValueError, SQLAlchemyError) as exc:
            notice("Action not updated", str(exc) if isinstance(exc, ValueError) else "Database write failed. Refresh and retry.")
