"""Individual previews and explicit persistence of an input snapshot."""
import hashlib
import json
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from ui.prediction_common import service, limitation, show_failure, eligible_ids
from ui.components import kpis, percent, notice
from ui.data import overview_data


def render():
    st.title("Single Prediction")
    try:
        with st.spinner("Loading saved model..."):
            predictor = service()
    except (OSError, ValueError) as exc:
        show_failure(exc)
        return
    limitation(predictor.model_service)
    mode = st.radio("Input method", ["Existing customer", "Manual features"], horizontal=True)
    with st.form("single_input"):
        if mode == "Existing customer":
            customer_id = st.text_input("Customer ID")
            features = None
        else:
            st.caption("Enter the exact 14 configured model features. The optional tracking ID is not a model feature.")
            features = {}
            columns = st.columns(2)
            for index, name in enumerate(predictor.model_service.features):
                with columns[index % 2]:
                    if name in predictor.validator.categories:
                        features[name] = st.selectbox(name, predictor.validator.categories[name])
                    elif name in predictor.validator.binary_features:
                        features[name] = st.selectbox(name, [0, 1])
                    elif name in predictor.validator.integer_features:
                        features[name] = st.number_input(name, min_value=0, value=0, step=1)
                    else:
                        features[name] = st.number_input(name, min_value=0.0, value=0.0, step=100.0)
            customer_id = st.text_input("Optional existing customer ID for saving")
        submitted = st.form_submit_button("Generate prediction")
    if submitted:
        st.session_state.pop("single_preview", None)
        try:
            with st.spinner("Generating estimate..."):
                if mode == "Existing customer":
                    record = predictor._repository().get_customer(customer_id)
                    if record is None:
                        raise ValueError("Customer ID was not found.")
                    result = predictor.predict_manual(record)
                else:
                    record = dict(features)
                    if customer_id:
                        record["customer_id"] = customer_id
                    result = predictor.predict_manual(record)
                st.session_state.single_preview = (record, result)
        except (ValueError, SQLAlchemyError) as exc:
            show_failure(exc)
    if "single_preview" not in st.session_state:
        return
    record, result = st.session_state.single_preview
    st.subheader("Last submitted prediction")
    st.caption("Saving applies to the submitted input snapshot below, not unsent changes in the form.")
    row = result.iloc[0]
    kpis([("Churn probability", percent(row.churn_probability), "Estimated probability"),
          ("Predicted class", str(row.predicted_churn), "1 = churn, 0 = no churn"),
          ("Risk category", row.risk_category, "Configured thresholds")])
    st.write(f"Recommended action: {row.recommended_action}")
    with st.expander("Submitted inputs"):
        st.json(record)
    if "customer_id" not in record:
        st.caption("Preview only. Supply a valid existing customer ID to enable saving.")
        return
    confirmed = st.checkbox("I confirm saving this submitted prediction to the linked customer", key="single_confirm_" + hashlib.sha256(json.dumps(record, sort_keys=True, default=str).encode()).hexdigest())
    if st.button("Save prediction", disabled=not confirmed):
        try:
            with st.spinner("Validating customer and saving..."):
                saved = predictor.predict_manual(record, save=True)
                st.session_state.single_preview = (record, saved)
                overview_data.clear()
            notice("Prediction saved", f"Prediction ID: {saved.prediction_id.iloc[0]}. Repeated identical submissions reuse the existing record.")
        except (ValueError, SQLAlchemyError) as exc:
            show_failure(exc)
