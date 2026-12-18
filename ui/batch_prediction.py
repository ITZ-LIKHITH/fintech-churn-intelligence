from utils.csv_io import export_csv
"""Partial-validity CSV previews with explicit saving of linked customers."""
import hashlib
import pandas as pd
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from ui.prediction_common import service, limitation, show_failure, prepare_batch, eligible_ids
from ui.components import kpis, number, notice, bar_chart
from ui.data import overview_data


def render():
    st.title("Batch Prediction")
    try:
        predictor = service()
    except (OSError, ValueError) as exc:
        show_failure(exc)
        return
    limitation(predictor.model_service)
    template = pd.DataFrame(columns=["customer_id"] + predictor.model_service.features).to_csv(index=False)
    st.download_button("Download input template", template, "prediction_template.csv", "text/csv")
    st.caption("Template contains the 14 required features and optional customer_id. Omit the entire ID column for anonymous previews. If included, IDs must be nonempty and unique. Saving requires IDs already in MySQL.")
    upload = st.file_uploader("Upload customer CSV", type=["csv"])
    if upload is None:
        st.session_state.pop("batch_preview", None)
        return
    content = upload.getvalue()
    digest = hashlib.sha256(content).hexdigest()
    previous = st.session_state.get("batch_preview")
    if previous and previous["digest"] != digest:
        st.session_state.pop("batch_preview", None)
    if st.button("Validate and predict"):
        st.session_state.pop("batch_preview", None)
        try:
            with st.spinner("Validating rows and predicting valid records..."):
                preview = prepare_batch(content, predictor)
                preview["digest"] = digest
                st.session_state.batch_preview = preview
        except (ValueError, SQLAlchemyError) as exc:
            show_failure(exc)
    if "batch_preview" not in st.session_state:
        return
    preview = st.session_state.batch_preview
    if "batch_save_message" in st.session_state:
        notice("Predictions saved", st.session_state.pop("batch_save_message"))
    result = preview["predictions"]
    kpis([("Uploaded rows", number(preview["total"]), "Original CSV"),
          ("Valid rows", number(len(preview["valid"])), "Eligible for inference"),
          ("Rejected rows", number(len(preview["invalid"])), "Not predicted")])
    if len(preview["errors"]):
        st.subheader("Invalid rows and reasons")
        st.dataframe(preview["errors"], hide_index=True)
        st.dataframe(preview["invalid"], hide_index=True)
        st.download_button("Download validation errors", export_csv(preview["errors"]), "validation_errors.csv", "text/csv")
    if result.empty:
        notice("No valid rows", "Correct the rejected rows and upload the CSV again.")
        return
    distribution = result.groupby("risk_category").size().reset_index(name="customers")
    st.plotly_chart(bar_chart(distribution, "risk_category", "customers", risk=True), width="stretch")
    st.caption(f"{int(result.predicted_churn.sum()):,} of {len(result):,} valid records classified as churn. Distribution covers all valid upload rows.")
    risks = st.multiselect("Filter prediction results by risk", ["Low Risk", "Medium Risk", "High Risk"], default=["Low Risk", "Medium Risk", "High Risk"])
    filtered = result[result.risk_category.isin(risks)]
    st.dataframe(filtered, hide_index=True, width="stretch")
    st.download_button("Download filtered predictions", export_csv(filtered), "batch_predictions.csv", "text/csv")
    st.caption("Saving uses all valid rows linked to existing customers, regardless of the display filter. Unlinked IDs are excluded and reported.")
    confirmed = st.checkbox("I confirm saving valid predictions linked to existing MySQL customers", key=f"batch_confirm_{digest}")
    if st.button("Save linked predictions", disabled=not confirmed):
        try:
            with st.spinner("Checking customer links and saving..."):
                valid = preview["valid"]
                ids = eligible_ids(valid)
                mask = valid.customer_id.isin(ids) if "customer_id" in valid else pd.Series(False, index=valid.index)
                st.write(f"Linked rows: {int(mask.sum()):,}. Excluded unlinked rows: {int((~mask).sum()):,}.")
                if (~mask).any():
                    st.dataframe(valid.loc[~mask], hide_index=True)
                if mask.any():
                    saved = predictor.predict_batch(valid.loc[mask], save=True)
                    # Update the session preview to accurately reflect saved rows.
                    for column in ["prediction_id", "prediction_timestamp", "saved"]:
                        if column not in result:
                            result[column] = None
                        result.loc[mask.to_numpy(), column] = saved[column].to_numpy()
                    overview_data.clear()
                    st.session_state.batch_save_message = f"{len(saved):,} linked predictions saved. Identical retries reuse existing records."
                    st.rerun()
                else:
                    notice("Nothing saved", "No valid rows are linked to existing database customers.")
        except (ValueError, SQLAlchemyError) as exc:
            show_failure(exc)
