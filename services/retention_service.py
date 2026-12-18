"""Risk cohort selection and validated retention lifecycle operations."""
import re

STATUS_LABELS = {"planned": "Pending", "in_progress": "In Progress", "completed": "Completed", "cancelled": "Cancelled"}
ACTION_TYPES = ["Personalized outreach", "Engagement follow-up", "Payment support", "Service follow-up"]


class RetentionService:
    def __init__(self, repository):
        self.repository = repository

    def risks(self, sources):
        sources = set(sources)
        if not sources <= {"historical_test", "live", "batch"}:
            raise ValueError("Unknown prediction source.")
        if "historical_test" in sources and len(sources) > 1:
            raise ValueError("Historical and current predictions must be viewed separately.")
        return self.repository.risk_records(sorted(sources))

    def create(self, prediction_id, action_type, notes, request_key):
        if action_type not in ACTION_TYPES:
            raise ValueError("Choose a supported action type.")
        self._notes(notes)
        if not isinstance(request_key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", request_key):
            raise ValueError("Invalid action request key.")
        if not isinstance(prediction_id, int) or prediction_id <= 0:
            raise ValueError("Choose a valid prediction ID.")
        return self.repository.create_action(prediction_id, action_type, notes, request_key)

    def update(self, action_id, label, notes, expected_updated_at):
        self._notes(notes)
        statuses = {label: status for status, label in STATUS_LABELS.items()}
        if label not in statuses:
            raise ValueError("Invalid action status.")
        return self.repository.update_action(action_id, statuses[label], notes, expected_updated_at)

    @staticmethod
    def _notes(notes):
        if not isinstance(notes, str) or len(notes) > 5000:
            raise ValueError("Notes must be text of at most 5,000 characters.")


def filter_risks(records, risks, regions, probability):
    return records.loc[records.risk_category.isin(risks) & records.region.isin(regions)
                       & records.churn_probability.between(*probability)].copy()
