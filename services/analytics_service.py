"""Read-only customer analytics; churn means observed churn_90d, not predictions."""
import pandas as pd
from sqlalchemy import text

FILTER_COLUMNS = ("region", "employment_type", "app_plan")


def load_customers(engine):
    with engine.connect() as connection:
        return pd.read_sql(text("SELECT * FROM customers ORDER BY customer_id"), connection)


def filter_customers(customers, selections):
    """Omitted filters mean all values; an explicit empty selection means no rows."""
    mask = pd.Series(True, index=customers.index)
    for name, values in selections.items():
        if name not in FILTER_COLUMNS:
            raise ValueError(f"Unsupported filter: {name}")
        mask &= customers[name].isin(values)
    return customers.loc[mask].copy()


def summary(customers):
    count = len(customers)
    churned = int(customers.churn_90d.sum())
    return {"count": count, "churned": churned,
            "churn_rate": churned / count if count else None}


def group_churn(customers, column):
    return (customers.groupby(column, observed=True, dropna=False)["churn_90d"]
            .agg(customers="size", churned="sum", churn_rate="mean").reset_index())


def analysis_groups(customers):
    data = customers.copy()
    data["age_band"] = pd.cut(data.age, [-1, 17, 24, 34, 44, 54, 64, float("inf")],
                              labels=["0-17", "18-24", "25-34", "35-44", "45-54", "55-64", "65+"])
    data["tenure_band"] = pd.cut(data.account_tenure_months, [-1, 6, 12, 24, 36, 48, float("inf")],
                                 labels=["0-6", "7-12", "13-24", "25-36", "37-48", "49+"])
    data["inactivity_band"] = pd.cut(data.days_since_last_login, [-1, 7, 30, 60, 90, 180, float("inf")],
                                     labels=["0-7", "8-30", "31-60", "61-90", "91-180", "181+"])
    for column in ["has_savings_goal", "auto_save_enabled"]:
        data[column] = data[column].map({0: "No", 1: "Yes"})
    columns = ["region", "employment_type", "app_plan", "age_band", "tenure_band",
               "failed_payments_6m", "support_tickets_6m", "inactivity_band",
               "has_savings_goal", "auto_save_enabled"]
    return {column: group_churn(data, column) for column in columns}


def customer_csv(customers):
    from utils.csv_io import export_csv
    return export_csv(customers)
