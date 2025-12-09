from datetime import datetime
from typing import Dict

import joblib
import pandas as pd

from config import MODEL_PATH, ENCODER_PATH, INGREDIENT_MAP_PATH
from ml_pipeline import make_single_prediction

# Load model and supporting data once at import time
model = joblib.load(MODEL_PATH)
feature_info = joblib.load(ENCODER_PATH)
ingredient_df = pd.read_csv(INGREDIENT_MAP_PATH)


def compute_ingredients(demand_dict: Dict[str, float]) -> pd.DataFrame:
    """
    demand_dict: {menu_item: predicted_qty}
    returns: aggregated ingredient requirements as DataFrame
    """
    df = ingredient_df.copy()
    df = df[df["menu_item"].isin(demand_dict.keys())].copy()
    df["predicted_qty"] = df["menu_item"].map(demand_dict)
    df["required_amount"] = df["predicted_qty"] * df["qty_per_unit"]

    agg = df.groupby("ingredient", as_index=False)["required_amount"].sum()
    return agg


def forecast_for_day(
    date_str: str,
    menu_items,
    temperature: float,
    is_holiday: bool,
    is_event: bool,
):
    """
    High-level helper: takes form input and returns
    (demand_by_item dict, ingredient_df DataFrame)
    """
    dt = datetime.strptime(date_str, "%Y-%m-%d").date()
    demand = {}

    for item in menu_items:
        item = item.strip()
        if not item:
            continue

        qty = make_single_prediction(
            model=model,
            date=dt,
            menu_item=item,
            temperature=temperature,
            is_holiday=int(is_holiday),
            is_event=int(is_event),
        )
        demand[item] = qty

    ingredients = compute_ingredients(demand)

    # rounded dict for template
    demand_rounded = {k: round(v, 2) for k, v in demand.items()}
    return demand_rounded, ingredients


def chatbot_answer(question: str) -> str:
    q = question.lower()

    if "waste" in q:
        return (
            "The system reduces waste by forecasting menu-wise demand and then "
            "calculating optimal ingredient quantities using recipe mappings and shelf-life. "
            "That helps avoid over-preparation and unsold food."
        )

    if "accuracy" in q:
        return (
            "We measure forecast quality using Mean Absolute Percentage Error (MAPE). "
            "The current design target is at least 85% demand prediction accuracy."
        )

    if "how many plates" in q or "demand" in q:
        return (
            "For exact demand numbers, use the forecast form above with your date, "
            "expected weather, and holiday/event flags."
        )

    return (
        "I can answer questions about forecasting, waste reduction, and KPIs. "
        "Try asking: 'How does the model reduce waste?' or 'How is accuracy measured?'."
    )
