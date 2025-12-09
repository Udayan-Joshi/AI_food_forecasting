import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import MODEL_PATH, ENCODER_PATH

os.makedirs("models", exist_ok=True)


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["date"])
    df = df.dropna()
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["dayofweek"] = df["date"].dt.weekday
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    return df


def build_pipeline(df: pd.DataFrame) -> Pipeline:
    numeric_features = ["temperature", "dayofweek", "month", "day", "is_holiday", "is_event"]
    categorical_features = ["menu_item"]

    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )

    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipe


def train_model(csv_path: str = "data/sales_data.csv"):
    df = load_data(csv_path)
    df = add_time_features(df)

    X = df[[
        "date", "menu_item", "temperature",
        "is_holiday", "is_event", "dayofweek", "month", "day"
    ]].copy()
    y = df["qty_sold"]

    # we don't feed raw date into model; we already derived components
    X = X.drop(columns=["date"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=True, random_state=42
    )

    pipe = build_pipeline(df)

    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    mape = mean_absolute_percentage_error(y_test, y_pred)
    print(f"Test MAPE: {mape:.3f} -> Accuracy ≈ {100*(1-mape):.2f}%")

    joblib.dump(pipe, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

    # for convenience, store feature columns order
    feature_info = {
        "numeric_features": ["temperature", "dayofweek", "month", "day", "is_holiday", "is_event"],
        "categorical_features": ["menu_item"]
    }
    joblib.dump(feature_info, ENCODER_PATH)
    print(f"Saved feature metadata to {ENCODER_PATH}")


def make_single_prediction(
        model: Pipeline,
        date: datetime,
        menu_item: str,
        temperature: float,
        is_holiday: int,
        is_event: int
):
    dow = date.weekday()
    month = date.month
    day = date.day

    row = pd.DataFrame([{
        "menu_item": menu_item,
        "temperature": temperature,
        "is_holiday": is_holiday,
        "is_event": is_event,
        "dayofweek": dow,
        "month": month,
        "day": day
    }])

    qty_pred = model.predict(row)[0]
    return max(0, float(qty_pred))


if __name__ == "__main__":
    train_model()
