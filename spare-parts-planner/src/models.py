import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix

DEMAND_FEATURES = [
    "demand_lag_1", "demand_lag_3", "demand_lag_6", "rolling_demand_mean",
    "rolling_demand_std", "lagged_closing_inventory", "rolling_inventory_mean",
    "rolling_inventory_std", "inventory_turnover_proxy", "estimated_demand_during_lead_time",
    "month", "month_sin", "month_cos", "lead_time_days", "flight_cycles",
    "part_class", "location_id",
]


def train_demand_model(featured):
    train = featured[featured["period_start_date"] < "2023-01-01"]
    test = featured[featured["period_start_date"] >= "2023-01-01"]
    numeric = [c for c in DEMAND_FEATURES if c not in ("part_class", "location_id")]
    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["part_class", "location_id"]),
    ])
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(n_estimators=150, random_state=42, min_samples_leaf=2, n_jobs=-1)),
    ])
    model.fit(train[DEMAND_FEATURES], train["demand_next_month"])
    pred = np.maximum(model.predict(test[DEMAND_FEATURES]), 0)
    actual = test["demand_next_month"].to_numpy()
    mae = mean_absolute_error(actual, pred)
    rmse = mean_squared_error(actual, pred) ** 0.5
    mask = actual != 0
    mape = float(np.mean(np.abs((actual[mask] - pred[mask]) / actual[mask])) * 100) if mask.any() else None
    test_result = test.copy()
    test_result["forecast"] = pred
    return model, {"MAE": mae, "RMSE": rmse, "MAPE": mape}, test_result


def train_stockout_model(featured):
    train = featured[featured["period_start_date"] < "2023-01-01"]
    test = featured[featured["period_start_date"] >= "2023-01-01"]
    if len(train) < 100 or train["stockout_next_period"].nunique() < 2:
        raise ValueError("Insufficient stockout training records or only one target class exists.")
    numeric = [c for c in DEMAND_FEATURES if c not in ("part_class", "location_id")]
    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["part_class", "location_id"]),
    ])
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(n_estimators=180, class_weight="balanced", random_state=42, min_samples_leaf=2, n_jobs=-1)),
    ])
    model.fit(train[DEMAND_FEATURES], train["stockout_next_period"].astype(int))
    prob = model.predict_proba(test[DEMAND_FEATURES])
    classes = list(model.named_steps["model"].classes_)
    positive_index = classes.index(1) if 1 in classes else 0
    probabilities = prob[:, positive_index]
    pred = (probabilities >= 0.5).astype(int)
    actual = test["stockout_next_period"].astype(int).to_numpy()
    metrics = {
        "Precision": precision_score(actual, pred, zero_division=0),
        "Recall": recall_score(actual, pred, zero_division=0),
        "F1": f1_score(actual, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(actual, probabilities) if len(np.unique(actual)) > 1 else None,
        "PR-AUC": average_precision_score(actual, probabilities) if len(np.unique(actual)) > 1 else None,
        "Confusion Matrix": confusion_matrix(actual, pred).tolist(),
    }
    test_result = test.copy()
    test_result["stockout_probability"] = probabilities
    return model, metrics, test_result
