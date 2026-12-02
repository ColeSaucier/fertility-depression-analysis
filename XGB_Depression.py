"""
Individual-level depression score prediction using NHANES data.

Pulls raw individual records, bridges MET_1/MET_2 activity metrics, derives
sleep duration from bedtime/wake time, cleans invalid codes, and trains an
XGBoost regressor with SHAP for interpretation.

Requires the MongoDB database from upload_nhanes.py and the helpers in API.py.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import pymongo

from API import get_nhanes_data, get_weighted_cycle_averages
from XGB_Regressor_Fertility import merge_met_1_and_met_2

MONGO_URI = "mongodb://localhost:27017/"
DATABASE_NAME = "fertility_economics"

client = pymongo.MongoClient(MONGO_URI)
db = client[DATABASE_NAME]
nhanes_collection = db["nhanes_responses"]

INVALID_CODES = {
    "MET": [77777, 99999],
    "SLQ300": [77777, 99999],
    "HOQ065_recoded": [7, 9],
    "DMDMARTL": [77, 99],
    "SLQ050": [7, 9],
    "SMQ020": [7, 9],
    "college_grad": [7, 9],
    "PAD680": [7777, 9999],
}

AGE_MIN, AGE_MAX = 18, 55


def clean_nhanes_invalid_values(df: pd.DataFrame, invalid_dict: dict = INVALID_CODES) -> pd.DataFrame:
    """Replace known invalid codes with NaN."""
    df = df.copy()
    for col, codes in invalid_dict.items():
        if col in df.columns:
            df[col] = df[col].replace(codes, np.nan)
    return df


def hhmm_to_hours(t):
    if pd.isna(t) or t in ["", " ", "99999", "77777"]:
        return np.nan
    try:
        h, m = map(int, str(t).split(":"))
        return h + m / 60.0
    except Exception:
        return np.nan


# Fetch individual-level data
df_raw = pd.DataFrame(get_nhanes_data(
    collection=nhanes_collection,
    columns=[
        "depression", "RIDAGEYR", "RIAGENDR", "MET_1", "MET_2", "cycle_start_year",
        "BMXBMI", "alcohol", "HOQ065_recoded", "INDFMPIR", "PAD680",
        "DMDMARTL", "SMQ020", "SLQ050", "SLQ300", "SLQ310"
    ],
    filter_dict={"RIDAGEYR": [AGE_MIN, AGE_MAX]},
    limit=0
))

# Bridge MET_1 and MET_2 into a single continuous activity measure
met1 = get_weighted_cycle_averages("MET_1", mec_weight=False, removal_type=0,
                                   age_min=AGE_MIN, age_max=AGE_MAX)
met2 = get_weighted_cycle_averages("MET_2", mec_weight=False, removal_type=0,
                                   age_min=AGE_MIN, age_max=AGE_MAX)
_, scaling_ratio = merge_met_1_and_met_2(met1, met2, return_ratio=True)

if "MET_1" in df_raw.columns or "MET_2" in df_raw.columns:
    df_raw["MET"] = df_raw["MET_2"].fillna(df_raw["MET_1"] * scaling_ratio)
else:
    df_raw["MET"] = np.nan

df = clean_nhanes_invalid_values(df_raw)

# Derive sleep duration from bedtime and wake time
if "SLQ300" in df.columns and "SLQ310" in df.columns:
    for col in ["SLQ300", "SLQ310"]:
        df[col] = df[col].apply(lambda x: x.decode("utf-8").strip() if isinstance(x, bytes) else x)

    df["Bedtime"] = df["SLQ300"].apply(hhmm_to_hours)
    df["WakeTime"] = df["SLQ310"].apply(hhmm_to_hours)
    df["Sleep_Duration_Hours"] = df["WakeTime"] - df["Bedtime"]
    df["Sleep_Duration_Hours"] = df["Sleep_Duration_Hours"].apply(lambda x: x + 24 if x < 0 else x)
    df["Sleep_Duration_Hours"] = df["Sleep_Duration_Hours"].apply(lambda x: x - 12 if x > 12 else x)
else:
    df["Sleep_Duration_Hours"] = np.nan

df = df.dropna(subset=["depression"])

if "DMDMARTL" in df.columns:
    df = pd.get_dummies(df, columns=["DMDMARTL"], prefix="marital", dtype=int)

rename_map = {
    "BMXBMI": "BMI",
    "alcohol": "Alcohol Use",
    "HOQ065_recoded": "Permanent Housing",
    "INDFMPIR": "Poverty Income Ratio",
    "PAD680": "Sedentary Hours",
    "MET": "Physical Activity",
    "SLQ050": "Sleeping Problems",
    "Sleep_Duration_Hours": "Sleep Duration (hrs)",
    "SMQ020": "Smoking",
}

marital_map = {
    "marital_1.0": "Married",
    "marital_2.0": "Widowed",
    "marital_3.0": "Divorced",
    "marital_4.0": "Separated",
    "marital_5.0": "Never Married",
    "marital_6.0": "Living with Partner",
}

df = df.rename(columns={**rename_map, **marital_map})

base_features = [
    "BMI", "Alcohol Use", "Permanent Housing", "Poverty Income Ratio",
    "Sedentary Hours", "Physical Activity"
]
extra_features = [c for c in ["Smoking", "Sleeping Problems", "Sleep Duration (hrs)"] if c in df.columns]
marital_features = [c for c in df.columns if c in marital_map.values()]
feature_cols = base_features + extra_features + marital_features

X = df[feature_cols].copy()
y = df["depression"]

for col in X.columns:
    if X[col].dtype == "object":
        X[col] = pd.to_numeric(X[col], errors="coerce")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

model = xgb.XGBRegressor(
    n_estimators=400,
    max_depth=4,
    learning_rate=0.03,
    reg_lambda=8.0,
    reg_alpha=1.0,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    early_stopping_rounds=30
)

model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

print(f"Train R²: {r2_score(y_train, model.predict(X_train)):.3f} | "
      f"MAE: {mean_absolute_error(y_train, model.predict(X_train)):.3f}")
print(f"Test  R²: {r2_score(y_test, model.predict(X_test)):.3f} | "
      f"MAE: {mean_absolute_error(y_test, model.predict(X_test)):.3f}")

importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nFeature importance:")
print(importance.round(4))

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values, X_test, plot_type="dot", show=False)
plt.title("SHAP Summary: Drivers of Individual Depression Scores")
plt.tight_layout()
plt.show()
