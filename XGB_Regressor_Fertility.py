"""
Age-group fertility (birth rate) prediction using weighted NHANES + CDC data.

Builds survey-weighted predictors by age group (housing, education, BMI, activity,
alcohol, sedentary time, male testosterone), bridges MET_1/MET_2 metrics, joins
to CDC fertility rates, and trains an XGBoost model with SHAP interpretation.

Requires the MongoDB database from upload_nhanes.py and the helpers in API.py.
"""

from API import (
    get_weighted_cycle_averages,
    get_college_grad_proportion_female,
    get_weighted_tst_averages,
)
import pymongo
import pandas as pd
import numpy as np
from functools import reduce
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import xgboost as xgb
import shap
import matplotlib.pyplot as plt

MONGO_URI = "mongodb://localhost:27017/"
DATABASE_NAME = "fertility_economics"

client = pymongo.MongoClient(MONGO_URI)
db = client[DATABASE_NAME]
nhanes_collection = db["nhanes_responses"]


def merge_met_1_and_met_2(met1_df: pd.DataFrame, met2_df: pd.DataFrame, return_ratio: bool = False):
    """
    Bridges MET_1 and MET_2 into a single continuous MET series using a quadratic fit
    on MET_1 to scale the transition point.
    """
    if met1_df.empty and met2_df.empty:
        result = pd.DataFrame(columns=["cycle_year", "MET"])
        return (result, 1.0) if return_ratio else result

    if met1_df.empty:
        result = met2_df[["cycle_year", "MET_2_weighted_avg"]].rename(columns={"MET_2_weighted_avg": "MET"})
        return (result, 1.0) if return_ratio else result

    if met2_df.empty:
        result = met1_df[["cycle_year", "MET_1_weighted_avg"]].rename(columns={"MET_1_weighted_avg": "MET"})
        return (result, 1.0) if return_ratio else result

    coeff = np.polyfit(met1_df["cycle_year"], met1_df["MET_1_weighted_avg"], deg=2)
    start_year = met2_df["cycle_year"].iloc[0]
    pred_at_start = np.polyval(coeff, start_year)
    met2_start = met2_df["MET_2_weighted_avg"].iloc[0]
    ratio = met2_start / pred_at_start if pred_at_start != 0 else 1.0

    met1_scaled = met1_df.copy()
    met1_scaled["MET_1_weighted_avg"] *= ratio
    met1_scaled = met1_scaled[["cycle_year", "MET_1_weighted_avg"]].rename(columns={"MET_1_weighted_avg": "MET"})
    met2_renamed = met2_df[["cycle_year", "MET_2_weighted_avg"]].rename(columns={"MET_2_weighted_avg": "MET"})

    merged = pd.concat([met1_scaled, met2_renamed], ignore_index=True)
    merged = merged.sort_values("cycle_year").reset_index(drop=True)

    return (merged, ratio) if return_ratio else merged


if __name__ == "__main__":
    age_groups = [
        (15, 19, "15-19 Years"),
        (20, 24, "20-24 Years"),
        (25, 29, "25-29 Years"),
        (30, 34, "30-34 Years"),
        (35, 39, "35-39 Years"),
    ]

    variables = [
        {"name": "depression", "column": "depression", "mec_weight": False, "removal_type": 0},
        {"name": "alcohol", "column": "alcohol", "mec_weight": False, "removal_type": 0},
        {"name": "BMI", "column": "BMXBMI", "mec_weight": True, "removal_type": 0},
        {"name": "Housing", "column": "HOQ065_recoded", "mec_weight": False, "removal_type": 7},
        {"name": "Sedentary Hours", "column": "PAD680", "mec_weight": False, "removal_type": 7777},
        {"name": "poverty_ratio", "column": "INDFMPIR", "mec_weight": False, "removal_type": 0},
    ]

    all_dfs = []

    for age_min, age_max, fert_label in age_groups:
        df_list = []

        for v in variables:
            temp = get_weighted_cycle_averages(
                column=v["column"],
                mec_weight=v["mec_weight"],
                removal_type=v["removal_type"],
                age_min=age_min,
                age_max=age_max,
            )
            temp = temp.rename(columns={f"{v['column']}_weighted_avg": v["name"]})
            df_list.append(temp[["cycle_year", v["name"]]])

        edu_df = get_college_grad_proportion_female(age_min=age_min, age_max=age_max)
        if edu_df.empty or "college_grad_weighted_avg" not in edu_df.columns:
            if df_list:
                base = df_list[0][["cycle_year"]].copy()
                base["college_grad"] = np.nan
                df_list.append(base)
        else:
            edu_df = edu_df.rename(columns={"college_grad_weighted_avg": "college_grad"})
            df_list.append(edu_df[["cycle_year", "college_grad"]])

        tst_list = get_weighted_tst_averages(
            collection=nhanes_collection,
            age_min=age_min,
            age_max=age_max,
            gender=1,
        )
        if tst_list:
            tst_df = pd.DataFrame(tst_list).rename(
                columns={"cycle": "cycle_year", "weightedAverageTST": "Male Testosterone"}
            )
            df_list.append(tst_df[["cycle_year", "Male Testosterone"]])

        met1 = get_weighted_cycle_averages("MET_1", mec_weight=False, removal_type=0,
                                           age_min=age_min, age_max=age_max)
        met2 = get_weighted_cycle_averages("MET_2", mec_weight=False, removal_type=0,
                                           age_min=age_min, age_max=age_max)
        met_merged = merge_met_1_and_met_2(met1, met2)
        df_list.append(met_merged)

        group_df = reduce(lambda left, right: pd.merge(left, right, on="cycle_year", how="outer"), df_list)
        group_df["age_group"] = fert_label
        all_dfs.append(group_df)

    nhanes_df = pd.concat(all_dfs, ignore_index=True)

    fertility_collection = db["fertility_rates"]
    fertility_df = pd.DataFrame(list(fertility_collection.find({
        "age_group": {"$in": [g[2] for g in age_groups]}
    })))
    fertility_df = fertility_df[["year", "age_group", "birth_rate"]].rename(columns={"year": "cycle_year"})

    final_df = pd.merge(nhanes_df, fertility_df, on=["cycle_year", "age_group"], how="inner")
    print(f"Final modeling dataset: {final_df.shape[0]} rows")

    X = final_df.drop(columns=["cycle_year", "age_group", "birth_rate"])
    y = final_df["birth_rate"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=25, shuffle=True, stratify=final_df["age_group"]
    )

    model = xgb.XGBRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        reg_lambda=5.0,
        reg_alpha=1.0,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=25,
        early_stopping_rounds=20,
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    print(f"Train R²: {r2_score(y_train, model.predict(X_train)):.3f} | "
          f"MAE: {mean_absolute_error(y_train, model.predict(X_train)):.3f}")
    print(f"Test  R²: {r2_score(y_test, model.predict(X_test)):.3f} | "
          f"MAE: {mean_absolute_error(y_test, model.predict(X_test)):.3f}")

    importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nFeature importance:")
    print(importance.round(4))

    # Actual vs predicted
    plt.figure(figsize=(10, 6))
    colors = ["blue", "orange", "green", "red", "purple"]
    for i, (_, group) in enumerate(final_df.groupby("age_group")):
        group = group.sort_values("cycle_year")
        plt.scatter(
            group["birth_rate"],
            model.predict(X.loc[group.index]),
            label=group["age_group"].iloc[0],
            alpha=0.7,
            color=colors[i],
        )
    lims = [final_df["birth_rate"].min(), final_df["birth_rate"].max()]
    plt.plot(lims, lims, "k--", label="Perfect Prediction")
    plt.xlabel("Actual Birth Rate")
    plt.ylabel("Predicted Birth Rate")
    plt.title("Actual vs Predicted Birth Rate by Age Group")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # SHAP
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    shap.summary_plot(shap_values, X_test, plot_type="dot", show=False)
    plt.title("SHAP Summary: Feature Impact on Birth Rate")
    plt.tight_layout()
    plt.show()