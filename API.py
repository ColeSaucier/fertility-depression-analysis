#Mongo API and Data Vizualization (For Question of Testosterone Decline)
#*Spoiler its not real
import pymongo
import pandas as pd
from typing import Optional, List, Dict
from pymongo.collection import Collection
import matplotlib.pyplot as plt
import seaborn as sns

# MongoDB connection (local by default)
MONGO_URI = "mongodb://localhost:27017/"
DATABASE_NAME = "fertility_economics"

client = pymongo.MongoClient(MONGO_URI)
db = client[DATABASE_NAME]

nhanes_collection = db["nhanes_responses"]
fertility_collection = db["fertility_rates"]
scf_collection = db["scf_homeownership_metrics"]


def get_weighted_tst_averages(
    collection: Collection,
    age_min: int = 18,
    age_max: int = 40,
    gender: Optional[int] = 1,            # 1 = Male, 2 = Female, None = Both
    cycles: Optional[List[str]] = None    # e.g. ["2011", "2021"] or None for all
) -> List[Dict]:
    """
    Returns survey-weighted mean total testosterone by NHANES cycle.
    2021 uses the pre-pandemic weight (WTPH2YR); all other cycles use WTMEC2YR.
    """
    match_conditions = {
        "RIDAGEYR": {"$gte": age_min, "$lte": age_max},
        "LBXTST": {"$ne": None}
    }
    if gender is not None:
        match_conditions["RIAGENDR"] = gender
    if cycles:
        match_conditions["cycle_start_year"] = {"$in": cycles}

    pipeline = [
        {"$match": match_conditions},
        {"$addFields": {
            "weight": {
                "$cond": [
                    {"$eq": ["$cycle_start_year", "2021"]},
                    "$WTPH2YR",
                    "$WTMEC2YR"
                ]
            }
        }},
        {"$match": {"weight": {"$ne": None}}},
        {"$group": {
            "_id": "$cycle_start_year",
            "sumWeightedTST": {"$sum": {"$multiply": ["$LBXTST", "$weight"]}},
            "sumWeights": {"$sum": "$weight"},
            "unweightedN": {"$sum": 1}
        }},
        {"$project": {
            "cycle": "$_id",
            "weightedAverageTST": {
                "$cond": [
                    {"$gt": ["$sumWeights", 0]},
                    {"$divide": ["$sumWeightedTST", "$sumWeights"]},
                    None
                ]
            },
            "unweightedN": 1,
            "_id": 0
        }},
        {"$sort": {"cycle": 1}}
    ]
    return list(collection.aggregate(pipeline))


def get_weighted_cycle_averages(
    column: str,
    mec_weight: bool = False,
    removal_type: int = 7,
    additional_removes: Optional[List] = None,
    age_min: int = 0,
    age_max: int = 120
) -> pd.DataFrame:
    """
    Returns survey-weighted averages of a single NHANES column by cycle.
    Handles 2019 pre-pandemic weights and common invalid codes.
    """
    if additional_removes is None:
        additional_removes = []

    if removal_type == 0:
        invalid_values = []
    else:
        removal_map = {
            7: [7, 9, "."],
            77: [77, 99, "."],
            7777: [7777, 9999, "."],
        }
        invalid_values = removal_map.get(removal_type, [removal_type]) + additional_removes

    base_weight = "WTMEC2YR" if mec_weight else "WTINT2YR"
    prp_weight = "WTMECPRP" if mec_weight else "WTINTPRP"

    pipeline = [
        {"$match": {
            "RIDAGEYR": {"$gte": age_min, "$lte": age_max},
            column: {"$exists": True, "$ne": None}
        }},
        {"$addFields": {
            "final_weight": {
                "$ifNull": [
                    {"$cond": {
                        "if": {"$or": [
                            {"$eq": ["$cycle_start_year", "2019"]},
                            {"$eq": ["$cycle_start_year", 2019]}
                        ]},
                        "then": f"${prp_weight}",
                        "else": None
                    }},
                    f"${base_weight}"
                ]
            }
        }},
        {"$addFields": {
            "final_weight": {
                "$cond": {
                    "if": {"$in": [f"${column}", invalid_values]},
                    "then": 0,
                    "else": "$final_weight"
                }
            }
        }},
        {"$group": {
            "_id": "$cycle_start_year",
            "weighted_sum": {"$sum": {"$multiply": ["$final_weight", f"${column}"]}},
            "total_weight": {"$sum": "$final_weight"},
            "sample_size": {"$sum": 1}
        }},
        {"$addFields": {
            column: {
                "$cond": {
                    "if": {"$gt": ["$total_weight", 0]},
                    "then": {"$divide": ["$weighted_sum", "$total_weight"]},
                    "else": None
                }
            }
        }},
        {"$addFields": {
            "cycle_year": {
                "$switch": {
                    "branches": [
                        {"case": {"$eq": ["$_id", "1999"]}, "then": 2000},
                        {"case": {"$eq": ["$_id", "2001"]}, "then": 2002},
                        {"case": {"$eq": ["$_id", "2003"]}, "then": 2004},
                        {"case": {"$eq": ["$_id", "2005"]}, "then": 2006},
                        {"case": {"$eq": ["$_id", "2007"]}, "then": 2008},
                        {"case": {"$eq": ["$_id", "2009"]}, "then": 2010},
                        {"case": {"$eq": ["$_id", "2011"]}, "then": 2012},
                        {"case": {"$eq": ["$_id", "2013"]}, "then": 2014},
                        {"case": {"$eq": ["$_id", "2015"]}, "then": 2016},
                        {"case": {"$eq": ["$_id", "2017"]}, "then": 2018},
                        {"case": {"$eq": ["$_id", "2019"]}, "then": 2019},
                        {"case": {"$eq": ["$_id", "2021"]}, "then": 2022},
                    ],
                    "default": {
                        "$convert": {
                            "input": {"$substr": ["$_id", 0, 4]},
                            "to": "double",
                            "onError": None,
                            "onNull": None
                        }
                    }
                }
            }
        }},
        {"$project": {
            "cycle": "$_id",
            "cycle_year": 1,
            column: 1,
            "total_weight": 1,
            "sample_size": 1,
            "_id": 0
        }},
        {"$sort": {"cycle_year": 1}}
    ]

    cursor = nhanes_collection.aggregate(pipeline, allowDiskUse=True)
    df = pd.DataFrame(list(cursor))
    if not df.empty:
        df = df.rename(columns={column: f"{column}_weighted_avg"})
    return df


def get_college_grad_proportion_female(
    age_min: int = 25,
    age_max: int = 29
) -> pd.DataFrame:
    """
    Weighted proportion of females with college degree or higher (DMDEDUC2 == 5).
    """
    pipeline = [
        {"$match": {
            "RIDAGEYR": {"$gte": age_min, "$lte": age_max},
            "RIAGENDR": 2,
            "DMDEDUC2": {"$exists": True, "$ne": None}
        }},
        {"$addFields": {
            "final_weight": {
                "$ifNull": [
                    {"$cond": {
                        "if": {"$or": [
                            {"$eq": ["$cycle_start_year", "2019"]},
                            {"$eq": ["$cycle_start_year", 2019]}
                        ]},
                        "then": "$WTINTPRP",
                        "else": "$WTINT2YR"
                    }},
                    "$WTINT2YR"
                ]
            }
        }},
        {"$addFields": {
            "value_clean": {
                "$cond": {
                    "if": {"$in": ["$DMDEDUC2", [7, 9]]},
                    "then": None,
                    "else": {
                        "$cond": {
                            "if": {"$eq": ["$DMDEDUC2", 5]},
                            "then": 1,
                            "else": 0
                        }
                    }
                }
            }
        }},
        {"$group": {
            "_id": "$cycle_start_year",
            "weighted_sum": {"$sum": {"$multiply": ["$final_weight", "$value_clean"]}},
            "total_weight": {"$sum": "$final_weight"},
            "sample_size": {"$sum": 1}
        }},
        {"$addFields": {
            "college_grad_weighted_avg": {
                "$cond": {
                    "if": {"$gt": ["$total_weight", 0]},
                    "then": {"$divide": ["$weighted_sum", "$total_weight"]},
                    "else": None
                }
            }
        }},
        {"$addFields": {
            "cycle_year": {
                "$switch": {
                    "branches": [
                        {"case": {"$eq": ["$_id", "2011"]}, "then": 2012},
                        {"case": {"$eq": ["$_id", "2013"]}, "then": 2014},
                        {"case": {"$eq": ["$_id", "2015"]}, "then": 2016},
                        {"case": {"$eq": ["$_id", "2017"]}, "then": 2018},
                        {"case": {"$eq": ["$_id", "2019"]}, "then": 2019},
                        {"case": {"$eq": ["$_id", "2021"]}, "then": 2022},
                    ],
                    "default": {
                        "$convert": {"input": {"$substr": ["$_id", 0, 4]}, "to": "double"}
                    }
                }
            }
        }},
        {"$project": {
            "cycle": "$_id",
            "cycle_year": 1,
            "college_grad_weighted_avg": 1,
            "total_weight": 1,
            "sample_size": 1,
            "_id": 0
        }},
        {"$sort": {"cycle_year": 1}}
    ]

    cursor = nhanes_collection.aggregate(pipeline, allowDiskUse=True)
    return pd.DataFrame(list(cursor))


def get_nhanes_data(
    collection: Collection,
    columns: List[str],
    filter_dict: Dict[str, List[float]] = {},
    limit: int = 0
) -> List[Dict]:
    """Fetch raw NHANES documents with simple numeric range filters."""
    match_conditions = {}
    for col, range_vals in filter_dict.items():
        if len(range_vals) != 2:
            raise ValueError(f"Filter for {col} must be [min, max]")
        match_conditions[col] = {"$gte": range_vals[0], "$lte": range_vals[1]}

    project = {col: 1 for col in columns}
    project["_id"] = 0

    pipeline = [
        {"$match": match_conditions},
        {"$project": project}
    ]
    if limit > 0:
        pipeline.append({"$limit": limit})

    return list(collection.aggregate(pipeline))


def get_fertility_rates(
    collection: Collection,
    year_min: int = 2011,
    year_max: int = 2022,
    rate_field: str = "20-24"
) -> List[Dict]:
    pipeline = [
        {"$match": {"year": {"$gte": year_min, "$lte": year_max}}},
        {"$project": {
            "year": 1,
            "rate": f"${rate_field}",
            "_id": 0
        }},
        {"$sort": {"year": 1}}
    ]
    return list(collection.aggregate(pipeline))


def get_scf_homeownership_metrics(
    collection: Collection,
    year_min: int = 2011,
    year_max: int = 2022,
    metric_field: str = "homeownership_rate"
) -> List[Dict]:
    pipeline = [
        {"$match": {"year": {"$gte": year_min, "$lte": year_max}}},
        {"$project": {
            "year": 1,
            "metric": f"${metric_field}",
            "_id": 0
        }},
        {"$sort": {"year": 1}}
    ]
    return list(collection.aggregate(pipeline))


if __name__ == "__main__":
    df_male = pd.DataFrame(
        get_weighted_tst_averages(nhanes_collection, gender=1)
    ).rename(columns={"weightedAverageTST": "Male"})

    df_female = pd.DataFrame(
        get_weighted_tst_averages(nhanes_collection, gender=2)
    ).rename(columns={"weightedAverageTST": "Female"})

    df_plot = pd.merge(
        df_male[["cycle", "Male"]],
        df_female[["cycle", "Female"]],
        on="cycle", how="outer"
    ).sort_values("cycle")

    print(df_plot.round(3))

    plt.figure(figsize=(12, 7))
    sns.set_style("whitegrid")
    plt.plot(df_plot["cycle"], df_plot["Male"], marker="o", linewidth=3, markersize=8, label="Males", color="#1f77b4")
    plt.plot(df_plot["cycle"], df_plot["Female"], marker="s", linewidth=3, markersize=8, label="Females", color="#ff7f0e")
    plt.title("Weighted Mean Total Testosterone\nAges 18–40 (NHANES)")
    plt.xlabel("NHANES Cycle (Start Year)")
    plt.ylabel("Total Testosterone (ng/mL)")
    plt.legend(title="Gender")
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()