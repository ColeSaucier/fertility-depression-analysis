import pandas as pd
import os
from pymongo import MongoClient
from datetime import datetime
import numpy as np

DB_NAME = "fertility_economics"
COLLECTION_NAME = "nhanes_responses"

client = MongoClient("mongodb://localhost:27017/")
db = client[DB_NAME]

# Update this to the folder containing the downloaded cycle directories
BASE_FOLDER = "./nhanes_data"


def merge_cycle(cycle_year: int):
    cycle_map = {
        1999: "A", 2001: "B", 2003: "c", 2005: "D",
        2007: "E", 2009: "F", 2011: "G",
        2013: "H", 2015: "I", 2017: "J",
        2019: "K", 2021: "L", 2023: "M",
    }
    if cycle_year not in cycle_map:
        raise ValueError(f"Unsupported year: {cycle_year}")

    letter = cycle_map[cycle_year]
    folder = os.path.join(BASE_FOLDER, str(cycle_year))
    if cycle_year == 2019:
        folder = os.path.join(BASE_FOLDER, f"{cycle_year}_P")

    if not os.path.exists(folder):
        raise FileNotFoundError(f"Folder not found: {folder}")

    file_prefixes = ["DEMO", "BMX", "TST", "DPQ", "ALQ", "PAQ", "SSCHL", "HOQ", "RHQ", "SLQ"]
    df = None

    for prefix in file_prefixes:
        filename = f"{prefix}_{letter}.XPT"
        if cycle_year == 2019:
            filename = f"P_{prefix}.XPT"
        if cycle_year == 1999:
            filename = f"{prefix}.XPT"
        path = os.path.join(folder, filename)

        if not os.path.exists(path):
            print(f"Skipping missing file: {filename}")
            continue

        print(f"Loading {filename}")
        temp = pd.read_sas(path, format="xport")

        if df is None:
            df = temp
        else:
            df = df.merge(temp, on="SEQN", how="outer", suffixes=("", "_dup"))
            df = df.loc[:, ~df.columns.str.endswith("_dup")]

    if df is None:
        raise ValueError("No files loaded for this cycle.")

    return df


def upload_cycle(df, cycle_year: int):
    collection = db[COLLECTION_NAME]

    if df is None or df.empty:
        print(f"No data for cycle {cycle_year}")
        return

    df["inserted_at"] = datetime.utcnow().isoformat()
    df["cycle_start_year"] = cycle_year
    df["SEQN"] = df["cycle_start_year"].astype(str) + "_" + df["SEQN"].astype(str)

    # Standardize testosterone (SSTESTO → LBXTST)
    if "SSTESTO" in df.columns and "LBXTST" not in df.columns:
        df = df.rename(columns={"SSTESTO": "LBXTST"})
        df["LBXTST"] = df["LBXTST"] * 100

    if "LBXTST" in df.columns:
        df["LBXTST"] = np.where(
            df["cycle_start_year"] == "2011",
            1.021 * df["LBXTST"] + 0.182,
            df["LBXTST"],
        )

    # Alcohol: map ALQ121 to approximate days/year
    if "ALQ120Q" in df.columns:
        df = df.rename(columns={"ALQ120Q": "ALQ121"})
    if "ALQ121" in df.columns:
        alcohol_map = {
            0: 0.0, 1: 365.0, 2: 300.0, 3: 182.0, 4: 104.0,
            5: 52.0, 6: 30.0, 7: 12.0, 8: 9.0, 9: 4.5, 10: 1.5,
        }
        df["alcohol"] = df["ALQ121"].map(alcohol_map)

    # Depression: mean of DPQ items
    if "DPQ010" in df.columns:
        dpq_cols = [f"DPQ{str(i).zfill(3)}" for i in range(10, 101)]
        existing_dpq = [col for col in dpq_cols if col in df.columns]
        if existing_dpq:
            df[existing_dpq] = df[existing_dpq].replace([7, 9, 77, 99], np.nan)
            df["depression"] = df[existing_dpq].mean(axis=1)

    # Housing ownership recode
    if "HOQ065" in df.columns:
        df["HOQ065_recoded"] = df["HOQ065"].map({1: 0, 2: 1}).replace([7, 9], np.nan)

    # MET_1 (older cycles)
    met_cols = ["PAD020", "PAQ100", "PAQ180", "PAD440", "PAQ560"]
    existing_met = [col for col in met_cols if col in df.columns]
    if existing_met:
        df_met = df[existing_met].copy().replace([77777, 99999], np.nan)
        if "PAQ180" in df_met.columns:
            df_met["PAQ180"] = df_met["PAQ180"].map({1: 1.4, 2: 1.5, 3: 1.6, 4: 1.8})
        if "PAD020" in df_met.columns:
            df_met["PAD020"] = df_met["PAD020"].map({1: 4.0, 2: 0.0})
        if "PAQ100" in df_met.columns:
            df_met["PAQ100"] = df_met["PAQ100"].map({1: 4.5, 2: 0.0})
        if "PAD440" in df_met.columns:
            df_met["PAD440"] = df_met["PAD440"].map({1: 4.0, 2: 0.0})
        if "PAQ560" in df_met.columns:
            df_met["PAQ560"] = df_met["PAQ560"] * 7.0
        df["MET_1"] = df_met.sum(axis=1, skipna=True)

    # MET_2 (2007+ official method)
    met_pairs = [
        ("PAQ610", "PAD615", 8.0),
        ("PAQ625", "PAD630", 4.0),
        ("PAQ640", "PAD645", 4.0),
        ("PAQ655", "PAD660", 8.0),
        ("PAQ670", "PAD675", 4.0),
    ]
    existing_pairs = [(d, m, met) for d, m, met in met_pairs if d in df.columns and m in df.columns]
    if existing_pairs:
        df_met2 = pd.DataFrame(index=df.index)
        for days_col, min_col, met_value in existing_pairs:
            temp_days = df[days_col].replace([77, 99], np.nan)
            temp_min = df[min_col].replace([7777, 9999], np.nan)
            df_met2[days_col] = temp_days * temp_min * met_value
        df["MET_2"] = df_met2.sum(axis=1, skipna=True)

    # Final cleanup for MongoDB
    sas_missing = [5.397605346934028e-79, 5.397605e-79, 1e-99, np.inf, -np.inf]
    df = df.replace(sas_missing, np.nan)
    df = df.replace({np.nan: None})

    records = df.to_dict("records")
    if records:
        collection.insert_many(records)
        print(f"Inserted {len(records)} documents for cycle {cycle_year}")

    collection.create_index("SEQN", unique=True)


if __name__ == "__main__":
    db[COLLECTION_NAME].drop()
    years = [1999, 2001, 2003, 2005, 2007, 2009, 2011, 2013, 2015, 2019, 2021]
    for y in years:
        print(f"\nProcessing cycle {y}")
        try:
            df = merge_cycle(y)
            upload_cycle(df, y)
        except Exception as e:
            print(f"Error for {y}: {e}")
    print("\nDone.")