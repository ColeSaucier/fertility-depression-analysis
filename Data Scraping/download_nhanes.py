import os
import requests
from tqdm import tqdm

def download_nhanes_cycle(cycle_year: int):
    """Download selected NHANES XPT files for a given cycle start year."""
    cycle_map = {
        1999: "A", 2001: "B", 2003: "c", 2005: "D",
        2007: "E", 2009: "F", 2011: "G",
        2013: "H", 2015: "I", 2017: "J",
        2019: "K", 2021: "L", 2023: "M",
    }

    if cycle_year not in cycle_map:
        raise ValueError(f"Cycle year {cycle_year} not supported. Supported: {list(cycle_map.keys())}")

    letter = cycle_map[cycle_year]
    folder = str(cycle_year)
    os.makedirs(folder, exist_ok=True)

    base_url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{cycle_year}/DataFiles/"
    if cycle_year == 2019:
        base_url = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/"

    files = [
        ("DEMO", "Demographics"),
        ("PHTHTE", "Phthalates"),
        ("TST", "Sex Hormones"),
        ("SSPFAS", "PFAS"),
        ("HOQ", "Housing"),
        ("RHQ", "Reproductive"),
        ("SMQ", "Smoking"),
        ("SLQ", "Sleep"),
        ("ALQ", "Alcohol"),
        ("PAQ", "Physical Activity"),
        ("DPQ", "Depression"),
        ("BMX", "Body Measures"),
    ]

    print(f"Downloading NHANES {cycle_year}-{cycle_year + 1} to ./{folder}/\n")

    for prefix, description in files:
        filename = f"{prefix}_{letter}.xpt"
        if cycle_year == 1999:
            filename = f"{prefix}.xpt"
        if cycle_year == 2019:
            filename = f"P_{prefix}.xpt"

        url = base_url + filename
        filepath = os.path.join(folder, filename)
        if cycle_year == 2019:
            filepath = os.path.join("2019_P", filename)
            os.makedirs("2019_P", exist_ok=True)

        if os.path.exists(filepath):
            print(f"Already exists: {filename}")
            continue

        print(f"Downloading {description} → {filename}")
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            total_size = int(response.headers.get("content-length", 0))

            with open(filepath, "wb") as f, tqdm(
                desc=filename,
                total=total_size,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
            ) as bar:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    bar.update(len(chunk))
            print(f"Saved: {filepath}")
        except Exception as e:
            print(f"Failed {filename}: {e}")

    print("\nDone.")


if __name__ == "__main__":
    supported_years = [1999, 2001, 2003, 2005, 2007, 2009, 2011, 2013, 2015, 2017, 2019, 2021]
    print("Downloading all supported NHANES cycles...\n")
    for year in supported_years:
        download_nhanes_cycle(year)
    print("All cycles complete.")
'''
if __name__ == "__main__":
    year = int(input("Enter cycle start year (e.g. 2013, 2015, 2017, 2019, 2021): "))
    download_nhanes_cycle(year)
'''
