"""
Extract earthquake-impact data from main source files.

Reads Final Residential Regional.csv, Final Non-Residential Regional.csv,
regional population.csv, regional gdp prod.csv; outputs a single CSV with
building-type counts and values (Residential, Commercial, Institutional, Industrial, Farm),
population, and GDP per capita for earthquake event years and regions:

- 2011 Canterbury
- 2013 Wellington, 2013 Rest of South Island
- 2016 Rest of South Island
- 2021 Rest of South Island

Uses same building-type aggregation as pipeline_pandemic_profile.py.
Output: earthquake_impact_extract.csv
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from pathlib import Path


# Event years and baseline for comparison
EVENT_YEARS = (2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022)
TARGET_REGIONS = ("Canterbury Region", "Wellington Region", "Rest of South Island")

# Building type aggregation (match pipeline)
RESIDENTIAL_SOURCES = [
    "Townhouses", "Houses", "Apartments", "Domestic outbuildings", "Retirement village"
]
INSTITUTIONAL_SOURCES = ["Healthcare", "Education"]
COMMERCIAL_SOURCES = ["Commercial", "Temporary Accommodation", "Sociocultural"]


def _read_regional_csv(path: str, n_cols_per_region: int, row0_regions: list[str]) -> pd.DataFrame:
    """Read a Regional CSV: row 0 = regions (ffill), row 1 = building types, row 2 = Number/Value."""
    raw = pd.read_csv(path, header=None)
    # Row 0: region names (forward fill); row 1: building type; row 2: Data Type (Number/Value)
    row0 = raw.iloc[0].tolist()
    row1 = raw.iloc[1].tolist()
    row2 = raw.iloc[2].tolist()
    region_ffill = []
    r = ""
    for v in row0:
        s = str(v).strip() if pd.notna(v) else ""
        if s and s.lower() != "nan":
            r = s
        region_ffill.append(r)
    # Row 1: building type only in "Number" column; "Value" column is blank — forward-fill
    btype_ffill = []
    b = ""
    for col_idx, v in enumerate(row1):
        s = str(v).strip() if pd.notna(v) and col_idx < len(row1) else ""
        if s and s.lower() != "nan":
            b = s
        btype_ffill.append(b)
    # Build long format: for each data row (from row 3), for each column, we have Region, Building Type, Data Type
    records = []
    for i in range(3, len(raw)):
        year = pd.to_numeric(raw.iloc[i, 0], errors="coerce")
        if pd.isna(year):
            continue
        for col_idx in range(1, raw.shape[1]):
            region = region_ffill[col_idx]
            if not region or region == "Year":
                continue
            btype = btype_ffill[col_idx] if col_idx < len(btype_ffill) else ""
            if not btype:
                continue
            dtype = str(row2[col_idx]).strip() if col_idx < len(row2) and pd.notna(row2[col_idx]) else ""
            dtype_lo = dtype.lower()
            val = pd.to_numeric(raw.iloc[i, col_idx], errors="coerce")
            if dtype_lo == "value":
                records.append({"Year": year, "Region": region, "Building Type": btype, "Count": np.nan, "Value": val})
            elif dtype_lo == "number":
                records.append({"Year": year, "Region": region, "Building Type": btype, "Count": val, "Value": np.nan})
    return pd.DataFrame(records)


def load_and_aggregate_from_csv() -> pd.DataFrame:
    """Load Residential and Non-Residential CSVs and aggregate to high-level building types."""
    # Residential: 10 cols per region (5 types x Number,Value). Regions in row 0.
    res_df = _read_regional_csv("Final Residential Regional.csv", 10, [])
    if res_df.empty or "Value" not in res_df.columns:
        res_df = pd.DataFrame(columns=["Year", "Region", "Building Type", "Count", "Value"])
    res_df["Building Type"] = res_df["Building Type"].replace(
        {t: "Residential" for t in RESIDENTIAL_SOURCES}
    )
    res_agg = res_df.groupby(["Year", "Region", "Building Type"], as_index=False)[["Count", "Value"]].sum()

    non_df = _read_regional_csv("Final Non-Residential Regional.csv", 14, [])
    if non_df.empty or "Value" not in non_df.columns:
        non_df = pd.DataFrame(columns=["Year", "Region", "Building Type", "Count", "Value"])
    non_df["Building Type"] = non_df["Building Type"].str.replace(
        "Social, cultural, and religious buildings", "Sociocultural", regex=False
    )
    non_df["Building Type"] = non_df["Building Type"].replace(
        {t: "Institutional" for t in INSTITUTIONAL_SOURCES}
    )
    non_df["Building Type"] = non_df["Building Type"].replace(
        {t: "Commercial" for t in COMMERCIAL_SOURCES}
    )
    non_agg = non_df.groupby(["Year", "Region", "Building Type"], as_index=False)[["Count", "Value"]].sum()

    df = pd.concat([res_agg, non_agg], ignore_index=True)
    df["Region"] = df["Region"].astype(str).str.strip()
    df["Region"] = df["Region"].replace(
        "North Island excluding Auckland, Waikato, and Wellington regions",
        "Rest of North Island",
        regex=False,
    )
    df["Region"] = df["Region"].replace(
        "South Island excluding Canterbury Region",
        "Rest of South Island",
        regex=False,
    )
    return df


def build_wide_building(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot to one row per (Year, Region) with columns Residential_Count, Residential_Value, Commercial_Count, etc."""
    wide_val = df.pivot_table(
        index=["Year", "Region"], columns="Building Type", values="Value", aggfunc="sum"
    )
    wide_cnt = df.pivot_table(
        index=["Year", "Region"], columns="Building Type", values="Count", aggfunc="sum"
    )
    rename_val = {c: str(c).replace(" ", "_") + "_Value" if not str(c).replace(" ", "_").endswith("_Value") else str(c).replace(" ", "_") for c in wide_val.columns}
    rename_cnt = {c: str(c).replace(" ", "_") + "_Count" if not str(c).replace(" ", "_").endswith("_Count") else str(c).replace(" ", "_") for c in wide_cnt.columns}
    wide_val = wide_val.rename(columns=rename_val)
    wide_cnt = wide_cnt.rename(columns=rename_cnt)
    wide = wide_cnt.join(wide_val).reset_index()
    return wide


def load_population() -> pd.DataFrame:
    """Load population; derive Rest of South Island = South Island - Canterbury."""
    pop = pd.read_csv("regional population.csv")
    pop = pop.rename(columns={pop.columns[0]: "Year"})
    pop["Year"] = pd.to_numeric(pop["Year"], errors="coerce")
    pop = pop.dropna(subset=["Year"])
    for c in pop.columns:
        if c in ("Year",):
            continue
        pop[c] = pd.to_numeric(pop[c].astype(str).str.replace(",", ""), errors="coerce")
    if "Wellington Region" in pop.columns and "Canterbury Region" in pop.columns and "South Island" in pop.columns:
        pop["Rest of South Island_Pop"] = pop["South Island"] - pop["Canterbury Region"]
    pop_we = pop[["Year", "Wellington Region"]].copy()
    pop_we = pop_we.rename(columns={"Wellington Region": "Population"})
    pop_we["Region"] = "Wellington Region"
    pop_ca = pop[["Year", "Canterbury Region"]].copy()
    pop_ca = pop_ca.rename(columns={"Canterbury Region": "Population"})
    pop_ca["Region"] = "Canterbury Region"
    pop_rest = pop[["Year", "Rest of South Island_Pop"]].copy() if "Rest of South Island_Pop" in pop.columns else None
    if pop_rest is not None:
        pop_rest = pop_rest.rename(columns={"Rest of South Island_Pop": "Population"})
        pop_rest["Region"] = "Rest of South Island"
    out = pd.concat([pop_we, pop_ca, pop_rest] if pop_rest is not None else [pop_we, pop_ca], ignore_index=True)
    return out


def load_gdp() -> pd.DataFrame:
    """Load GDP per capita; Wellington, Canterbury; Rest South uses Total South Island (approx)."""
    gdp = pd.read_csv("regional gdp prod.csv")
    gdp = gdp.rename(columns={gdp.columns[0]: "Year"})
    gdp["Year"] = pd.to_numeric(gdp["Year"], errors="coerce")
    gdp = gdp.dropna(subset=["Year"])
    for c in gdp.columns:
        if c == "Year":
            continue
        gdp[c] = pd.to_numeric(gdp[c].astype(str).str.replace(",", ""), errors="coerce")
    # Column names: Wellington, Canterbury, Total South Island
    gdp_w = gdp[["Year", "Wellington"]].copy() if "Wellington" in gdp.columns else None
    if gdp_w is not None:
        gdp_w = gdp_w.rename(columns={"Wellington": "GDP_per_capita"})
        gdp_w["Region"] = "Wellington Region"
    gdp_c = gdp[["Year", "Canterbury"]].copy() if "Canterbury" in gdp.columns else None
    if gdp_c is not None:
        gdp_c = gdp_c.rename(columns={"Canterbury": "GDP_per_capita"})
        gdp_c["Region"] = "Canterbury Region"
    gdp_s = gdp[["Year", "Total South Island"]].copy() if "Total South Island" in gdp.columns else None
    if gdp_s is not None:
        gdp_s = gdp_s.rename(columns={"Total South Island": "GDP_per_capita"})
        gdp_s["Region"] = "Rest of South Island"
    parts = [p for p in [gdp_w, gdp_c, gdp_s] if p is not None]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main() -> None:
    out_path = Path("earthquake_impact_extract.csv")
    print("Loading building data from Final Residential / Non-Residential Regional CSVs...")
    df = load_and_aggregate_from_csv()
    df = df[df["Region"].isin(TARGET_REGIONS) & df["Year"].isin(EVENT_YEARS)]
    wide = build_wide_building(df)

    print("Loading population and GDP...")
    pop = load_population()
    pop = pop[pop["Region"].isin(TARGET_REGIONS) & pop["Year"].isin(EVENT_YEARS)]
    gdp = load_gdp()
    gdp = gdp[gdp["Region"].isin(TARGET_REGIONS) & gdp["Year"].isin(EVENT_YEARS)]

    if wide.empty:
        print("WARNING: No building data for target regions/years. Check region names:", df["Region"].unique()[:5] if not df.empty else "no df")
    if pop.empty:
        print("WARNING: No population data.")
    merged = wide.merge(pop, on=["Year", "Region"], how="outer")
    merged = merged.merge(gdp, on=["Year", "Region"], how="left")
    merged = merged.sort_values(["Region", "Year"])

    try:
        merged.to_csv(out_path, index=False)
    except PermissionError:
        alt_path = out_path.with_stem(out_path.stem + "_new")
        merged.to_csv(alt_path, index=False)
        print(f"Could not write to {out_path} (file may be open). Wrote instead to {alt_path}")
        return
    print(f"Saved {len(merged)} rows to {out_path}")
    print("Columns:", list(merged.columns))


if __name__ == "__main__":
    main()
