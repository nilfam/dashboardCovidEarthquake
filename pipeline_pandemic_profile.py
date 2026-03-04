from __future__ import annotations

import numpy as np
import pandas as pd


"""
Pipeline – empirical COVID profile for future pandemic/outbreak scenarios.

This script builds an empirical p(t) shape from the observed COVID period
for each aggregated building category and region, using the same data
sources and aggregation logic as `pipeline_new_methods.py`.

Outputs
-------
- covid_profile_multipliers.csv (see above)
- historical_index.csv (2015–2024 index per region + building type)
- earthquake_profile_canterbury.csv: Canterbury-only profile for all years
  >= first_quake_year present in the data (offset 0 = first quake year, …).
  Dashboard treats years after the last profile year as back to pre-quake (p=1).
- earthquake_historical_index_canterbury.csv: Canterbury index (value / baseline mean)
  for the "Canterbury 2011" empirical view; year range from data by default.
- flood_profile_<region>.csv: empirical flood multipliers per region (Auckland, Rest of North Island,
  Rest of South Island). Rest of North Island combines 2017 and 2023 events (averaged).
  Regions without flood data use generic parametric in the dashboard.
"""


def load_and_aggregate() -> pd.DataFrame:
    """Load Final Residential/Non-Residential Excel files and aggregate types.

    Returns a tidy DataFrame with:
        Year, Region, Building Type, Data Type, Value
    where Building Type has been merged to:
        - Residential
        - Institutional
        - Commercial
        - Industrial
        - Farm
    """

    # Residential
    df_res = pd.read_excel("Final Residential Regional.xlsx", header=[0, 1, 2])
    df_res.columns = ["Year"] + list(df_res.columns[1:])
    res_melted = pd.melt(df_res, id_vars="Year", var_name="Variable", value_name="Value")
    res_melted[["Region", "Building Type", "Data Type"]] = res_melted["Variable"].apply(
        lambda x: pd.Series(list(x))
    )
    res_melted["Value"] = pd.to_numeric(res_melted["Value"], errors="coerce")
    res_melted = res_melted.drop(columns=["Variable"])

    # Non-residential
    df_non = pd.read_excel("Final Non-Residential Regional.xlsx", header=[0, 1, 2])
    df_non.columns = ["Year"] + list(df_non.columns[1:])
    non_melted = pd.melt(df_non, id_vars="Year", var_name="Variable", value_name="Value")
    non_melted[["Region", "Building Type", "Data Type"]] = non_melted["Variable"].apply(
        lambda x: pd.Series(list(x))
    )
    non_melted["Value"] = pd.to_numeric(non_melted["Value"], errors="coerce")
    non_melted = non_melted.drop(columns=["Variable"])

    df = pd.concat([res_melted, non_melted], ignore_index=True)

    # Harmonise labels to match pipeline_new_methods.py
    df["Building Type"] = df["Building Type"].astype(str)
    df["Region"] = df["Region"].astype(str)
    df["Data Type"] = df["Data Type"].astype(str).str.strip()

    df["Building Type"] = df["Building Type"].str.replace(
        "Social, cultural, and religious buildings", "Sociocultural", regex=False
    )
    df["Region"] = df["Region"].str.replace(
        "North Island excluding Auckland, Waikato, and Wellington regions",
        "Rest of North Island",
        regex=False,
    )
    df["Region"] = df["Region"].str.replace(
        "South Island excluding Canterbury Region",
        "Rest of South Island",
        regex=False,
    )

    # Aggregate building types to the three high-level groups used in the dashboard,
    # plus Industrial and Farm as separate categories for completeness.
    residential_types = [
        "Townhouses",
        "Houses",
        "Apartments",
        "Domestic outbuildings",
        "Retirement village",
    ]
    institutional_types = ["Healthcare", "Education"]
    commercial_source_types = ["Commercial", "Temporary Accommodation", "Sociocultural"]

    def _merge_types(df_in: pd.DataFrame, source_types: list[str], target_name: str) -> pd.DataFrame:
        df_in = df_in.copy()
        df_in["Building Type"] = df_in["Building Type"].replace(
            {bt: target_name for bt in source_types}
        )
        return df_in

    df = _merge_types(df, residential_types, "Residential")
    df = _merge_types(df, institutional_types, "Institutional")
    df = _merge_types(df, commercial_source_types, "Commercial")

    return df


def build_covid_profile(
    df: pd.DataFrame,
    baseline_start: int = 2015,
    baseline_end: int = 2019,
    covid_years: tuple[int, ...] = (2020, 2021, 2022, 2023, 2024),
) -> pd.DataFrame:
    """Build empirical COVID outbreak multipliers for each region + building type.

    For each (Region, Building Type) and each year in covid_years, compute:

        multiplier = Value_year / mean(Value_baseline_start..baseline_end)

    using rows where Data Type == 'Value'. Baseline (2015–2019) is pre-COVID.

    Only COVID years (2020–2024) are included so that when this profile is
    copied onto a future outbreak year Y*, we map: Y* → 2020, Y*+1 → 2021, …
    (first year after outbreak gets first COVID year, not pre-COVID data).
    """

    df_val = df[df["Data Type"].str.strip().eq("Value")].copy()
    # Sum across any sub-categories that were merged into the high-level Building Type
    grouped = (
        df_val.groupby(["Year", "Region", "Building Type"], as_index=False)["Value"]
        .sum()
    )

    regions = sorted(grouped["Region"].unique())
    btypes = sorted(grouped["Building Type"].unique())

    records: list[dict] = []

    for region in regions:
        for bt in btypes:
            sub = grouped[(grouped["Region"] == region) & (grouped["Building Type"] == bt)]
            if sub.empty:
                continue

            base_mask = sub["Year"].between(baseline_start, baseline_end)
            base_vals = sub.loc[base_mask, "Value"]
            baseline_mean = base_vals.mean()

            if not np.isfinite(baseline_mean) or baseline_mean <= 0:
                # Skip if we cannot form a reasonable baseline
                continue

            for offset, y in enumerate(covid_years):
                this_val = sub.loc[sub["Year"] == y, "Value"].sum()
                if not np.isfinite(this_val) or this_val <= 0:
                    # If there is no observation, fall back to neutral multiplier 1.0
                    multiplier = 1.0
                else:
                    multiplier = float(this_val) / float(baseline_mean)

                records.append(
                    {
                        "region": region,
                        "building_type": bt,
                        "year": int(y),
                        "offset": int(offset),
                        "multiplier": float(multiplier),
                    }
                )

    return pd.DataFrame.from_records(records)


def build_historical_index(
    df: pd.DataFrame,
    baseline_start: int = 2015,
    baseline_end: int = 2019,
    index_start: int = 2015,
    index_end: int = 2024,
) -> pd.DataFrame:
    """Build a historical index 2015–2024 for each region + building type.

    Index_y = Value_y / mean(Value_baseline_start..baseline_end)
    """

    df_val = df[df["Data Type"].str.strip().eq("Value")].copy()
    grouped = (
        df_val.groupby(["Year", "Region", "Building Type"], as_index=False)["Value"]
        .sum()
    )

    records: list[dict] = []

    for (region, bt), sub in grouped.groupby(["Region", "Building Type"]):
        sub = sub.sort_values("Year")
        base_mask = sub["Year"].between(baseline_start, baseline_end)
        base_vals = sub.loc[base_mask, "Value"]
        baseline_mean = base_vals.mean()
        if not np.isfinite(baseline_mean) or baseline_mean <= 0:
            continue

        sub_idx = sub[sub["Year"].between(index_start, index_end)].copy()
        for _, row in sub_idx.iterrows():
            year = int(row["Year"])
            val = float(row["Value"])
            index = val / baseline_mean
            records.append(
                {
                    "year": year,
                    "region": region,
                    "building_type": bt,
                    "value": val,
                    "baseline_mean": float(baseline_mean),
                    "index": float(index),
                }
            )

    return pd.DataFrame.from_records(records)


CANTERBURY_LABEL = "Canterbury Region"
WELLINGTON_LABEL = "Wellington Region"
REST_SOUTH_ISLAND_LABEL = "Rest of South Island"
REST_NORTH_ISLAND_LABEL = "Rest of North Island"
AUCKLAND_LABEL = "Auckland Region"

# Regions that have empirical earthquake profiles (dashboard uses these; others use generic parametric).
REGIONS_WITH_EARTHQUAKE_PROFILE = (CANTERBURY_LABEL, WELLINGTON_LABEL, REST_SOUTH_ISLAND_LABEL)

# Flood events (year, region). Rest of North Island has 2017 and 2023 -> one combined profile.
FLOOD_EVENTS = [
    (2023, AUCKLAND_LABEL),
    (2023, REST_NORTH_ISLAND_LABEL),
    (2017, REST_NORTH_ISLAND_LABEL),
    (2021, REST_SOUTH_ISLAND_LABEL),
]
REGIONS_WITH_FLOOD_PROFILE = (AUCKLAND_LABEL, REST_NORTH_ISLAND_LABEL, REST_SOUTH_ISLAND_LABEL)


def build_earthquake_profile_region(
    df: pd.DataFrame,
    region_label: str,
    baseline_start: int,
    baseline_end: int,
    first_quake_year: int,
) -> pd.DataFrame:
    """Build empirical earthquake multipliers for one region.

    Post-quake years: all years >= first_quake_year in the data. For each
    (region, Building Type) and each such year:
        multiplier = Value_year / mean(Value_baseline_start..baseline_end)

    Returns DataFrame with columns: region, building_type, year, offset, multiplier.
    """
    df_val = df[df["Data Type"].str.strip().eq("Value")].copy()
    df_reg = df_val[df_val["Region"].astype(str).str.strip().eq(region_label)]
    if df_reg.empty:
        return pd.DataFrame()

    grouped = (
        df_reg.groupby(["Year", "Region", "Building Type"], as_index=False)["Value"]
        .sum()
    )
    available_years = sorted(grouped["Year"].dropna().astype(int).unique())
    quake_years = [y for y in available_years if y >= first_quake_year]
    if not quake_years:
        return pd.DataFrame()

    btypes = sorted(grouped["Building Type"].unique())
    records: list[dict] = []

    for bt in btypes:
        sub = grouped[grouped["Building Type"] == bt]
        if sub.empty:
            continue
        base_mask = sub["Year"].between(baseline_start, baseline_end)
        base_vals = sub.loc[base_mask, "Value"]
        baseline_mean = base_vals.mean()
        if not np.isfinite(baseline_mean) or baseline_mean <= 0:
            continue
        for offset, y in enumerate(quake_years):
            this_val = sub.loc[sub["Year"] == y, "Value"].sum()
            multiplier = float(this_val) / float(baseline_mean) if (
                np.isfinite(this_val) and this_val > 0
            ) else 1.0
            records.append({
                "region": region_label,
                "building_type": bt,
                "year": int(y),
                "offset": int(offset),
                "multiplier": float(multiplier),
            })

    return pd.DataFrame.from_records(records)


def build_earthquake_profile_canterbury(
    df: pd.DataFrame,
    baseline_start: int = 2007,
    baseline_end: int = 2010,
    first_quake_year: int = 2011,
) -> pd.DataFrame:
    """Build empirical earthquake multipliers for Canterbury only (convenience wrapper)."""
    return build_earthquake_profile_region(
        df, CANTERBURY_LABEL, baseline_start, baseline_end, first_quake_year
    )


def build_earthquake_historical_index_canterbury(
    df: pd.DataFrame,
    baseline_start: int = 2007,
    baseline_end: int = 2010,
    index_start: int | None = None,
    index_end: int | None = None,
) -> pd.DataFrame:
    """Build Canterbury-only historical index for the 2011 quake view.

    Index_y = Value_y / mean(Value_baseline). By default uses all years present
    in the data; index_start/index_end can override (None = use data range).
    """
    df_val = df[df["Data Type"].str.strip().eq("Value")].copy()
    df_cant = df_val[df_val["Region"].astype(str).str.strip().eq(CANTERBURY_LABEL)]
    if df_cant.empty:
        return pd.DataFrame()

    grouped = (
        df_cant.groupby(["Year", "Region", "Building Type"], as_index=False)["Value"]
        .sum()
    )
    year_min = int(grouped["Year"].min())
    year_max = int(grouped["Year"].max())
    start = index_start if index_start is not None else year_min
    end = index_end if index_end is not None else year_max

    records: list[dict] = []

    for (reg, bt), sub in grouped.groupby(["Region", "Building Type"]):
        sub = sub.sort_values("Year")
        base_mask = sub["Year"].between(baseline_start, baseline_end)
        base_vals = sub.loc[base_mask, "Value"]
        baseline_mean = base_vals.mean()
        if not np.isfinite(baseline_mean) or baseline_mean <= 0:
            continue
        sub_idx = sub[sub["Year"].between(start, end)].copy()
        for _, row in sub_idx.iterrows():
            yr = int(row["Year"])
            val = float(row["Value"])
            records.append({
                "year": yr,
                "region": reg,
                "building_type": bt,
                "value": val,
                "baseline_mean": float(baseline_mean),
                "index": val / baseline_mean,
            })

    return pd.DataFrame.from_records(records)


# -------------------------
# Flood profiles (empirical from Regional data; combined when multiple events)
# -------------------------


def build_flood_profile_single_event(
    df: pd.DataFrame,
    region_label: str,
    flood_year: int,
    baseline_years_before: int = 3,
) -> pd.DataFrame:
    """Build empirical flood multipliers for one (region, flood year).

    Baseline = (flood_year - baseline_years_before) to (flood_year - 1).
    multiplier(offset k) = Value(flood_year + k) / baseline_mean.
    Same schema as earthquake: region, building_type, year, offset, multiplier.
    """
    baseline_end = flood_year - 1
    baseline_start = flood_year - baseline_years_before
    return build_earthquake_profile_region(
        df, region_label, baseline_start, baseline_end, flood_year
    )


def combine_flood_profiles(profiles: list[pd.DataFrame], reference_year: int) -> pd.DataFrame:
    """Average multipliers at each (region, building_type, offset) across event profiles.

    profiles: list of DataFrames from build_flood_profile_single_event (same region).
    reference_year: year column to write (e.g. most recent event year).
    """
    if not profiles:
        return pd.DataFrame()
    combined = profiles[0].copy()
    if len(profiles) == 1:
        combined["year"] = reference_year
        return combined
    # Build (building_type, offset) -> list of multipliers
    from collections import defaultdict
    bt_offset_vals: dict[tuple[str, int], list[float]] = defaultdict(list)
    for pf in profiles:
        for _, row in pf.iterrows():
            bt = str(row["building_type"]).strip()
            off = int(row["offset"])
            m = float(row["multiplier"])
            bt_offset_vals[(bt, off)].append(m)
    region_label = combined["region"].iloc[0]
    records = []
    for (bt, offset), vals in sorted(bt_offset_vals.items(), key=lambda x: (x[0][0], x[0][1])):
        mult = float(np.nanmean(vals)) if vals else 1.0
        if not np.isfinite(mult):
            mult = 1.0
        records.append({
            "region": region_label,
            "building_type": bt,
            "year": reference_year,
            "offset": offset,
            "multiplier": mult,
        })
    out = pd.DataFrame.from_records(records)
    return out


def build_all_flood_profiles(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build one flood profile per region. Rest of North Island = combined 2017 + 2023 (averaged)."""
    result: dict[str, pd.DataFrame] = {}
    # Group events by region
    by_region: dict[str, list[int]] = {}
    for year, region in FLOOD_EVENTS:
        by_region.setdefault(region, []).append(year)
    for region_label in REGIONS_WITH_FLOOD_PROFILE:
        years = by_region.get(region_label, [])
        if not years:
            continue
        profiles = []
        for flood_year in sorted(years):
            pf = build_flood_profile_single_event(df, region_label, flood_year)
            if not pf.empty:
                profiles.append(pf)
        if not profiles:
            continue
        reference_year = max(years)  # dashboard applies from this reference
        if len(profiles) == 1:
            single = profiles[0].copy()
            single["year"] = reference_year
            result[region_label] = single
        else:
            result[region_label] = combine_flood_profiles(profiles, reference_year)
    return result


def main() -> None:
    try:
        df = load_and_aggregate()
    except (FileNotFoundError, OSError, Exception):
        try:
            from extract_earthquake_impact import load_and_aggregate_from_csv
            _df = load_and_aggregate_from_csv()
            if _df.empty or "Value" not in _df.columns:
                raise ValueError("CSV aggregate empty or missing Value")
            df = _df[["Year", "Region", "Building Type", "Value"]].copy()
            df["Data Type"] = "Value"
        except Exception as e:
            print("Could not load from Excel or CSV:", e)
            raise
    covid_profile = build_covid_profile(df)
    if covid_profile.empty:
        print("No COVID profile could be created – check input Excel files.")
    else:
        out_path = "covid_profile_multipliers.csv"
        covid_profile.to_csv(out_path, index=False)
        print(f"Saved empirical COVID profile multipliers to {out_path}")

    hist_index = build_historical_index(df)
    if hist_index.empty:
        print("No historical index could be created – check input Excel files.")
    else:
        hist_path = "historical_index.csv"
        hist_index.to_csv(hist_path, index=False)
        print(f"Saved historical index to {hist_path}")

    eq_profile = build_earthquake_profile_canterbury(df)
    if eq_profile.empty:
        print("No earthquake profile could be created – check Canterbury data in Excel.")
    else:
        eq_path = "earthquake_profile_canterbury.csv"
        eq_profile.to_csv(eq_path, index=False)
        print(f"Saved earthquake profile (Canterbury) to {eq_path}")

    eq_wellington = build_earthquake_profile_region(
        df, WELLINGTON_LABEL, baseline_start=2009, baseline_end=2012, first_quake_year=2013
    )
    if not eq_wellington.empty:
        eq_wellington.to_csv("earthquake_profile_wellington.csv", index=False)
        print("Saved earthquake profile (Wellington) to earthquake_profile_wellington.csv")

    eq_rest_si = build_earthquake_profile_region(
        df, REST_SOUTH_ISLAND_LABEL, baseline_start=2012, baseline_end=2015, first_quake_year=2016
    )
    if not eq_rest_si.empty:
        eq_rest_si.to_csv("earthquake_profile_rest_south_island.csv", index=False)
        print("Saved earthquake profile (Rest of South Island) to earthquake_profile_rest_south_island.csv")

    eq_hist = build_earthquake_historical_index_canterbury(df)
    if eq_hist.empty:
        print("No earthquake historical index could be created – check Canterbury data.")
    else:
        eq_hist_path = "earthquake_historical_index_canterbury.csv"
        eq_hist.to_csv(eq_hist_path, index=False)
        print(f"Saved earthquake historical index (Canterbury) to {eq_hist_path}")

    # Flood profiles (Auckland, Rest of North Island [2017+2023 combined], Rest of South Island)
    flood_slug = {
        AUCKLAND_LABEL: "auckland",
        REST_NORTH_ISLAND_LABEL: "rest_north_island",
        REST_SOUTH_ISLAND_LABEL: "rest_south_island",
    }
    flood_profiles = build_all_flood_profiles(df)
    for region_label, fp_df in flood_profiles.items():
        if fp_df.empty:
            continue
        slug = flood_slug.get(region_label, region_label.lower().replace(" ", "_").replace("-", "_"))
        path = f"flood_profile_{slug}.csv"
        fp_df.to_csv(path, index=False)
        print(f"Saved flood profile ({region_label}) to {path}")


if __name__ == "__main__":
    main()

