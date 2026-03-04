import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from pathlib import Path


def build_shock_multiplier(
    years: list,
    shock_start_year: int,
    drop_pct: float,
    recovery_years: int,
    overshoot_pct: float = 0.0,
    overshoot_years: float = 0.0,
) -> pd.Series:
    """
    Performance multiplier p(t): 1 before shock; drop to 1 - drop_pct at shock;
    linear recovery to 1 over recovery_years; optional overshoot then decay to 1.
    Returns Series index by year.
    """
    p = pd.Series(index=sorted(set(years)), dtype=float)
    drop = 1.0 - (drop_pct / 100.0)
    overshoot_level = 1.0 + (overshoot_pct / 100.0) if overshoot_pct else 1.0
    recovery_end = shock_start_year + recovery_years
    overshoot_end = recovery_end + 2 * overshoot_years if overshoot_years else recovery_end

    for t in p.index:
        if t < shock_start_year:
            p[t] = 1.0
        elif t == shock_start_year:
            p[t] = drop
        elif t <= recovery_end:
            frac = (t - shock_start_year) / recovery_years
            p[t] = drop + (1.0 - drop) * frac
        elif overshoot_years and overshoot_pct and t <= overshoot_end:
            if t <= recovery_end + overshoot_years:
                frac = (t - recovery_end) / overshoot_years
                p[t] = 1.0 + (overshoot_level - 1.0) * frac
            else:
                frac = (t - (recovery_end + overshoot_years)) / overshoot_years
                p[t] = overshoot_level + (1.0 - overshoot_level) * frac
        else:
            p[t] = 1.0
    return p.reindex(sorted(p.index)).ffill().bfill().fillna(1.0)


def cumulative_shock_multiplier(p: pd.Series, year_start: int, year_end: int) -> float:
    """Product of p[t] from year_start to year_end (inclusive)."""
    sub = p.reindex(range(year_start, year_end + 1)).ffill().bfill().fillna(1.0)
    return float(sub.product())


def recovery_year_where_p_crosses_one(p: pd.Series, shock_start_year: int):
    """First year after shock_start_year where p >= 1.0."""
    after = p[p.index >= shock_start_year]
    cross = after[after >= 1.0]
    if cross.empty:
        return None
    return int(cross.index.min())


# =============================
# Model selection (must match pipeline_new_methods.py outputs)
# =============================
METHOD_OPTIONS = [
    "GAM",
    "ECM (Error-correction)",
    "Pooled (type dummies)",
    "Robust (Huber)",
    "Ensembled (Weighted)",
]
METHOD_TO_SUFFIX = {
    "GAM": "gam",
    "ECM (Error-correction)": "ecm",
    "Pooled (type dummies)": "pooled",
    "Robust (Huber)": "huber",
    "Ensembled (Weighted)": "ensemble",
}

# Regions with empirical earthquake profiles; others use generic parametric scenario (Option C).
REGIONS_WITH_EARTHQUAKE_PROFILE = (
    "Canterbury Region",
    "Wellington Region",
    "Rest of South Island",
)

# Regions with empirical flood profiles; others use generic parametric.
REGIONS_WITH_FLOOD_PROFILE = (
    "Auckland Region",
    "Rest of North Island",
    "Rest of South Island",
)

st.set_page_config(page_title="NZ building forecasts – pandemic profile", layout="wide")

st.title("New Zealand building forecasts with empirical pandemic profile")
st.caption(
    "This dashboard extends the main forecast dashboard with an empirical COVID-like outbreak profile. "
    "Select a future outbreak year and apply the observed 2020–2022 pattern to forecasts, without changing "
    "the existing generic shock p(t) controls."
)


# =============================
# Sidebar – Model + Scenario Selectors
# =============================
with st.sidebar:
    st.header("Scenario")
    year = st.selectbox("Year", options=list(range(2025, 2101)), index=0)

    region = st.selectbox(
        "Region",
        options=[
            "Auckland Region",
            "Waikato Region",
            "Wellington Region",
            "Rest of North Island",
            "Canterbury Region",
            "Rest of South Island",
        ],
    )

    gdp_pct = st.slider("GDP growth rate (%)", min_value=0, max_value=8, value=2, step=1)
    pop_pct = st.slider("Population growth rate (%)", min_value=0, max_value=8, value=2, step=1)
    govt_label = st.radio(
        "Fiscal Policy",
        options=["Limitted regulation", "Expanded regulation"],
        index=0,
        horizontal=True,
    )
    infl_pct = st.slider("Inflation rate (%)", min_value=0, max_value=8, value=2, step=1)

    st.header("Shock + Recovery (generic)")
    shock_on = st.checkbox(
        "Apply generic shock",
        value=False,
        help="Apply performance multiplier p(t): drop, linear recovery, optional overshoot.",
    )
    shock_start_year = st.number_input(
        "Shock start year", min_value=2025, max_value=2090, value=2030, step=1
    )
    drop_pct = st.slider(
        "Drop (%)",
        min_value=0,
        max_value=50,
        value=20,
        step=1,
        help="Initial drop: p = 1 - drop%",
    )
    recovery_years = st.slider(
        "Recovery years",
        min_value=1,
        max_value=30,
        value=5,
        step=1,
        help="Linear recovery to 1 over this many years",
    )
    overshoot_pct = st.slider(
        "Overshoot (%)",
        min_value=0,
        max_value=50,
        value=0,
        step=1,
        help="Optional: overshoot above 1 after recovery",
    )
    overshoot_years = st.slider(
        "Overshoot years",
        min_value=0,
        max_value=15,
        value=0,
        step=1,
        help="Years to overshoot up, then same to decay back to 1",
    )
    shock_apply_to = st.radio(
        "Apply generic shock to", options=["Counts", "Values", "Both"], index=2, horizontal=True
    )
    st.caption("Scenario during generic shock (macro assumptions for shock period):")
    gdp_shock_pct = st.slider("GDP during shock (%)", min_value=-5, max_value=8, value=0, step=1)
    pop_shock_pct = st.slider("Pop during shock (%)", min_value=-2, max_value=8, value=0, step=1)
    infl_shock_pct = st.slider(
        "Inflation during shock (%)", min_value=0, max_value=12, value=3, step=1
    )

    st.divider()
    st.header("Pandemic / outbreak (empirical COVID profile)")
    pandemic_on = st.checkbox(
        "Apply COVID-like outbreak profile",
        value=False,
        help="Use historical COVID years (2020–2022) to build an empirical p(t) profile and copy it onto a future outbreak year.",
    )
    pandemic_year = st.number_input(
        "Pandemic outbreak year", min_value=2025, max_value=2090, value=2050, step=1
    )
    pandemic_target = st.selectbox(
        "COVID profile sector",
        options=["Residential", "Institutional", "Commercial", "Industrial", "Farm"],
        index=2,
        help="Which aggregated sector's COVID experience defines the p(t) shape.",
    )

    st.divider()
    st.header("Earthquake shock / stress")
    earthquake_on = st.checkbox(
        "Apply earthquake profile",
        value=False,
        help="Use per-region empirical impact (Canterbury, Wellington, Rest of South Island) or a generic parametric scenario for regions without data.",
    )
    earthquake_year = st.number_input(
        "Future earthquake year",
        min_value=2025,
        max_value=2090,
        value=2040,
        step=1,
        help="Year when the earthquake is assumed to occur; impact pattern is applied from this year.",
    )
    earthquake_profile_mode = st.selectbox(
        "Earthquake profile application (empirical regions only)",
        options=[
            "Dip only (cap at 1.0)",
            "ECM-style (smooth return to 1.0)",
            "Ensembled (damped overshoot)",
            "Full (empirical)",
        ],
        index=0,
        help="Dip only: cap at 1.0 (no rebuild boom). ECM-style: dip then smooth ramp to 1.0. Ensembled: allow 30% of overshoot. Full: raw empirical multipliers.",
    )
    # Generic parametric scenario for regions without empirical data (Option C).
    st.caption("Generic scenario (regions without empirical data)")
    eq_generic_dip_pct = st.slider(
        "Generic dip (%)",
        min_value=0,
        max_value=50,
        value=15,
        step=1,
        help="Initial drop in value (1 - dip/100) at earthquake year. Used when selected region has no empirical profile.",
    )
    eq_generic_recovery_years = st.slider(
        "Generic recovery (years)",
        min_value=1,
        max_value=15,
        value=5,
        step=1,
        help="Years to linearly recover to pre-quake level. Used when selected region has no empirical profile.",
    )
    if not Path("earthquake_profile_canterbury.csv").exists():
        st.caption("Run pipeline_pandemic_profile.py to generate earthquake profile CSVs.")

    st.divider()
    st.header("Flood")
    flood_on = st.checkbox(
        "Apply flood profile",
        value=False,
        help="Use per-region empirical flood impact (Auckland, Rest of North Island, Rest of South Island) or generic parametric for regions without data.",
    )
    flood_year = st.number_input(
        "Future flood year",
        min_value=2025,
        max_value=2090,
        value=2030,
        step=1,
        key="flood_year",
        help="Year when the flood is assumed to occur; impact pattern is applied from this year.",
    )
    st.caption("Generic scenario (regions without flood data)")
    flood_generic_dip_pct = st.slider(
        "Flood generic dip (%)",
        min_value=0,
        max_value=50,
        value=10,
        step=1,
        key="flood_generic_dip",
        help="Initial drop (1 - dip/100) at flood year. Used when selected region has no empirical flood profile.",
    )
    flood_generic_recovery_years = st.slider(
        "Flood generic recovery (years)",
        min_value=1,
        max_value=15,
        value=4,
        step=1,
        key="flood_generic_recovery",
        help="Years to recover to pre-flood level. Used when selected region has no empirical flood profile.",
    )
    if not Path("flood_profile_auckland.csv").exists() and not Path("flood_profile_rest_north_island.csv").exists():
        st.caption("Run pipeline_pandemic_profile.py to generate flood profile CSVs.")

    st.divider()
    st.header("Forecasting method")
    method_label = st.selectbox(
        "Model",
        options=METHOD_OPTIONS,
        index=4,  # default: Ensembled (Weighted)
        help="GAM, ECM, Pooled, Robust (Huber), or Ensembled (weighted average of the four).",
    )


# File names for selected method (from pipeline_new_methods.py)
suffix = METHOD_TO_SUFFIX[method_label]
count_growth_file = f"count_growth_table_{suffix}.csv"
values_growth_file = f"growth_table_{suffix}.csv"


# =============================
# File loading
# =============================
@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{path} not found next to the script")
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_covid_profile(path: str = "covid_profile_multipliers.csv") -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{path} not found next to the script. Run pipeline_pandemic_profile.py first."
        )
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_hist_index(path: str = "historical_index.csv") -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{path} not found next to the script. Run pipeline_pandemic_profile.py to generate historical_index.csv."
        )
    return pd.read_csv(p)


def load_earthquake_profile_optional(path: str = "earthquake_profile_canterbury.csv") -> pd.DataFrame | None:
    p = Path(path)
    if not p.exists():
        return None
    return pd.read_csv(p)


def load_all_earthquake_profiles() -> pd.DataFrame:
    """Load and merge Canterbury, Wellington, Rest of South Island profiles (each optional)."""
    parts = []
    for path in (
        "earthquake_profile_canterbury.csv",
        "earthquake_profile_wellington.csv",
        "earthquake_profile_rest_south_island.csv",
    ):
        df = load_earthquake_profile_optional(path)
        if df is not None and not df.empty and "region" in df.columns:
            parts.append(df)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def load_all_flood_profiles() -> pd.DataFrame:
    """Load and merge Auckland, Rest of North Island, Rest of South Island flood profiles (each optional)."""
    parts = []
    for path in (
        "flood_profile_auckland.csv",
        "flood_profile_rest_north_island.csv",
        "flood_profile_rest_south_island.csv",
    ):
        p = Path(path)
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if df.empty or "region" not in df.columns:
            continue
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def load_earthquake_hist_optional(path: str = "earthquake_historical_index_canterbury.csv") -> pd.DataFrame | None:
    p = Path(path)
    if not p.exists():
        return None
    return pd.read_csv(p)


try:
    values_growth = load_csv(values_growth_file)
    count_growth = load_csv(count_growth_file)
    present_values = load_csv("present_values.csv")
    covid_profile_raw = load_covid_profile()
    hist_index_raw = load_hist_index()
except Exception as e:
    st.error(f"Data load error: {e}")
    st.error(
        f"Using method «{method_label}» – loading: {values_growth_file}, {count_growth_file}, "
        "present_values.csv, and covid_profile_multipliers.csv."
    )
    st.stop()


# =============================
# Helpers – normalise columns
# =============================
def normalise_headers(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = out.columns.str.strip().str.lower()
    return out


pv = normalise_headers(present_values)

required_pv_cols = {"region", "building type", "data type", "value"}
missing_pv = required_pv_cols - set(pv.columns)
if missing_pv:
    st.error(
        "present_values.csv is missing required columns after normalising to lowercase: "
        f"{sorted(missing_pv)}.\n"
        "Ensure it contains columns equivalent to: Region, Building Type, Data Type, Value."
    )
    st.stop()

# Merge building types to match pipeline_new_methods.py:
# Residential = Townhouses, Houses, Apartments, Domestic outbuildings, Retirement village
# Institutional = Healthcare + Education
# Commercial = Commercial + Temporary Accommodation + Sociocultural
RESIDENTIAL_SOURCE_TYPES = [
    "townhouses",
    "houses",
    "apartments",
    "domestic outbuildings",
    "retirement village",
]
INSTITUTIONAL_SOURCE_TYPES = ["healthcare", "education"]
COMMERCIAL_SOURCE_TYPES = ["commercial", "temporary accommodation", "sociocultural"]


def _aggregate_building_types(pv_df: pd.DataFrame, source_types: list[str], target_name: str) -> pd.DataFrame:
    pv_df = pv_df.copy()
    pv_df["building type"] = pv_df["building type"].astype(str).str.strip().str.lower()
    subset = pv_df[pv_df["building type"].isin(source_types)]
    other = pv_df[~pv_df["building type"].isin(source_types)]
    if subset.empty:
        return pv_df
    numeric_cols = [c for c in ["value", "number"] if c in pv_df.columns]
    agg = subset.groupby(["region", "data type"], as_index=False)[numeric_cols].sum()
    agg["building type"] = target_name
    agg = agg[["region", "building type", "data type"] + numeric_cols]
    return pd.concat([other, agg], ignore_index=True)


pv = _aggregate_building_types(pv, RESIDENTIAL_SOURCE_TYPES, "Residential")
pv = _aggregate_building_types(pv, INSTITUTIONAL_SOURCE_TYPES, "Institutional")
pv = _aggregate_building_types(pv, COMMERCIAL_SOURCE_TYPES, "Commercial")

count_numeric_col = "number" if "number" in pv.columns else "value"

pv["data type"] = pv["data type"].astype(str).str.strip().str.lower()
base_value = pv[pv["data type"].eq("value")].copy()
base_count = pv[pv["data type"].eq("number")].copy()

if base_value.empty:
    st.warning("No rows where Data Type == 'Value' in present_values.csv after normalisation.")
if base_count.empty:
    st.info("No rows where Data Type == 'Number' – count forecasts will be empty.")

vg = normalise_headers(values_growth)
cg = normalise_headers(count_growth)
covid_profile = normalise_headers(covid_profile_raw)
hist_index = normalise_headers(hist_index_raw)

earthquake_profile_all_raw = load_all_earthquake_profiles()
earthquake_available = earthquake_profile_all_raw is not None and not earthquake_profile_all_raw.empty
if earthquake_available:
    earthquake_profile_all = normalise_headers(earthquake_profile_all_raw)
else:
    earthquake_profile_all = pd.DataFrame()
earthquake_hist_raw = load_earthquake_hist_optional()
earthquake_hist = normalise_headers(earthquake_hist_raw) if earthquake_hist_raw is not None else None

flood_profile_all_raw = load_all_flood_profiles()
flood_available = flood_profile_all_raw is not None and not flood_profile_all_raw.empty
if flood_available:
    flood_profile_all = normalise_headers(flood_profile_all_raw)
else:
    flood_profile_all = pd.DataFrame()

required_g_cols = {"gdp_chg", "pop_chg", "govt"}
missing_vg = required_g_cols - set(vg.columns)
missing_cg = required_g_cols - set(cg.columns)
if missing_vg:
    st.error(
        f"{values_growth_file} is missing required columns after normalising: "
        f"{sorted(missing_vg)}"
    )
    st.stop()
if missing_cg:
    st.error(
        f"{count_growth_file} is missing required columns after normalising: "
        f"{sorted(missing_cg)}"
    )
    st.stop()

# Ensure covid_profile has expected columns
required_covid_cols = {"region", "building_type", "year", "offset", "multiplier"}
missing_covid = required_covid_cols - set(covid_profile.columns)
if missing_covid:
    st.error(
        "covid_profile_multipliers.csv is missing required columns after normalising: "
        f"{sorted(missing_covid)}.\n"
        "Run pipeline_pandemic_profile.py to regenerate it."
    )
    st.stop()


# =============================
# Scenario matching – common helpers
# =============================
GOVT_MAP = {"Limitted regulation": 0, "Expanded regulation": 1}
govt_val = GOVT_MAP[govt_label]


def _match_rate(series: pd.Series, sel_pct: float):
    s = pd.to_numeric(series, errors="coerce")
    return s.eq(sel_pct) | s.eq(sel_pct / 100.0)


def parse_gov(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip().str.lower()
    mapped = s.map(
        {
            "0": 0,
            "1": 1,
            "national": 0,
            "nat": 0,
            "labour": 1,
            "labor": 1,
            "lab": 1,
            "limitted regulation": 0,
            "expanded regulation": 1,
        }
    )
    as_num = pd.to_numeric(series, errors="coerce")
    return as_num.where(~as_num.isna(), mapped)


def select_growth_row(df: pd.DataFrame, gdp_override: float | None = None, pop_override: float | None = None) -> pd.DataFrame:
    g_use = gdp_pct if gdp_override is None else gdp_override
    p_use = pop_pct if pop_override is None else pop_override
    gov_series = parse_gov(df["govt"])
    mask = _match_rate(df["gdp_chg"], g_use) & _match_rate(df["pop_chg"], p_use) & (gov_series == govt_val)
    matches = df[mask]
    if matches.empty:
        tmp = df.copy()
        tmp["gdp_f"] = pd.to_numeric(tmp["gdp_chg"], errors="coerce")
        tmp["pop_f"] = pd.to_numeric(tmp["pop_chg"], errors="coerce")
        tmp["gov_i"] = parse_gov(tmp["govt"]).astype(float)
        candidates = []
        for gdp_target in (g_use, g_use / 100.0):
            for pop_target in (p_use, p_use / 100.0):
                sub = tmp[tmp["gov_i"] == float(govt_val)].copy()
                sub["dist"] = (sub["gdp_f"] - gdp_target).abs() + (sub["pop_f"] - pop_target).abs()
                candidates.append(sub)
        cand = pd.concat(candidates, ignore_index=True)
        if cand.empty:
            return pd.DataFrame()
        return cand.sort_values("dist").iloc[[0]]
    else:
        return matches.iloc[[0]]


sel_value_row = select_growth_row(vg)
sel_count_row = select_growth_row(cg)
if shock_on:
    sel_value_row_shock = select_growth_row(vg, gdp_shock_pct, pop_shock_pct)
    sel_count_row_shock = select_growth_row(cg, gdp_shock_pct, pop_shock_pct)
else:
    sel_value_row_shock = pd.DataFrame()
    sel_count_row_shock = pd.DataFrame()

if sel_value_row.empty:
    st.error(f"Could not select a growth row from {values_growth_file} for the chosen scenario.")
    st.stop()
if sel_count_row.empty and not base_count.empty:
    st.error(f"Could not select a growth row from {count_growth_file} for the chosen scenario.")

value_growth_long = sel_value_row.melt(
    id_vars=["gdp_chg", "pop_chg", "govt"], var_name="building type", value_name="growth_factor_value"
)
count_growth_long = (
    sel_count_row.melt(
        id_vars=["gdp_chg", "pop_chg", "govt"], var_name="building type", value_name="growth_factor_count"
    )
    if not sel_count_row.empty
    else pd.DataFrame(columns=["building type", "growth_factor_count"])
)

if shock_on and not sel_value_row_shock.empty:
    value_growth_long_shock = sel_value_row_shock.melt(
        id_vars=["gdp_chg", "pop_chg", "govt"],
        var_name="building type",
        value_name="growth_factor_value_shock",
    )
else:
    value_growth_long_shock = pd.DataFrame(columns=["building type", "growth_factor_value_shock"])
if shock_on and not sel_count_row_shock.empty:
    count_growth_long_shock = sel_count_row_shock.melt(
        id_vars=["gdp_chg", "pop_chg", "govt"],
        var_name="building type",
        value_name="growth_factor_count_shock",
    )
else:
    count_growth_long_shock = pd.DataFrame(columns=["building type", "growth_factor_count_shock"])


# =============================
# Empirical COVID profile helpers
# =============================
def get_empirical_pandemic_shape(
    covid_df: pd.DataFrame,
    region_name: str,
    bt_name: str,
) -> pd.Series:
    """Return Series of multipliers (index 0..k) for the chosen region+building type.

    Uses rows from covid_profile_multipliers.csv (COVID years 2020–2024 only).
    Offset 0 = first COVID year (2020), so when applied to outbreak year Y*,
    Y* gets 2020's multiplier, Y*+1 gets 2021's, etc.

    If no region-specific data exist, falls back to the national average
    for that building type. If still missing, returns neutral multipliers
    of 1.0.
    """
    df = covid_df.copy()
    df_region = df[df["region"].astype(str).str.lower() == region_name.lower()]
    df_bt = df_region[df_region["building_type"].astype(str).str.lower() == bt_name.lower()]
    if df_bt.empty:
        df_bt = df[df["building_type"].astype(str).str.lower() == bt_name.lower()]
    if df_bt.empty:
        return pd.Series({0: 1.0})

    df_bt = df_bt.sort_values("year")
    multipliers: dict[int, float] = {}
    for offset, (_, row) in enumerate(df_bt.iterrows()):
        m = pd.to_numeric(row["multiplier"], errors="coerce")
        multipliers[offset] = float(m) if np.isfinite(m) else 1.0
    return pd.Series(multipliers)


def build_empirical_p_series(
    years: list[int],
    outbreak_year: int,
    shape: pd.Series,
) -> pd.Series:
    """Map an empirical shape (offset 0..k) onto absolute calendar years."""
    p = pd.Series(1.0, index=sorted(set(years)), dtype=float)
    for offset, mult in shape.items():
        y = outbreak_year + int(offset)
        if y in p.index:
            p.loc[y] = float(mult)
    return p


def get_empirical_earthquake_shape(earthquake_df: pd.DataFrame, bt_name: str) -> pd.Series:
    """Return Series of multipliers (offset 0..k) for the given building type from Canterbury profile."""
    if earthquake_df is None or earthquake_df.empty:
        return pd.Series({0: 1.0})
    df_bt = earthquake_df[
        earthquake_df["building_type"].astype(str).str.strip().str.lower() == bt_name.strip().lower()
    ]
    if df_bt.empty:
        return pd.Series({0: 1.0})
    df_bt = df_bt.sort_values("offset")
    multipliers = {}
    for _, row in df_bt.iterrows():
        o = int(row["offset"])
        m = pd.to_numeric(row["multiplier"], errors="coerce")
        multipliers[o] = float(m) if np.isfinite(m) else 1.0
    return pd.Series(multipliers) if multipliers else pd.Series({0: 1.0})


def apply_earthquake_profile_mode(shape: pd.Series, mode: str) -> pd.Series:
    """Apply earthquake profile mode so numbers stay plausible (ECM-style or Ensembled)."""
    if mode == "Full (empirical)":
        return shape.copy()
    if mode == "Dip only (cap at 1.0)":
        return shape.clip(upper=1.0)
    if mode == "ECM-style (smooth return to 1.0)":
        # Use empirical dip in year 0 (capped at 1); then linear ramp from dip to 1.0 (error correction).
        out = shape.copy()
        offsets = sorted(out.index)
        if not offsets:
            return out
        dip_val = min(float(out.iloc[0]), 1.0)
        n = len(offsets)
        for i, o in enumerate(offsets):
            if i == 0:
                out.loc[o] = dip_val
            else:
                frac = i / (n - 1) if n > 1 else 1.0
                out.loc[o] = dip_val + (1.0 - dip_val) * frac
        return out.clip(upper=1.0)
    if mode == "Ensembled (damped overshoot)":
        # Damp overshoot toward 1.0: keep 30% of the deviation above 1.
        out = shape.copy()
        for o in out.index:
            m = float(out.loc[o])
            if m > 1.0:
                out.loc[o] = 1.0 + (m - 1.0) * 0.3
        return out
    return shape.copy()


# =============================
# Compute forecasts – VALUE (with inflation)
# =============================
region_base_val = base_value[base_value["region"].astype(str).str.lower() == region.lower()].copy()
region_base_val["bt_norm"] = region_base_val["building type"].astype(str).str.strip().str.lower()
value_growth_long["bt_norm"] = value_growth_long["building type"].astype(str).str.strip().str.lower()

val_enriched = region_base_val.merge(
    value_growth_long[["bt_norm", "growth_factor_value"]], on="bt_norm", how="left"
)
if shock_on and not value_growth_long_shock.empty and "growth_factor_value_shock" in value_growth_long_shock.columns:
    vg_shock = value_growth_long_shock.copy()
    vg_shock["bt_norm"] = vg_shock["building type"].astype(str).str.strip().str.lower()
    val_enriched = val_enriched.merge(
        vg_shock[["bt_norm", "growth_factor_value_shock"]], on="bt_norm", how="left"
    )
else:
    val_enriched["growth_factor_value_shock"] = np.nan

inflation_rate = infl_pct / 100.0
n_years = int(year - 2024)

years_range = list(range(2025, int(year) + 1))
p_series = build_shock_multiplier(
    years_range,
    shock_start_year,
    float(drop_pct),
    recovery_years,
    float(overshoot_pct),
    float(overshoot_years),
)
cumul_shock = cumulative_shock_multiplier(p_series, 2025, int(year)) if shock_on else 1.0
recovery_yr = recovery_year_where_p_crosses_one(p_series, shock_start_year) if shock_on else None

# Pandemic empirical profile: build its own p-series and cumulative multiplier
if pandemic_on:
    covid_shape = get_empirical_pandemic_shape(
        covid_profile,
        region_name=region,
        bt_name=pandemic_target,
    )
    p_pandemic = build_empirical_p_series(years_range, int(pandemic_year), covid_shape)
    cumul_pandemic = cumulative_shock_multiplier(p_pandemic, 2025, int(year))
else:
    p_pandemic = None
    cumul_pandemic = 1.0

# Earthquake: per-region empirical profile or generic parametric (regions without data).
cumul_earthquake_per_bt = pd.Series(dtype=float)
p_earthquake_by_bt = {}
earthquake_source_label = ""
if earthquake_on:
    eq_year = int(earthquake_year)
    # Filter to selected region if we have a combined profile with region column.
    profile_for_region = pd.DataFrame()
    if not earthquake_profile_all.empty and "region" in earthquake_profile_all.columns:
        profile_for_region = earthquake_profile_all[
            earthquake_profile_all["region"].astype(str).str.strip().str.lower() == region.strip().lower()
        ].copy()
    use_empirical = (
        region in REGIONS_WITH_EARTHQUAKE_PROFILE and not profile_for_region.empty
    )
    if use_empirical:
        # Per-region empirical profile (Canterbury, Wellington, Rest of South Island).
        event_labels = {
            "Canterbury Region": "Canterbury 2011",
            "Wellington Region": "Wellington 2013",
            "Rest of South Island": "Rest of South Island 2016",
        }
        earthquake_source_label = event_labels.get(region, region)
        building_types_in_profile = profile_for_region["building_type"].astype(str).str.strip().unique()
        for bt in building_types_in_profile:
            shape = get_empirical_earthquake_shape(profile_for_region, bt)
            shape = apply_earthquake_profile_mode(shape, earthquake_profile_mode)
            p_bt = build_empirical_p_series(years_range, eq_year, shape)
            p_earthquake_by_bt[bt] = p_bt
            cumul_earthquake_per_bt[bt] = cumulative_shock_multiplier(p_bt, 2025, int(year))
    else:
        # Generic parametric scenario (Option C) for regions without empirical data.
        earthquake_source_label = "generic parametric (no empirical data for this region)"
        p_generic = build_shock_multiplier(
            years_range, eq_year, float(eq_generic_dip_pct), int(eq_generic_recovery_years), 0.0, 0.0
        )
        cumul_generic = cumulative_shock_multiplier(p_generic, 2025, int(year))
        building_types_for_region = region_base_val["building type"].astype(str).str.strip().unique().tolist()
        for bt in building_types_for_region:
            if bt:
                p_earthquake_by_bt[bt] = p_generic
                cumul_earthquake_per_bt[bt] = cumul_generic

# Flood: per-region empirical profile or generic parametric (regions without data).
cumul_flood_per_bt = pd.Series(dtype=float)
p_flood_by_bt = {}
flood_source_label = ""
if flood_on:
    f_year = int(flood_year)
    profile_flood_region = pd.DataFrame()
    if not flood_profile_all.empty and "region" in flood_profile_all.columns:
        profile_flood_region = flood_profile_all[
            flood_profile_all["region"].astype(str).str.strip().str.lower() == region.strip().lower()
        ].copy()
    use_flood_empirical = (
        region in REGIONS_WITH_FLOOD_PROFILE and not profile_flood_region.empty
    )
    if use_flood_empirical:
        flood_source_label = f"{region} (empirical)"
        building_types_flood = profile_flood_region["building_type"].astype(str).str.strip().unique()
        for bt in building_types_flood:
            shape = get_empirical_earthquake_shape(profile_flood_region, bt)
            p_bt = build_empirical_p_series(years_range, f_year, shape)
            p_flood_by_bt[bt] = p_bt
            cumul_flood_per_bt[bt] = cumulative_shock_multiplier(p_bt, 2025, int(year))
    else:
        flood_source_label = "generic parametric (no empirical data for this region)"
        p_generic_f = build_shock_multiplier(
            years_range, f_year, float(flood_generic_dip_pct), int(flood_generic_recovery_years), 0.0, 0.0
        )
        cumul_generic_f = cumulative_shock_multiplier(p_generic_f, 2025, int(year))
        building_types_f = region_base_val["building type"].astype(str).str.strip().unique().tolist()
        for bt in building_types_f:
            if bt:
                p_flood_by_bt[bt] = p_generic_f
                cumul_flood_per_bt[bt] = cumul_generic_f

# Phase lengths for two-scenario compounding when generic shock is on
recovery_end = shock_start_year + recovery_years + (
    2 * overshoot_years if (overshoot_years and float(overshoot_pct)) else 0
)
n_before = max(0, min(shock_start_year - 2025, int(year) - 2024))
n_shock = (
    max(0, min(recovery_end - shock_start_year + 1, int(year) - shock_start_year + 1))
    if int(year) >= shock_start_year
    else 0
)
n_after = max(0, int(year) - recovery_end)

val_enriched["value"] = (
    val_enriched["value"]
    .astype(str)
    .str.replace(",", "", regex=False)
    .str.replace("$", "", regex=False)
)
val_enriched["value"] = pd.to_numeric(val_enriched["value"], errors="coerce")
val_enriched["growth_factor_value"] = pd.to_numeric(val_enriched["growth_factor_value"], errors="coerce")
val_enriched["growth_factor_value_shock"] = pd.to_numeric(
    val_enriched["growth_factor_value_shock"], errors="coerce"
)

if val_enriched["growth_factor_value"].dropna().abs().median() > 1.0:
    val_enriched["growth_factor_value"] = val_enriched["growth_factor_value"] / 100.0
if val_enriched["growth_factor_value_shock"].dropna().abs().median() > 1.0:
    val_enriched["growth_factor_value_shock"] = (
        val_enriched["growth_factor_value_shock"] / 100.0
    )

# No horizon dampening: use raw growth factors (merged categories may be more stable)
G_NEUTRAL_VALUE = 0.0

use_two_phase_value = (
    shock_on
    and shock_apply_to in ("Values", "Both")
    and n_shock > 0
    and val_enriched["growth_factor_value_shock"].notna().any()
)
if use_two_phase_value:
    g_norm = val_enriched["growth_factor_value"].fillna(G_NEUTRAL_VALUE)
    g_shock = val_enriched["growth_factor_value_shock"].fillna(g_norm)
    infl_norm = inflation_rate
    infl_shock = infl_shock_pct / 100.0
    compound_before = np.power(1.0 + g_norm, n_before) * np.power(1.0 + infl_norm, n_before)
    compound_shock = np.power(1.0 + g_shock, n_shock) * np.power(1.0 + infl_shock, n_shock)
    compound_after = np.power(1.0 + g_norm, n_after) * np.power(1.0 + infl_norm, n_after)
    val_enriched["forecast_value"] = (
        val_enriched["value"].astype(float)
        * compound_before
        * compound_shock
        * compound_after
        * cumul_shock
        * cumul_pandemic
    )
else:
    val_enriched["combined_growth_val"] = (1.0 + val_enriched["growth_factor_value"].fillna(G_NEUTRAL_VALUE)) * (
        1.0 + inflation_rate
    )
    val_enriched["forecast_value"] = val_enriched["value"] * np.power(
        val_enriched["combined_growth_val"], n_years
    )
    if shock_on and shock_apply_to in ("Values", "Both"):
        val_enriched["forecast_value"] = val_enriched["forecast_value"] * cumul_shock
    if pandemic_on:
        val_enriched["forecast_value"] = val_enriched["forecast_value"] * cumul_pandemic

if earthquake_on and not cumul_earthquake_per_bt.empty:
    bt_map = val_enriched["building type"].astype(str).str.strip()
    val_enriched["forecast_value"] = (
        val_enriched["forecast_value"]
        * bt_map.map(cumul_earthquake_per_bt).fillna(1.0).values
    )
if flood_on and not cumul_flood_per_bt.empty:
    bt_map_f = val_enriched["building type"].astype(str).str.strip()
    val_enriched["forecast_value"] = (
        val_enriched["forecast_value"]
        * bt_map_f.map(cumul_flood_per_bt).fillna(1.0).values
    )

agg_value = (
    val_enriched.groupby("building type", dropna=False, as_index=False)["forecast_value"]
    .sum()
)
agg_value["Total Value (NZD, millions)"] = agg_value["forecast_value"] / 1_000_000.0
agg_value = agg_value.sort_values("Total Value (NZD, millions)", ascending=False)


# =============================
# Compute forecasts – COUNT (no inflation)
# =============================
if not base_count.empty:
    region_base_cnt = base_count[base_count["region"].astype(str).str.lower() == region.lower()].copy()
    region_base_cnt["bt_norm"] = region_base_cnt["building type"].astype(str).str.strip().str.lower()
    if not count_growth_long.empty:
        count_growth_long["bt_norm"] = count_growth_long["building type"].astype(str).str.strip().str.lower()
    if not count_growth_long_shock.empty and "growth_factor_count_shock" in count_growth_long_shock.columns:
        count_growth_long_shock = count_growth_long_shock.copy()
        count_growth_long_shock["bt_norm"] = (
            count_growth_long_shock["building type"].astype(str).str.strip().str.lower()
        )

    cnt_enriched = (
        region_base_cnt.merge(
            count_growth_long[["bt_norm", "growth_factor_count"]], on="bt_norm", how="left"
        )
        if not count_growth_long.empty
        else region_base_cnt.assign(growth_factor_count=np.nan)
    )
    if shock_on and not count_growth_long_shock.empty and "growth_factor_count_shock" in count_growth_long_shock.columns:
        cnt_enriched = cnt_enriched.merge(
            count_growth_long_shock[["bt_norm", "growth_factor_count_shock"]],
            on="bt_norm",
            how="left",
        )
    else:
        cnt_enriched["growth_factor_count_shock"] = np.nan

    cnt_enriched[count_numeric_col] = (
        cnt_enriched[count_numeric_col]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
    )
    cnt_enriched[count_numeric_col] = pd.to_numeric(cnt_enriched[count_numeric_col], errors="coerce")
    cnt_enriched["growth_factor_count"] = pd.to_numeric(
        cnt_enriched["growth_factor_count"], errors="coerce"
    )
    cnt_enriched["growth_factor_count_shock"] = pd.to_numeric(
        cnt_enriched["growth_factor_count_shock"], errors="coerce"
    )

    if cnt_enriched["growth_factor_count"].dropna().abs().median() > 1.0:
        cnt_enriched["growth_factor_count"] = cnt_enriched["growth_factor_count"] / 100.0
    if cnt_enriched["growth_factor_count_shock"].dropna().abs().median() > 1.0:
        cnt_enriched["growth_factor_count_shock"] = (
            cnt_enriched["growth_factor_count_shock"] / 100.0
        )

    G_NEUTRAL_COUNT = 0.0
    use_two_phase_count = (
        shock_on
        and shock_apply_to in ("Counts", "Both")
        and n_shock > 0
        and cnt_enriched["growth_factor_count_shock"].notna().any()
    )
    if use_two_phase_count:
        g_cnt_norm = cnt_enriched["growth_factor_count"].fillna(G_NEUTRAL_COUNT)
        g_cnt_shock = cnt_enriched["growth_factor_count_shock"].fillna(g_cnt_norm)
        compound_cnt_before = np.power(1.0 + g_cnt_norm, n_before)
        compound_cnt_shock = np.power(1.0 + g_cnt_shock, n_shock)
        compound_cnt_after = np.power(1.0 + g_cnt_norm, n_after)
        cnt_enriched["forecast_count"] = (
            cnt_enriched[count_numeric_col].astype(float)
            * compound_cnt_before
            * compound_cnt_shock
            * compound_cnt_after
            * cumul_shock
            * cumul_pandemic
        )
    else:
        cnt_enriched["combined_growth_cnt"] = 1.0 + cnt_enriched["growth_factor_count"].fillna(
            G_NEUTRAL_COUNT
        )
        cnt_enriched["forecast_count"] = cnt_enriched[count_numeric_col] * np.power(
            cnt_enriched["combined_growth_cnt"], n_years
        )
        if shock_on and shock_apply_to in ("Counts", "Both"):
            cnt_enriched["forecast_count"] = cnt_enriched["forecast_count"] * cumul_shock
        if pandemic_on:
            cnt_enriched["forecast_count"] = cnt_enriched["forecast_count"] * cumul_pandemic

    if earthquake_on and not cumul_earthquake_per_bt.empty:
        bt_map_cnt = cnt_enriched["building type"].astype(str).str.strip()
        cnt_enriched["forecast_count"] = (
            cnt_enriched["forecast_count"]
            * bt_map_cnt.map(cumul_earthquake_per_bt).fillna(1.0).values
        )
    if flood_on and not cumul_flood_per_bt.empty:
        bt_map_cnt_f = cnt_enriched["building type"].astype(str).str.strip()
        cnt_enriched["forecast_count"] = (
            cnt_enriched["forecast_count"]
            * bt_map_cnt_f.map(cumul_flood_per_bt).fillna(1.0).values
        )

    agg_count = (
        cnt_enriched.groupby("building type", dropna=False, as_index=False)["forecast_count"]
        .sum()
    )
    agg_count = agg_count.sort_values("forecast_count", ascending=False)
else:
    agg_count = pd.DataFrame(columns=["building type", "forecast_count"])


# =============================
# Outputs (merged table + stacked single-bar charts)
# =============================
merged = agg_value[["building type", "forecast_value"]].rename(columns={"forecast_value": "_fv"})
if not agg_count.empty:
    merged = merged.merge(
        agg_count[["building type", "forecast_count"]], on="building type", how="outer"
    )
else:
    merged["forecast_count"] = np.nan

merged["_fv_millions"] = merged["_fv"] / 1_000_000.0
merged["Total Value (NZD, millions, rounded)"] = merged["_fv_millions"].round(0).astype("Int64")
merged["Forecast Count (rounded)"] = merged["forecast_count"].round(0).astype("Int64")

merged = merged.sort_values("Total Value (NZD, millions, rounded)", ascending=False)

st.subheader(f"Forecast summary – {region} ({method_label})")
_row_h = 36
_header_h = 56
st.dataframe(
    merged[
        ["building type", "Total Value (NZD, millions, rounded)", "Forecast Count (rounded)"]
    ].reset_index(drop=True),
    use_container_width=True,
    height=int(len(merged) * _row_h + _header_h),
)

if shock_on:
    st.subheader("Generic shock multiplier p(t)")
    chart_p = pd.DataFrame({"year": p_series.index, "p": p_series.values})
    rule_1 = (
        alt.Chart(pd.DataFrame({"y": [1.0]}))
        .mark_rule(strokeDash=[4, 2], color="gray")
        .encode(y="y:Q")
    )
    line_p = (
        alt.Chart(chart_p)
        .mark_line(point=True)
        .encode(
            x=alt.X("year:Q", title="Year"),
            y=alt.Y(
                "p:Q",
                title="p(t)",
                scale=alt.Scale(domainMin=0, domainMax=1.2 if overshoot_pct else 1.05),
            ),
        )
    )
    st.altair_chart(alt.layer(rule_1, line_p).properties(height=280), use_container_width=True)
    if recovery_yr is not None:
        st.caption(f"Recovery year (p ≥ 1.0): **{recovery_yr}**")

if pandemic_on and p_pandemic is not None:
    st.subheader("Empirical pandemic profile p(t) (COVID-like)")
    chart_pp = pd.DataFrame({"year": p_pandemic.index, "p": p_pandemic.values})
    rule_1b = (
        alt.Chart(pd.DataFrame({"y": [1.0]}))
        .mark_rule(strokeDash=[4, 2], color="gray")
        .encode(y="y:Q")
    )
    line_pp = (
        alt.Chart(chart_pp)
        .mark_line(point=True, color="orange")
        .encode(
            x=alt.X("year:Q", title="Year"),
            y=alt.Y("p:Q", title="p(t)", scale=alt.Scale(domainMin=0, domainMax=max(1.3, chart_pp["p"].max() + 0.05))),
        )
    )
    st.altair_chart(alt.layer(rule_1b, line_pp).properties(height=280), use_container_width=True)
    st.caption(
        f"Profile based on 2020–2022 {pandemic_target} values for {region} "
        "(or national average if regional data were thin)."
    )

if earthquake_on and p_earthquake_by_bt:
    st.subheader(f"Earthquake profile p(t) by building type ({earthquake_source_label} → chosen year)")
    eq_chart_dfs = []
    for bt, p_bt in p_earthquake_by_bt.items():
        eq_chart_dfs.append(
            pd.DataFrame({"year": p_bt.index, "p": p_bt.values, "building_type": bt})
        )
    eq_chart_df = pd.concat(eq_chart_dfs, ignore_index=True)
    rule_eq = (
        alt.Chart(pd.DataFrame({"y": [1.0]}))
        .mark_rule(strokeDash=[4, 2], color="gray")
        .encode(y="y:Q")
    )
    line_eq = (
        alt.Chart(eq_chart_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("year:Q", title="Year"),
            y=alt.Y("p:Q", title="p(t)"),
            color=alt.Color("building_type:N", title="Building type"),
            tooltip=["year", "building_type", "p"],
        )
        .properties(height=320)
    )
    st.altair_chart(alt.layer(rule_eq, line_eq).configure_legend(orient="bottom"), use_container_width=True)
    st.caption(
        f"Profile: {earthquake_source_label}. Applied from year {earthquake_year}. "
        + (f"Mode: {earthquake_profile_mode}. " if "parametric" not in earthquake_source_label else f"Dip {eq_generic_dip_pct}%, recovery {eq_generic_recovery_years} years. ")
        + "Forecasts are multiplied by this profile per building type."
    )

if flood_on and p_flood_by_bt:
    st.subheader(f"Flood profile p(t) by building type ({flood_source_label} → chosen year)")
    fl_chart_dfs = []
    for bt, p_bt in p_flood_by_bt.items():
        fl_chart_dfs.append(
            pd.DataFrame({"year": p_bt.index, "p": p_bt.values, "building_type": bt})
        )
    fl_chart_df = pd.concat(fl_chart_dfs, ignore_index=True)
    rule_fl = (
        alt.Chart(pd.DataFrame({"y": [1.0]}))
        .mark_rule(strokeDash=[4, 2], color="gray")
        .encode(y="y:Q")
    )
    line_fl = (
        alt.Chart(fl_chart_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("year:Q", title="Year"),
            y=alt.Y("p:Q", title="p(t)"),
            color=alt.Color("building_type:N", title="Building type"),
            tooltip=["year", "building_type", "p"],
        )
        .properties(height=320)
    )
    st.altair_chart(alt.layer(rule_fl, line_fl).configure_legend(orient="bottom"), use_container_width=True)
    st.caption(
        f"Profile: {flood_source_label}. Applied from year {flood_year}. "
        + (f"Dip {flood_generic_dip_pct}%, recovery {flood_generic_recovery_years} years. " if "parametric" in flood_source_label else "")
        + "Forecasts are multiplied by this profile per building type."
    )

# =============================
# Canterbury 2011 – empirical impact (table + chart); only when Canterbury selected
# =============================
if (
    region == "Canterbury Region"
    and earthquake_hist is not None
    and not earthquake_hist.empty
):
    st.subheader("Canterbury 2011 earthquake – empirical impact by building type")
    st.caption("Historical index: Value / 2007–2010 mean. Sliders above remain the generic stress tool.")
    eq_hist = earthquake_hist.copy()
    eq_hist["year"] = pd.to_numeric(eq_hist["year"], errors="coerce")
    eq_hist["index"] = pd.to_numeric(eq_hist["index"], errors="coerce")
    eq_pivot = eq_hist.pivot_table(
        index="building_type", columns="year", values="index", aggfunc="first"
    ).reset_index()
    year_cols = [c for c in eq_pivot.columns if c != "building_type"]
    for c in year_cols:
        eq_pivot[c] = eq_pivot[c].round(4)
    st.dataframe(eq_pivot, use_container_width=True)
    eq_hist_plot = eq_hist.copy()
    if not eq_hist_plot.empty:
        chart_eq_hist = (
            alt.Chart(eq_hist_plot)
            .mark_line(point=True)
            .encode(
                x=alt.X("year:Q", title="Year"),
                y=alt.Y("index:Q", title="Index (Value / 2007–2010 mean)"),
                color=alt.Color("building_type:N", title="Building type"),
                tooltip=["year", "building_type", "index"],
            )
            .properties(height=320)
            .configure_legend(orient="bottom")
        )
        st.altair_chart(chart_eq_hist, use_container_width=True)

_chart_h = max(320, int(len(merged) * 22))

# =============================
# Historical 2015–2024 index chart
# =============================
hist_plot = hist_index[
    (hist_index["region"].astype(str).str.lower() == region.lower())
    & (hist_index["year"].between(2015, 2024))
].copy()

if not hist_plot.empty:
    st.subheader("Historical index 2015–2024 (Value / 2015–2019 mean)")
    chart_hist = (
        alt.Chart(hist_plot)
        .mark_line(point=True)
        .encode(
            x=alt.X("year:Q", title="Year"),
            y=alt.Y("index:Q", title="Index (relative to 2015–2019 mean)"),
            color=alt.Color("building_type:N", title="Building type"),
            tooltip=["year", "building_type", "index"],
        )
        .properties(height=320)
        .configure_legend(orient="bottom")
    )
    st.altair_chart(chart_hist, use_container_width=True)

val_stack = merged[["building type", "Total Value (NZD, millions, rounded)"]].rename(
    columns={"Total Value (NZD, millions, rounded)": "amount"}
).copy()
val_stack["metric"] = "Value"

if val_stack["amount"].fillna(0).sum() > 0:
    val_stack["amount"] = pd.to_numeric(val_stack["amount"], errors="coerce").astype(float)
    chart_val = (
        alt.Chart(val_stack)
        .mark_bar()
        .encode(
            y=alt.Y("metric:N", title=""),
            x=alt.X("amount:Q", title="Total Value (NZD, millions)"),
            color=alt.Color("building type:N", title="Building type"),
            tooltip=[
                alt.Tooltip("building type:N", title="Building type"),
                alt.Tooltip("amount:Q", title="Value (NZD, millions)", format=",.0f"),
            ],
        )
        .properties(height=_chart_h, title="Value Forecast by Building Type")
        .configure_legend(orient="bottom")
    )
    st.altair_chart(chart_val, use_container_width=True)

if "Forecast Count (rounded)" in merged.columns and merged["Forecast Count (rounded)"].notna().any():
    cnt_stack = merged[["building type", "Forecast Count (rounded)"]].rename(
        columns={"Forecast Count (rounded)": "amount"}
    ).copy()
    cnt_stack["metric"] = "Count"

    if cnt_stack["amount"].fillna(0).sum() > 0:
        cnt_stack["amount"] = pd.to_numeric(cnt_stack["amount"], errors="coerce").astype(float)
        chart_cnt = (
            alt.Chart(cnt_stack)
            .mark_bar()
            .encode(
                y=alt.Y("metric:N", title=""),
                x=alt.X("amount:Q", title="Forecast Count"),
                color=alt.Color("building type:N", title="Building type"),
                tooltip=[
                    alt.Tooltip("building type:N", title="Building type"),
                    alt.Tooltip("amount:Q", title="Count", format=",.0f"),
                ],
            )
            .properties(height=_chart_h, title="Count Forecast by Building Type")
            .configure_legend(orient="bottom")
        )
        st.altair_chart(chart_cnt, use_container_width=True)

