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

st.set_page_config(page_title="New Zealand building forecast dashboard", layout="wide")

st.title("New Zealand building value and count forecasts")
st.caption(
    "Select the REGION and YEAR you want the forecast for. "
    "Choose a forecasting method and develop scenario combinations of GDP Growth, Population Growth, Inflation Rate, and Fiscal Policy. "
    "Value forecasts use lagged count growth (Δ log Counts) as a regressor, so counts and values are linked. "
    "Residential = houses, townhouses, apartments, etc.; Institutional = Healthcare + Education; Commercial = Commercial + Temporary Accommodation + Sociocultural. No horizon dampening applied."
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
    govt_label = st.radio("Fiscal Policy", options=["Limitted regulation", "Expanded regulation"], index=0, horizontal=True)
    infl_pct = st.slider("Inflation rate (%)", min_value=0, max_value=8, value=2, step=1)

    st.header("Shock + Recovery")
    shock_on = st.checkbox("Apply shock", value=False, help="Apply performance multiplier p(t): drop, linear recovery, optional overshoot.")
    shock_start_year = st.number_input("Shock start year", min_value=2025, max_value=2090, value=2030, step=1)
    drop_pct = st.slider("Drop (%)", min_value=0, max_value=50, value=20, step=1, help="Initial drop: p = 1 - drop%")
    recovery_years = st.slider("Recovery years", min_value=1, max_value=30, value=5, step=1, help="Linear recovery to 1 over this many years")
    overshoot_pct = st.slider("Overshoot (%)", min_value=0, max_value=50, value=0, step=1, help="Optional: overshoot above 1 after recovery")
    overshoot_years = st.slider("Overshoot years", min_value=0, max_value=15, value=0, step=1, help="Years to overshoot up, then same to decay back to 1")
    shock_apply_to = st.radio("Apply shock to", options=["Counts", "Values", "Both"], index=2, horizontal=True)
    st.caption("Scenario during shock (macro assumptions for shock period):")
    gdp_shock_pct = st.slider("GDP during shock (%)", min_value=-5, max_value=8, value=0, step=1)
    pop_shock_pct = st.slider("Pop during shock (%)", min_value=-2, max_value=8, value=0, step=1)
    infl_shock_pct = st.slider("Inflation during shock (%)", min_value=0, max_value=12, value=3, step=1)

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

try:
    values_growth = load_csv(values_growth_file)
    count_growth = load_csv(count_growth_file)
    present_values = load_csv("present_values.csv")
except Exception as e:
    st.error(f"Data load error: {e}")
    st.error(f"Using method «{method_label}» – loading: {values_growth_file} and {count_growth_file}. Run pipeline_new_methods.py to generate these files.")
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
RESIDENTIAL_SOURCE_TYPES = ["townhouses", "houses", "apartments", "domestic outbuildings", "retirement village"]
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
    mapped = s.map({
        "0": 0, "1": 1,
        "national": 0, "nat": 0, "labour": 1, "labor": 1, "lab": 1,
        "Limitted regulation": 0, "Expanded regulation": 1,
    })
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
count_growth_long = sel_count_row.melt(
    id_vars=["gdp_chg", "pop_chg", "govt"], var_name="building type", value_name="growth_factor_count"
) if not sel_count_row.empty else pd.DataFrame(columns=["building type", "growth_factor_count"])

if shock_on and not sel_value_row_shock.empty:
    value_growth_long_shock = sel_value_row_shock.melt(
        id_vars=["gdp_chg", "pop_chg", "govt"], var_name="building type", value_name="growth_factor_value_shock"
    )
else:
    value_growth_long_shock = pd.DataFrame(columns=["building type", "growth_factor_value_shock"])
if shock_on and not sel_count_row_shock.empty:
    count_growth_long_shock = sel_count_row_shock.melt(
        id_vars=["gdp_chg", "pop_chg", "govt"], var_name="building type", value_name="growth_factor_count_shock"
    )
else:
    count_growth_long_shock = pd.DataFrame(columns=["building type", "growth_factor_count_shock"])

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
    years_range, shock_start_year, float(drop_pct), recovery_years,
    float(overshoot_pct), float(overshoot_years),
)
cumul_shock = cumulative_shock_multiplier(p_series, 2025, int(year)) if shock_on else 1.0
recovery_yr = recovery_year_where_p_crosses_one(p_series, shock_start_year) if shock_on else None

# Phase lengths for two-scenario compounding when shock is on
recovery_end = shock_start_year + recovery_years + (2 * overshoot_years if (overshoot_years and float(overshoot_pct)) else 0)
n_before = max(0, min(shock_start_year - 2025, int(year) - 2024))
n_shock = max(0, min(recovery_end - shock_start_year + 1, int(year) - shock_start_year + 1)) if int(year) >= shock_start_year else 0
n_after = max(0, int(year) - recovery_end)

val_enriched["value"] = (
    val_enriched["value"].astype(str).str.replace(",", "", regex=False).str.replace("$", "", regex=False)
)
val_enriched["value"] = pd.to_numeric(val_enriched["value"], errors="coerce")
val_enriched["growth_factor_value"] = pd.to_numeric(val_enriched["growth_factor_value"], errors="coerce")
val_enriched["growth_factor_value_shock"] = pd.to_numeric(val_enriched["growth_factor_value_shock"], errors="coerce")

if val_enriched["growth_factor_value"].dropna().abs().median() > 1.0:
    val_enriched["growth_factor_value"] = val_enriched["growth_factor_value"] / 100.0
if val_enriched["growth_factor_value_shock"].dropna().abs().median() > 1.0:
    val_enriched["growth_factor_value_shock"] = val_enriched["growth_factor_value_shock"] / 100.0

# No horizon dampening: use raw growth factors (merged categories may be more stable)
G_NEUTRAL_VALUE = 0.0

use_two_phase_value = (
    shock_on and shock_apply_to in ("Values", "Both") and n_shock > 0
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
        val_enriched["value"].astype(float) * compound_before * compound_shock * compound_after * cumul_shock
    )
else:
    val_enriched["combined_growth_val"] = (1.0 + val_enriched["growth_factor_value"].fillna(G_NEUTRAL_VALUE)) * (1.0 + inflation_rate)
    val_enriched["forecast_value"] = val_enriched["value"] * np.power(val_enriched["combined_growth_val"], n_years)
    if shock_on and shock_apply_to in ("Values", "Both"):
        val_enriched["forecast_value"] = val_enriched["forecast_value"] * cumul_shock

agg_value = val_enriched.groupby("building type", dropna=False, as_index=False)["forecast_value"].sum()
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
        count_growth_long_shock["bt_norm"] = count_growth_long_shock["building type"].astype(str).str.strip().str.lower()

    cnt_enriched = region_base_cnt.merge(
        count_growth_long[["bt_norm", "growth_factor_count"]], on="bt_norm", how="left"
    ) if not count_growth_long.empty else region_base_cnt.assign(growth_factor_count=np.nan)
    if shock_on and not count_growth_long_shock.empty and "growth_factor_count_shock" in count_growth_long_shock.columns:
        cnt_enriched = cnt_enriched.merge(
            count_growth_long_shock[["bt_norm", "growth_factor_count_shock"]], on="bt_norm", how="left"
        )
    else:
        cnt_enriched["growth_factor_count_shock"] = np.nan

    cnt_enriched[count_numeric_col] = (
        cnt_enriched[count_numeric_col].astype(str).str.replace(",", "", regex=False).str.replace("$", "", regex=False)
    )
    cnt_enriched[count_numeric_col] = pd.to_numeric(cnt_enriched[count_numeric_col], errors="coerce")
    cnt_enriched["growth_factor_count"] = pd.to_numeric(cnt_enriched["growth_factor_count"], errors="coerce")
    cnt_enriched["growth_factor_count_shock"] = pd.to_numeric(cnt_enriched["growth_factor_count_shock"], errors="coerce")

    if cnt_enriched["growth_factor_count"].dropna().abs().median() > 1.0:
        cnt_enriched["growth_factor_count"] = cnt_enriched["growth_factor_count"] / 100.0
    if cnt_enriched["growth_factor_count_shock"].dropna().abs().median() > 1.0:
        cnt_enriched["growth_factor_count_shock"] = cnt_enriched["growth_factor_count_shock"] / 100.0

    G_NEUTRAL_COUNT = 0.0
    use_two_phase_count = (
        shock_on and shock_apply_to in ("Counts", "Both") and n_shock > 0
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
            * compound_cnt_before * compound_cnt_shock * compound_cnt_after * cumul_shock
        )
    else:
        cnt_enriched["combined_growth_cnt"] = 1.0 + cnt_enriched["growth_factor_count"].fillna(G_NEUTRAL_COUNT)
        cnt_enriched["forecast_count"] = cnt_enriched[count_numeric_col] * np.power(cnt_enriched["combined_growth_cnt"], n_years)
        if shock_on and shock_apply_to in ("Counts", "Both"):
            cnt_enriched["forecast_count"] = cnt_enriched["forecast_count"] * cumul_shock

    agg_count = cnt_enriched.groupby("building type", dropna=False, as_index=False)["forecast_count"].sum()
    agg_count = agg_count.sort_values("forecast_count", ascending=False)
else:
    agg_count = pd.DataFrame(columns=["building type", "forecast_count"])

# =============================
# Outputs (merged table + stacked single-bar charts)
# =============================

merged = agg_value[["building type", "forecast_value"]].rename(columns={"forecast_value":"_fv"})
if not agg_count.empty:
    merged = merged.merge(agg_count[["building type","forecast_count"]], on="building type", how="outer")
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
    merged[["building type","Total Value (NZD, millions, rounded)","Forecast Count (rounded)"]].reset_index(drop=True),
    use_container_width=True,
    height=int(len(merged) * _row_h + _header_h)
)

if shock_on:
    st.subheader("Shock multiplier p(t)")
    chart_p = pd.DataFrame({"year": p_series.index, "p": p_series.values})
    rule_1 = alt.Chart(pd.DataFrame({"y": [1.0]})).mark_rule(strokeDash=[4, 2], color="gray").encode(y="y:Q")
    line_p = alt.Chart(chart_p).mark_line(point=True).encode(
        x=alt.X("year:Q", title="Year"),
        y=alt.Y("p:Q", title="p(t)", scale=alt.Scale(domainMin=0, domainMax=1.2 if overshoot_pct else 1.05)),
    )
    st.altair_chart(alt.layer(rule_1, line_p).properties(height=280), use_container_width=True)
    if recovery_yr is not None:
        st.caption(f"Recovery year (p ≥ 1.0): **{recovery_yr}**")

_chart_h = max(320, int(len(merged) * 22))

val_stack = merged[["building type","Total Value (NZD, millions, rounded)"]].rename(
    columns={"Total Value (NZD, millions, rounded)":"amount"}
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
    cnt_stack = merged[["building type","Forecast Count (rounded)"]].rename(
        columns={"Forecast Count (rounded)":"amount"}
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
