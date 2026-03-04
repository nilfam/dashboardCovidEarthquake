# -*- coding: utf-8 -*-
"""Pipeline New Methods – Multi-method forecasting (GAM, ECM, Pooled, Huber, Ensembled).

Produces growth tables per method for use with dashboard_new_models.py:
  - GAM (Generalized Additive Model)
  - ECM (Error-correction style linear / Ridge)
  - Pooled (type dummies, single model)
  - Robust (Huber)
  - Ensembled (Weighted average of the above four)

Outputs (in project root):
  count_growth_table_{gam|ecm|pooled|huber|ensemble}.csv
  growth_table_{gam|ecm|pooled|huber|ensemble}.csv  (values)
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

try:
    from pygam import LinearGAM, s, l
    _HAS_PYGAM = True
except Exception:
    _HAS_PYGAM = False

# ---------------------------------------------------------------------------
# Data loading (same logic as pipeline_forecast.py up to count_chg / values_chg)
# ---------------------------------------------------------------------------

# Residential
df = pd.read_excel('Final Residential Regional.xlsx', header=[0, 1, 2])
df.columns = ['Year'] + list(df.columns[1:])
df_melted = pd.melt(df, id_vars='Year', var_name='Variable', value_name='Value')
df_melted[['Region', 'Building Type', 'Data Type']] = df_melted['Variable'].apply(lambda x: pd.Series(list(x)))
df_melted['Value'] = pd.to_numeric(df_melted['Value'], errors='coerce')
df_melted = df_melted.drop(columns=['Variable'])

# Non-residential
df2 = pd.read_excel('Final Non-Residential Regional.xlsx', header=[0, 1, 2])
df2.columns = ['Year'] + list(df2.columns[1:])
df2_melted = pd.melt(df2, id_vars='Year', var_name='Variable', value_name='Value')
df2_melted[['Region', 'Building Type', 'Data Type']] = df2_melted['Variable'].apply(lambda x: pd.Series(list(x)))
df2_melted['Value'] = pd.to_numeric(df2_melted['Value'], errors='coerce')
df2_melted = df2_melted.drop(columns=['Variable'])

df_melted = pd.concat([df_melted, df2_melted], ignore_index=True)
df_melted['Building Type'] = df_melted['Building Type'].str.replace("Social, cultural, and religious buildings", "Sociocultural")
df_melted['Region'] = df_melted['Region'].str.replace("North Island excluding Auckland, Waikato, and Wellington regions", "Rest of North Island")
df_melted['Region'] = df_melted['Region'].str.replace("South Island excluding Canterbury Region", "Rest of South Island")
df_melted['Data Type'] = df_melted['Data Type'].str.strip()

# Merge Townhouses, Houses, Apartments, Domestic outbuildings, Retirement village → Residential
RESIDENTIAL_SOURCE_TYPES = ["Townhouses", "Houses", "Apartments", "Domestic outbuildings", "Retirement village"]
df_melted["Building Type"] = df_melted["Building Type"].replace(
    {bt: "Residential" for bt in RESIDENTIAL_SOURCE_TYPES}
)
# Merge Healthcare + Education → Institutional
INSTITUTIONAL_SOURCE_TYPES = ["Education", "Healthcare"]
df_melted["Building Type"] = df_melted["Building Type"].replace(
    {bt: "Institutional" for bt in INSTITUTIONAL_SOURCE_TYPES}
)
# Merge Commercial + Temporary Accommodation + Sociocultural → Commercial
COMMERCIAL_SOURCE_TYPES = ["Commercial", "Temporary Accommodation", "Sociocultural"]
df_melted["Building Type"] = df_melted["Building Type"].replace(
    {bt: "Commercial" for bt in COMMERCIAL_SOURCE_TYPES}
)

df_values = df_melted[df_melted['Data Type'] == 'Value'].copy().drop(columns=['Data Type'])
df_count = df_melted[df_melted['Data Type'] == 'Number'].copy().drop(columns=['Data Type'])

# Pivot with sum so multiple rows (e.g. Houses + Apartments) aggregate into one Residential column
df_values_pivot = df_values.pivot_table(index='Year', columns=['Region', 'Building Type'], values='Value', aggfunc='sum')
df_count_pivot = df_count.pivot_table(index='Year', columns=['Region', 'Building Type'], values='Value', aggfunc='sum')

background = pd.read_excel('dataset2.xlsx')[['Year', 'CPI', 'govt']].set_index('Year')
cpi_2025 = background.loc[2025, 'CPI']
adj_values = df_values_pivot.apply(lambda row: row * (cpi_2025 / background.loc[row.name, 'CPI']), axis=1)

values_pct_change = adj_values.pct_change().dropna(how='all').stack(level=0, future_stack=True)
count_pct_change = df_count_pivot.pct_change().dropna(how='all').stack(level=0, future_stack=True)

pop = pd.read_csv('regional population.csv')
pop.rename(columns={'Unnamed: 0': 'Year'}, inplace=True)
for col in pop.columns:
    pop[col] = pd.to_numeric(pop[col].astype(str).str.replace(',', ''), errors='coerce').astype(pd.Int64Dtype())
pop.set_index('Year', inplace=True)
pop['Rest of North Island'] = pop['North Island'] - pop['Auckland Region'] - pop['Waikato Region'] - pop['Wellington Region']
pop['Rest of South Island'] = pop['South Island'] - pop['Canterbury Region']
pop = pop[['Auckland Region', 'Waikato Region', 'Wellington Region', 'Canterbury Region', 'Rest of North Island', 'Rest of South Island']]
pop_chg = pop.pct_change().dropna(how='all')

gdp = pd.read_csv('regional gdp prod.csv')
for col in gdp.columns:
    gdp[col] = pd.to_numeric(gdp[col].astype(str).str.replace(',', ''), errors='coerce')
gdp.rename(columns={'Unnamed: 0': 'Year'}, inplace=True)
gdp.set_index('Year', inplace=True)
gdp['Rest of North Island'] = gdp['Total North Island'] - gdp['Auckland'] - gdp['Waikato'] - gdp['Wellington']
gdp['Rest of South Island'] = gdp['Total South Island'] - gdp['Canterbury']
gdp = gdp[['Auckland', 'Waikato', 'Wellington', 'Canterbury', 'Rest of North Island', 'Rest of South Island']]
gdp.rename(columns={'Auckland': 'Auckland Region', 'Waikato': 'Waikato Region', 'Wellington': 'Wellington Region', 'Canterbury': 'Canterbury Region'}, inplace=True)
gdp_chg = gdp.pct_change().dropna(how='all')

def _add_features(chg):
    chg = chg.loc[chg.index.get_level_values("Year") >= 2001].copy()
    chg["gdp_chg"] = [gdp_chg.loc[year, region] for year, region in chg.index]
    chg["pop_chg"] = [pop_chg.loc[year, region] for year, region in chg.index]
    chg["govt"] = [background.loc[year, "govt"] if year in background.index else np.nan for year, _ in chg.index]
    chg["economic_shock"] = 0.0
    for (year, region), _ in chg.iterrows():
        if region == 'Canterbury Region' and year in [2011, 2012, 2013]:
            chg.loc[(year, region), "economic_shock"] = 1.0
        elif year in [2020, 2021, 2022]:
            chg.loc[(year, region), "economic_shock"] = 1.0
    return chg

col_order = ["gdp_chg", "pop_chg", "govt", "economic_shock",
             "Residential", "Commercial", "Industrial", "Institutional", "Farm"]

values_chg = _add_features(values_pct_change)
values_chg = values_chg[col_order]
count_chg = _add_features(count_pct_change)
count_chg = count_chg[col_order]

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
FEATURES = ['gdp_chg', 'pop_chg', 'govt', 'economic_shock']

def get_targets(chg_df):
    return [c for c in chg_df.columns if c not in FEATURES and not (isinstance(c, str) and c.startswith("count_chg_"))]

# Add lagged count growth (Δ log Counts) as regressor in value model: Counts → Δ log(Counts), Values → Δ log(Values)
BUILDING_TYPES = [c for c in col_order if c not in FEATURES]
count_lag1 = count_chg[BUILDING_TYPES].groupby(level="Region").shift(1)
count_lag1.columns = [f"count_chg_{bt}_lag1" for bt in BUILDING_TYPES]
values_chg = values_chg.join(count_lag1)
# Drop value rows where lag is missing (need complete case for fitting)
values_chg = values_chg.dropna(subset=[f"count_chg_{bt}_lag1" for bt in BUILDING_TYPES], how="any")

def get_value_features(target):
    """Features for value model: base + lagged count growth for this building type."""
    return FEATURES + [f"count_chg_{target}_lag1"]

# Stronger regularization for volatile (thin/noisy) categories to avoid extreme long-horizon forecasts
# After merging: Commercial = Commercial + Temporary Accommodation + Sociocultural; apply to Commercial
VOLATILE_CATEGORIES = ["Commercial"]
VERY_VOLATILE_CATEGORIES = []  # optional: add "Commercial" here for strongest regularization
RIDGE_ALPHA_DEFAULT = 1.0
RIDGE_ALPHA_VOLATILE = 50.0
RIDGE_ALPHA_VERY_VOLATILE = 150.0
HUBER_ALPHA_DEFAULT = 0.0001
HUBER_ALPHA_VOLATILE = 0.05
HUBER_ALPHA_VERY_VOLATILE = 0.1
GAM_LAM_DEFAULT = 10
GAM_LAM_VOLATILE = 200
GAM_LAM_VERY_VOLATILE = 500

def _ridge_alpha(target):
    if target in VERY_VOLATILE_CATEGORIES:
        return RIDGE_ALPHA_VERY_VOLATILE
    if target in VOLATILE_CATEGORIES:
        return RIDGE_ALPHA_VOLATILE
    return RIDGE_ALPHA_DEFAULT

def _huber_alpha(target):
    if target in VERY_VOLATILE_CATEGORIES:
        return HUBER_ALPHA_VERY_VOLATILE
    if target in VOLATILE_CATEGORIES:
        return HUBER_ALPHA_VOLATILE
    return HUBER_ALPHA_DEFAULT

def _gam_lam(target):
    if target in VERY_VOLATILE_CATEGORIES:
        return GAM_LAM_VERY_VOLATILE
    if target in VOLATILE_CATEGORIES:
        return GAM_LAM_VOLATILE
    return GAM_LAM_DEFAULT

# Predictor grid (same as pipeline_forecast)
gdp_chg_range = np.arange(-0.02, 0.10 + 0.01, 0.01)
pop_chg_range = np.arange(-0.02, 0.05 + 0.01, 0.01)
govt_range = np.arange(0, 1 + 0.2, 0.2)
predictor_combinations = pd.DataFrame({
    'gdp_chg': np.repeat(gdp_chg_range, len(pop_chg_range) * len(govt_range)),
    'pop_chg': np.tile(np.repeat(pop_chg_range, len(govt_range)), len(gdp_chg_range)),
    'govt': np.tile(govt_range, len(gdp_chg_range) * len(pop_chg_range)),
})
predictor_combinations['economic_shock'] = 0
X_grid = predictor_combinations[FEATURES].values

# ---------------------------------------------------------------------------
# Helpers: fit and predict per method
# ---------------------------------------------------------------------------

def _clean_df(chg_df, features, target):
    df = chg_df[features + [target]].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
    return df

def fit_predict_gam(chg_df, tag, features_list=None):
    """Fit GAM per target. features_list: optional list per target (for value model with lag)."""
    targets = get_targets(chg_df)
    models = {}
    for target in targets:
        feats = (features_list(target) if callable(features_list) else features_list) or FEATURES
        df = _clean_df(chg_df, feats, target)
        if len(df) < 30:
            continue
        X = df[feats].values
        y = df[target].values
        if not _HAS_PYGAM:
            continue
        nf = len(feats)
        lam = _gam_lam(target)
        # s(0), s(1), s(2), l(3) [economic_shock], and if nf==5: l(4) [count lag]
        terms = s(0, constraints='monotonic_inc', n_splines=8, lam=lam) + s(1, constraints='monotonic_inc', n_splines=8, lam=lam) + s(2, n_splines=4, lam=lam) + l(3)
        if nf >= 5:
            terms += l(4)
        gam = LinearGAM(terms, lam=lam, max_iter=500)
        if target in VERY_VOLATILE_CATEGORIES:
            lam_grid = np.logspace(1, 5, 20)
        elif target in VOLATILE_CATEGORIES:
            lam_grid = np.logspace(0, 4, 20)
        else:
            lam_grid = np.logspace(-2, 3, 20)
        gam.gridsearch(X, y, lam=lam_grid)
        models[target] = (gam, feats)
    return models

def predict_gam_table(models, predictor_combinations, count_models=None):
    """If count_models provided, value model: use count predictions as lag."""
    rows = []
    for b_type, model in models.items():
        gam, feats = model if isinstance(model, tuple) else (model, FEATURES)
        if count_models is not None and b_type in count_models and feats != FEATURES:
            cm = count_models[b_type]
            count_pred = (cm[0].predict(predictor_combinations[FEATURES].values) if isinstance(cm, tuple) else cm.predict(predictor_combinations[FEATURES].values))
            X_val = np.column_stack([predictor_combinations[FEATURES].values, count_pred])
            pred = gam.predict(X_val)
        else:
            pred = gam.predict(predictor_combinations[FEATURES].values)
        rows.append(predictor_combinations[['gdp_chg', 'pop_chg', 'govt']].assign(**{'Building Type': b_type, 'Predicted Growth Rate': pred}))
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    return out.pivot_table(index=['gdp_chg', 'pop_chg', 'govt'], columns='Building Type', values='Predicted Growth Rate')

def fit_predict_ecm(chg_df, tag, features_list=None):
    targets = get_targets(chg_df)
    models = {}
    for target in targets:
        feats = (features_list(target) if callable(features_list) else features_list) or FEATURES
        df = _clean_df(chg_df, feats, target)
        if len(df) < 30:
            continue
        X = df[feats].values
        y = df[target].values
        alpha = _ridge_alpha(target)
        pipe = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=alpha))])
        pipe.fit(X, y)
        models[target] = (pipe, feats)
    return models

def predict_ecm_table(models, predictor_combinations, count_models=None):
    rows = []
    for b_type, model in models.items():
        pipe, feats = model if isinstance(model, tuple) else (model, FEATURES)
        if count_models is not None and feats != FEATURES:
            count_pred = count_models[b_type].predict(predictor_combinations[FEATURES].values)
            X_val = np.column_stack([predictor_combinations[FEATURES].values, count_pred])
            pred = pipe.predict(X_val)
        else:
            pred = pipe.predict(predictor_combinations[FEATURES].values)
        rows.append(predictor_combinations[['gdp_chg', 'pop_chg', 'govt']].assign(**{'Building Type': b_type, 'Predicted Growth Rate': pred}))
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    return out.pivot_table(index=['gdp_chg', 'pop_chg', 'govt'], columns='Building Type', values='Predicted Growth Rate')

def fit_predict_pooled(chg_df, tag, features_list=None):
    targets = get_targets(chg_df)
    long_list = []
    use_lag = callable(features_list) and targets and len(features_list(targets[0])) > len(FEATURES)
    for target in targets:
        feats = (features_list(target) if callable(features_list) else features_list) or FEATURES
        df = _clean_df(chg_df, feats, target)
        if len(df) < 10:
            continue
        df = df.reset_index()
        df['_bt'] = target
        df['_y'] = df[target]
        if use_lag:
            df['_lag'] = df[f"count_chg_{target}_lag1"]
            long_list.append(df[['Year', 'Region'] + FEATURES + ['_lag', '_bt', '_y']])
        else:
            long_list.append(df[['Year', 'Region'] + FEATURES + ['_bt', '_y']])
    if not long_list:
        return None
    long_df = pd.concat(long_list, ignore_index=True)
    dummies = pd.get_dummies(long_df['_bt'].astype(str), prefix='bt', drop_first=True)
    if use_lag:
        X = np.hstack([long_df[FEATURES].values, long_df["_lag"].values.reshape(-1, 1), dummies.values])
        feats_used = FEATURES + ["_lag"]
    else:
        X = np.hstack([long_df[FEATURES].values, dummies.values])
        feats_used = FEATURES
    y = long_df['_y'].values
    all_bt = long_df['_bt'].unique().tolist()
    # Pooled: use strongest alpha when very volatile categories are in the mix, else stronger for volatile
    if any(bt in VERY_VOLATILE_CATEGORIES for bt in all_bt):
        alpha = RIDGE_ALPHA_VERY_VOLATILE
    elif any(bt in VOLATILE_CATEGORIES for bt in all_bt):
        alpha = RIDGE_ALPHA_VOLATILE
    else:
        alpha = RIDGE_ALPHA_DEFAULT
    pipe = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=alpha))])
    pipe.fit(X, y)
    dummy_cols = dummies.columns.tolist()
    return {"model": pipe, "dummy_cols": dummy_cols, "prefix": "bt", "all_bt": all_bt, "feats": feats_used}

def predict_pooled_table(bundle, predictor_combinations, count_models=None):
    if bundle is None:
        return pd.DataFrame()
    model, dummy_cols, prefix, all_bt = bundle["model"], bundle["dummy_cols"], bundle["prefix"], bundle["all_bt"]
    feats = bundle.get("feats", FEATURES)
    rows = []
    for b_type in all_bt:
        dum = pd.get_dummies(pd.Series([b_type] * len(predictor_combinations)), prefix=prefix, drop_first=True)
        for c in dummy_cols:
            if c not in dum.columns:
                dum[c] = 0.0
        dum = dum[dummy_cols]
        if count_models is not None and b_type in count_models and feats != FEATURES:
            c = count_models[b_type]
            count_pred = c(predictor_combinations[FEATURES].values) if callable(c) else (c if isinstance(c, np.ndarray) else c.predict(predictor_combinations[FEATURES].values))
            X_base = np.column_stack([predictor_combinations[FEATURES].values, count_pred])
        else:
            X_base = predictor_combinations[FEATURES].values
        X = np.hstack([X_base, dum.values])
        pred = model.predict(X)
        rows.append(predictor_combinations[['gdp_chg', 'pop_chg', 'govt']].assign(**{'Building Type': b_type, 'Predicted Growth Rate': pred}))
    out = pd.concat(rows, ignore_index=True)
    return out.pivot_table(index=['gdp_chg', 'pop_chg', 'govt'], columns='Building Type', values='Predicted Growth Rate')

def fit_predict_huber(chg_df, tag, features_list=None):
    targets = get_targets(chg_df)
    models = {}
    for target in targets:
        feats = (features_list(target) if callable(features_list) else features_list) or FEATURES
        df = _clean_df(chg_df, feats, target)
        if len(df) < 30:
            continue
        X = df[feats].values
        y = df[target].values
        alpha = _huber_alpha(target)
        pipe = Pipeline([("scaler", StandardScaler()), ("reg", HuberRegressor(epsilon=1.35, alpha=alpha, max_iter=500))])
        pipe.fit(X, y)
        models[target] = (pipe, feats)
    return models

def predict_huber_table(models, predictor_combinations, count_models=None):
    rows = []
    for b_type, model in models.items():
        pipe, feats = model if isinstance(model, tuple) else (model, FEATURES)
        if count_models is not None and feats != FEATURES:
            count_pred = count_models[b_type].predict(predictor_combinations[FEATURES].values)
            X_val = np.column_stack([predictor_combinations[FEATURES].values, count_pred])
            pred = pipe.predict(X_val)
        else:
            pred = pipe.predict(predictor_combinations[FEATURES].values)
        rows.append(predictor_combinations[['gdp_chg', 'pop_chg', 'govt']].assign(**{'Building Type': b_type, 'Predicted Growth Rate': pred}))
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    return out.pivot_table(index=['gdp_chg', 'pop_chg', 'govt'], columns='Building Type', values='Predicted Growth Rate')

# ---------------------------------------------------------------------------
# Build tables for counts and values, all methods
# ---------------------------------------------------------------------------

def _count_models_from_bundle(bundle):
    """Pooled bundle has one model; we need per-bt predictor. Return dict bt -> callable that predicts for that bt."""
    if bundle is None:
        return None
    model, dummy_cols, prefix, all_bt = bundle["model"], bundle["dummy_cols"], bundle["prefix"], bundle["all_bt"]
    def predictor(bt):
        def pred(X_base):
            dum = pd.get_dummies(pd.Series([bt] * len(X_base)), prefix=prefix, drop_first=True)
            for c in dummy_cols:
                if c not in dum.columns:
                    dum[c] = 0.0
            dum = dum[dummy_cols]
            return model.predict(np.hstack([X_base, dum.values]))
        return pred
    return {bt: predictor(bt) for bt in all_bt}

def run_one(chg_df, tag, predictor_combinations, features_list=None, count_models_by_method=None, return_models=False):
    """count_models_by_method: dict method -> count models (for value prediction). return_models: if True return (tables, models)."""
    tables = {}
    models_by_method = {}
    # GAM
    if _HAS_PYGAM:
        models_gam = fit_predict_gam(chg_df, tag, features_list=features_list)
        count_models = (count_models_by_method or {}).get('gam')
        tables['gam'] = predict_gam_table(models_gam, predictor_combinations, count_models=count_models)
        models_by_method['gam'] = models_gam
    else:
        tables['gam'] = pd.DataFrame()
        models_by_method['gam'] = {}
    # ECM
    models_ecm = fit_predict_ecm(chg_df, tag, features_list=features_list)
    count_models = (count_models_by_method or {}).get('ecm')
    tables['ecm'] = predict_ecm_table(models_ecm, predictor_combinations, count_models=count_models)
    models_by_method['ecm'] = {bt: m[0] for bt, m in models_ecm.items()}
    # Pooled
    bundle_pooled = fit_predict_pooled(chg_df, tag, features_list=features_list)
    count_models = (count_models_by_method or {}).get('pooled')
    if count_models is not None and bundle_pooled is not None:
        pool_pred = _count_models_from_bundle(count_models)
        if pool_pred:
            X_base = predictor_combinations[FEATURES].values
            count_pred_by_bt = {bt: pool_pred[bt](X_base) for bt in bundle_pooled["all_bt"]}
            tables['pooled'] = predict_pooled_table(bundle_pooled, predictor_combinations, count_models=count_pred_by_bt)
        else:
            tables['pooled'] = predict_pooled_table(bundle_pooled, predictor_combinations)
    else:
        tables['pooled'] = predict_pooled_table(bundle_pooled, predictor_combinations)
    models_by_method['pooled'] = bundle_pooled
    # Huber
    models_huber = fit_predict_huber(chg_df, tag, features_list=features_list)
    count_models = (count_models_by_method or {}).get('huber')
    tables['huber'] = predict_huber_table(models_huber, predictor_combinations, count_models=count_models)
    models_by_method['huber'] = {bt: m[0] for bt, m in models_huber.items()}
    # Ensemble
    base_tables = [tables['gam'], tables['ecm'], tables['pooled'], tables['huber']]
    base_tables = [t for t in base_tables if t is not None and not t.empty]
    if base_tables:
        common_idx = base_tables[0].index
        common_cols = base_tables[0].columns
        for t in base_tables[1:]:
            common_cols = common_cols.intersection(t.columns)
        aligned = [t.reindex(index=common_idx, columns=common_cols) for t in base_tables]
        tables['ensemble'] = sum(aligned) / len(aligned)
    else:
        tables['ensemble'] = pd.DataFrame()
    if return_models:
        return tables, models_by_method
    return tables

# Count models: no lag, same FEATURES
count_tables, count_models_by_method = run_one(count_chg, 'counts', predictor_combinations, return_models=True)

# Value models: use lagged count; when predicting use count model predictions as lag (so value depends on count)
value_tables = run_one(values_chg, 'values', predictor_combinations, features_list=get_value_features, count_models_by_method=count_models_by_method)

for method in ['gam', 'ecm', 'pooled', 'huber', 'ensemble']:
    ct = count_tables.get(method)
    vt = value_tables.get(method)
    if ct is not None and not ct.empty:
        ct.to_csv(f'count_growth_table_{method}.csv')
        print(f"Saved count_growth_table_{method}.csv")
    if vt is not None and not vt.empty:
        vt.to_csv(f'growth_table_{method}.csv')
        print(f"Saved growth_table_{method}.csv")

print("Done. Run dashboard_new_models.py and select a forecasting method.")
