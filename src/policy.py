"""
Quick policy-relevant numbers: screening efficiency and cost estimates.
Uses published unit costs - see inline citations.
"""
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import xgboost as xgb

camp = pd.read_parquet('data_processed/camp.parquet')
camp['female'] = (camp['ls05_sex'] == 1).astype(float)

pred_cols = [
    'age', 'female', 'marital', 'ever_school', 'trauma_count', 'high_trauma',
    'food_insecurity_score', 'food_insecure', 'n_issues', 'n_crime', 'employed',
    'ht18_transit_time', 'ht01_health_status', 'ht10_spending',
    'cv01_roomsin_hh', 'has_electricity', 'cv07_hhshare_withoth_hhs',
]
pred_cols = [c for c in pred_cols if c in camp.columns]

dep = camp['depression'].notna()
y = camp.loc[dep, 'depression'].values.astype(float)
X = camp.loc[dep, pred_cols]

mdl = Pipeline([('imp', SimpleImputer(strategy='median')),
                ('clf', xgb.XGBClassifier(
                    n_estimators=200, max_depth=5, learning_rate=0.1,
                    subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                    eval_metric='logloss', use_label_encoder=False,
                    random_state=42, n_jobs=-1))])
mdl.fit(X, y)
pr = mdl.predict_proba(X)[:, 1]

# --- screening efficiency ---
n_cases = y.sum()
print("=== screening efficiency ===")
for label, cutoff_pct in [('all', 0), ('top50', 50), ('top33', 67), ('top20', 80), ('top10', 90)]:
    thr = np.percentile(pr, cutoff_pct) if cutoff_pct else 0
    sel = pr >= thr
    found = y[sel].sum()
    nns = sel.sum() / found if found else float('inf')
    print(f"  {label}: screen {sel.sum()}, find {int(found)}/{int(n_cases)}"
          f" ({found/n_cases*100:.0f}%), NNS={nns:.1f}")

# --- rough cost comparison ---
# unit costs (USD) from:
#   Chisholm et al. 2016 Lancet Psychiatry - screening costs in LMIC
#   Hamdani et al. 2020 - PM+ delivery costs
#   WHO-CHOICE database - primary care consultation costs
cost_screen = 2.50    # per PHQ-9 administration
cost_pmplus = 45.0    # 5-session course delivered by trained lay worker
cost_mhgap = 8.0      # single primary care consult using mhGAP protocol
cost_specialist = 35.0 # psychiatric consultation

# severity split from actual data
dep_scores = camp.loc[dep, 'phq9_total'].values[y == 1]
pct_moderate = ((dep_scores >= 10) & (dep_scores < 20)).mean()
pct_severe = (dep_scores >= 20).mean()

# compare universal vs top-third screening for a hypothetical 10k pop
pop = 10000
prev = y.mean()
q67 = np.percentile(pr, 67)
capture = y[pr >= q67].sum() / n_cases

print("\n=== cost comparison (per 10k pop) ===")
for name, frac_screen, frac_capture in [('universal', 1.0, 1.0),
                                         ('top-third', 0.33, capture)]:
    ns = int(pop * frac_screen)
    nc = int(pop * prev * frac_capture)
    total = (ns * cost_screen +
             int(nc * pct_moderate) * cost_pmplus +
             nc * cost_mhgap +
             int(nc * pct_severe) * cost_specialist)
    print(f"  {name}: screen {ns}, cases ~{nc}, total ${total:,.0f} (${total/nc:.0f}/case)")

# --- PSU-level burden for geographic targeting ---
data = camp[dep].copy()
data['pr'] = pr
psu_col = pd.to_numeric(data['psu_pub'], errors='coerce')
data_p = data[psu_col.notna()].copy()
data_p['psu'] = psu_col[psu_col.notna()].astype(int)
burden = (data_p.groupby('psu')
    .agg(n=('depression', 'count'), obs=('depression', 'mean'), pred=('pr', 'mean'))
    .reset_index()
    .sort_values('pred', ascending=False))
burden.to_csv('tables/psu_burden.csv', index=False)
print(f"\ntop 5 PSUs:\n{burden.head().to_string(index=False)}")
