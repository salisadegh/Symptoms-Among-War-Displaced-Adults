# additional validation: recalibration, PSU holdout, reliability, VIF, host community
import pandas as pd
import numpy as np
import os, warnings
from numpy.linalg import inv
from sklearn.model_selection import GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.decomposition import FactorAnalysis
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
np.random.seed(42)
for d in ['figures', 'tables']:
    os.makedirs(d, exist_ok=True)

camp = pd.read_parquet('data_processed/camp.parquet')

pred_cols = [
    'age', 'female', 'marital', 'ever_school', 'trauma_count', 'high_trauma',
    'food_insecurity_score', 'food_insecure', 'n_issues', 'n_crime', 'employed',
    'ht18_transit_time', 'ht01_health_status', 'ht10_spending',
    'cv01_roomsin_hh', 'has_electricity', 'cv07_hhshare_withoth_hhs',
]
pred_cols = [c for c in pred_cols if c in camp.columns]

ok = camp['depression'].notna()
y = camp.loc[ok, 'depression'].values.astype(float)
X = camp.loc[ok, pred_cols].copy()
hh = camp.loc[ok, 'uid1_pub'].values

# --- reliability ---
def alpha(items_df):
    df = items_df.apply(pd.to_numeric, errors='coerce').dropna()
    k = df.shape[1]
    return (k / (k - 1)) * (1 - df.var(ddof=1).sum() / df.sum(axis=1).var(ddof=1))

phq = [c for c in camp.columns if c.startswith('tr01_')]
htq = [c for c in camp.columns if c.startswith('tr03_')]
print(f"alpha PHQ-9: {alpha(camp[phq]):.3f}")
print(f"alpha HTQ-IV: {alpha(camp[htq]):.3f}")

# quick factor check
for name, cols in [('PHQ-9', phq), ('HTQ-IV', htq)]:
    df = camp[cols].apply(pd.to_numeric, errors='coerce').dropna()
    fa = FactorAnalysis(n_components=1, random_state=42).fit(df)
    lo = fa.components_[0]
    print(f"{name} 1-factor loadings: {lo.min():.2f} to {lo.max():.2f}")

# --- VIF ---
Xn = X.apply(pd.to_numeric, errors='coerce').fillna(X.median())
Xz = (Xn - Xn.mean()) / (Xn.std() + 1e-10)
try:
    vifs = np.diag(inv(Xz.corr().values))
    vdf = pd.DataFrame({'var': pred_cols, 'vif': np.round(vifs, 2)}).sort_values('vif', ascending=False)
    vdf.to_csv('tables/vif.csv', index=False)
    print(f"max VIF: {vifs.max():.1f}")
except np.linalg.LinAlgError:
    print("VIF: singular matrix, skipping")

# --- Platt recalibration ---
def make_xgb():
    return xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        eval_metric='logloss', use_label_encoder=False, random_state=42, n_jobs=-1)

raw = Pipeline([('imp', SimpleImputer(strategy='median')), ('clf', make_xgb())])
platt = Pipeline([('imp', SimpleImputer(strategy='median')),
                   ('clf', CalibratedClassifierCV(make_xgb(), cv=3, method='sigmoid'))])

yt, yp_r, yp_p = [], [], []
for tr, te in GroupKFold(n_splits=5).split(X, y, hh):
    raw.fit(X.iloc[tr], y[tr])
    yp_r.extend(raw.predict_proba(X.iloc[te])[:, 1])
    platt.fit(X.iloc[tr], y[tr])
    yp_p.extend(platt.predict_proba(X.iloc[te])[:, 1])
    yt.extend(y[te])
yt = np.array(yt)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, yp, t in [(a1, np.array(yp_r), 'Raw'), (a2, np.array(yp_p), 'Platt-scaled')]:
    frac, pred = calibration_curve(yt, yp, n_bins=10, strategy='quantile')
    ax.plot(pred, frac, 's-'); ax.plot([0, 1], [0, 1], 'k--', alpha=.3)
    ax.set_title(t); ax.set_xlabel('Predicted'); ax.set_ylabel('Observed')
plt.tight_layout()
plt.savefig('figures/calibration.png', dpi=300, bbox_inches='tight')
plt.close()

# --- PSU holdout ---
data = camp[ok].copy()
psu_raw = pd.to_numeric(data['psu_pub'], errors='coerce')
psu_ids = psu_raw.dropna().unique()
np.random.shuffle(psu_ids)
held = set(psu_ids[:int(len(psu_ids) * 0.2)])

trn = psu_raw.notna() & ~psu_raw.isin(held)
tst = psu_raw.notna() & psu_raw.isin(held)
raw.fit(X[trn], y[trn])
geo_auc = roc_auc_score(y[tst], raw.predict_proba(X[tst])[:, 1])
print(f"\nPSU holdout ({int(tst.sum())} test): AUC={geo_auc:.3f}")

# --- host community (same survey, different population) ---
full = pd.read_parquet('data_processed/full.parquet')
host = full[full['settlement_type'] != 1]
h_cols = [c for c in pred_cols if c in host.columns]
h_ok = host['depression'].notna()
if h_ok.sum() > 100:
    raw.fit(X[h_cols], y)
    h_auc = roc_auc_score(host.loc[h_ok, 'depression'].values,
                           raw.predict_proba(host.loc[h_ok, h_cols])[:, 1])
    print(f"Host community (N={h_ok.sum()}): AUC={h_auc:.3f}")
