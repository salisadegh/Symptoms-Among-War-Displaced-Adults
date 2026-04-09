# sensitivity checks
import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
import xgboost as xgb

warnings.filterwarnings('ignore')
np.random.seed(42)

camp = pd.read_parquet('data_processed/camp.parquet')

preds = [
    'age', 'female', 'marital', 'ever_school',
    'trauma_count', 'high_trauma',
    'food_insecurity_score', 'food_insecure',
    'n_issues', 'n_crime', 'employed',
    'ht18_transit_time', 'ht01_health_status', 'ht10_spending',
    'cv01_roomsin_hh', 'has_electricity', 'cv07_hhshare_withoth_hhs',
]
preds = [c for c in preds if c in camp.columns]


def quick_auc(X, y, grp, pipe):
    yt, yp = [], []
    for tr, te in GroupKFold(n_splits=5).split(X, y, grp):
        pipe.fit(X.iloc[tr], y[tr])
        yp.extend(pipe.predict_proba(X.iloc[te])[:, 1])
        yt.extend(y[te])
    return roc_auc_score(yt, yp)


def get_xgb():
    return Pipeline([
        ('imp', SimpleImputer(strategy='median')),
        ('clf', xgb.XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            eval_metric='logloss', use_label_encoder=False,
            random_state=42, n_jobs=-1))])


out = []

for yname, y_col, cont_col in [('dep', 'depression', 'phq9_total'),
                                 ('ptsd', 'ptsd', 'htq_mean')]:
    ok = camp[y_col].notna()
    y = camp.loc[ok, y_col].values.astype(float)
    X = camp.loc[ok, preds].copy()
    g = camp.loc[ok, 'uid1_pub'].values
    print(f"\n{yname} (N={len(y)})")

    base = quick_auc(X, y, g, get_xgb())
    out.append(dict(outcome=yname, analysis='main', auc=round(base, 3)))
    print(f"  base: {base:.3f}")

    # drop self-rated health
    a = quick_auc(X.drop(columns='ht01_health_status', errors='ignore'), y, g, get_xgb())
    out.append(dict(outcome=yname, analysis='no_SRH', auc=round(a, 3)))
    print(f"  no SRH: {a:.3f}")

    # survey weights
    wt = pd.to_numeric(camp.loc[ok, 'aa_weight'], errors='coerce').fillna(200).values
    lr_pipe = Pipeline([('imp', SimpleImputer(strategy='median')),
                        ('scl', StandardScaler()),
                        ('clf', LogisticRegression(C=1, max_iter=2000, random_state=42))])
    yt_w, yp_w = [], []
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        lr_pipe.fit(X.iloc[tr], y[tr], clf__sample_weight=wt[tr])
        yp_w.extend(lr_pipe.predict_proba(X.iloc[te])[:, 1])
        yt_w.extend(y[te])
    a = roc_auc_score(yt_w, yp_w)
    out.append(dict(outcome=yname, analysis='weighted', auc=round(a, 3)))
    print(f"  weighted: {a:.3f}")

    # iterative imputation
    mice_pipe = Pipeline([('imp', IterativeImputer(max_iter=10, random_state=42)),
                          ('scl', StandardScaler()),
                          ('clf', LogisticRegression(C=1, max_iter=2000, random_state=42))])
    a = quick_auc(X, y, g, mice_pipe)
    out.append(dict(outcome=yname, analysis='mice', auc=round(a, 3)))
    print(f"  mice: {a:.3f}")

    # PSU-level grouping
    psu = pd.to_numeric(camp.loc[ok, 'psu_pub'], errors='coerce')
    psu_ok = psu.notna()
    if psu_ok.sum() > 200:
        a = quick_auc(X[psu_ok], y[psu_ok.values], psu[psu_ok].astype(int).values, get_xgb())
        out.append(dict(outcome=yname, analysis='psu_grouped', auc=round(a, 3)))
        print(f"  psu grouped: {a:.3f}")

    # without trauma vars
    no_t = [c for c in preds if c not in ('trauma_count', 'high_trauma')]
    a = quick_auc(X[no_t], y, g, get_xgb())
    out.append(dict(outcome=yname, analysis='no_trauma', auc=round(a, 3)))
    print(f"  no trauma: {a:.3f}")

    # modifiable predictors only
    mod_cols = [c for c in ['food_insecurity_score', 'food_insecure', 'n_issues', 'n_crime',
                'employed', 'ht18_transit_time', 'ht10_spending', 'cv01_roomsin_hh',
                'has_electricity'] if c in X.columns]
    a = quick_auc(X[mod_cols], y, g, get_xgb())
    out.append(dict(outcome=yname, analysis='modifiable', auc=round(a, 3)))
    print(f"  modifiable: {a:.3f}")

    # continuous R2
    yc = camp.loc[ok, cont_col].values.astype(float)
    valid = ~np.isnan(yc)
    if valid.sum() > 200:
        from sklearn.model_selection import cross_val_predict
        reg = Pipeline([('imp', SimpleImputer(strategy='median')),
                        ('clf', xgb.XGBRegressor(n_estimators=200, max_depth=5,
                            learning_rate=0.1, random_state=42, n_jobs=-1))])
        yhat = cross_val_predict(reg, X[valid], yc[valid],
                                  cv=GroupKFold(5), groups=g[valid])
        r2 = r2_score(yc[valid], yhat)
        out.append(dict(outcome=yname, analysis='R2_continuous', r2=round(r2, 3)))
        print(f"  R2: {r2:.3f}")

pd.DataFrame(out).to_csv('tables/sensitivity.csv', index=False)
