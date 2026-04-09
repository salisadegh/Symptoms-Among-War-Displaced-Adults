# Main modelling script: L2-LR, elastic net, XGBoost (fixed + nested-tuned)
# Household-grouped 5-fold CV throughout

import pandas as pd
import numpy as np
import pickle, os, warnings
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             brier_score_loss, roc_curve, confusion_matrix,
                             precision_recall_curve)
from sklearn.calibration import calibration_curve
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
np.random.seed(42)
for d in ['results', 'figures', 'tables']:
    os.makedirs(d, exist_ok=True)

# predictor set - same across all models
PRED_COLS = [
    'age', 'female', 'marital', 'ever_school',
    'trauma_count', 'high_trauma',
    'food_insecurity_score', 'food_insecure',
    'n_issues', 'n_crime',
    'employed',
    'ht18_transit_time', 'ht01_health_status', 'ht10_spending',
    'cv01_roomsin_hh', 'has_electricity', 'cv07_hhshare_withoth_hhs',
]

camp = pd.read_parquet('data_processed/camp.parquet')
avail = [c for c in PRED_COLS if c in camp.columns]


def grouped_cv_predict(X, y, groups, pipe, n_splits=5):
    """Run grouped K-fold and return pooled true/predicted arrays."""
    cv = GroupKFold(n_splits=n_splits)
    yt_all, yp_all = [], []
    for train_ix, test_ix in cv.split(X, y, groups):
        pipe.fit(X.iloc[train_ix], y[train_ix])
        probs = pipe.predict_proba(X.iloc[test_ix])[:, 1]
        yt_all.extend(y[test_ix])
        yp_all.extend(probs)
    return np.array(yt_all), np.array(yp_all)


def compute_metrics(yt, yp, n_boot=500):
    auc = roc_auc_score(yt, yp)
    # bootstrap CI
    rng = np.random.RandomState(42)
    boot_aucs = []
    for _ in range(n_boot):
        ix = rng.choice(len(yt), len(yt), replace=True)
        try:
            boot_aucs.append(roc_auc_score(yt[ix], yp[ix]))
        except ValueError:
            pass
    ci_lo, ci_hi = np.percentile(boot_aucs, [2.5, 97.5])

    yhat = (yp >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, yhat).ravel()

    return {
        'auc': auc, 'auc_lo': ci_lo, 'auc_hi': ci_hi,
        'pr_auc': average_precision_score(yt, yp),
        'brier': brier_score_loss(yt, yp),
        'sens': tp / (tp + fn) if (tp + fn) else 0,
        'spec': tn / (tn + fp) if (tn + fp) else 0,
        'ppv': tp / (tp + fp) if (tp + fp) else 0,
        'npv': tn / (tn + fn) if (tn + fn) else 0,
    }


def run_outcome(df, outcome_col, label):
    mask = df[outcome_col].notna()
    y = df.loc[mask, outcome_col].values.astype(float)
    X = df.loc[mask, avail].copy()
    groups = df.loc[mask, 'uid1_pub'].values

    print(f"\n--- {label} (N={len(y)}, prev={y.mean():.3f}) ---")

    pipes = {
        'LR_L2': Pipeline([
            ('imp', SimpleImputer(strategy='median')),
            ('scl', StandardScaler()),
            ('clf', LogisticRegression(C=1, max_iter=2000, random_state=42)),
        ]),
        'ElasticNet': Pipeline([
            ('imp', SimpleImputer(strategy='median')),
            ('scl', StandardScaler()),
            ('clf', LogisticRegression(
                penalty='elasticnet', solver='saga',
                C=0.1, l1_ratio=0.5, max_iter=3000, random_state=42)),
        ]),
        'XGB': Pipeline([
            ('imp', SimpleImputer(strategy='median')),
            ('clf', xgb.XGBClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                eval_metric='logloss', use_label_encoder=False,
                random_state=42, n_jobs=-1)),
        ]),
    }

    all_results = {}
    all_preds = {}

    for name, pipe in pipes.items():
        yt, yp = grouped_cv_predict(X, y, groups, pipe)
        m = compute_metrics(yt, yp)
        all_results[name] = m
        all_preds[name] = (yt, yp)
        print(f"  {name}: AUC={m['auc']:.3f} [{m['auc_lo']:.3f}-{m['auc_hi']:.3f}]"
              f"  PR={m['pr_auc']:.3f}  Brier={m['brier']:.3f}")

    # nested CV for XGBoost (actual inner-loop tuning)
    print("  XGB_tuned (nested)...", end=" ")
    outer = GroupKFold(n_splits=5)
    yt_n, yp_n = [], []
    param_grid = {
        'clf__n_estimators': [100, 300],
        'clf__max_depth': [3, 5],
        'clf__learning_rate': [0.05, 0.1],
        'clf__min_child_weight': [5, 10],
    }
    base_pipe = Pipeline([
        ('imp', SimpleImputer(strategy='median')),
        ('clf', xgb.XGBClassifier(
            eval_metric='logloss', use_label_encoder=False,
            random_state=42, n_jobs=-1)),
    ])
    for tr_ix, te_ix in outer.split(X, y, groups):
        inner_cv = GroupKFold(n_splits=3)
        gs = GridSearchCV(base_pipe, param_grid,
                          cv=inner_cv.split(X.iloc[tr_ix], y[tr_ix], groups[tr_ix]),
                          scoring='roc_auc', n_jobs=-1, refit=True)
        gs.fit(X.iloc[tr_ix], y[tr_ix])
        yp_n.extend(gs.predict_proba(X.iloc[te_ix])[:, 1])
        yt_n.extend(y[te_ix])
    yt_n, yp_n = np.array(yt_n), np.array(yp_n)
    m_n = compute_metrics(yt_n, yp_n)
    all_results['XGB_tuned'] = m_n
    all_preds['XGB_tuned'] = (yt_n, yp_n)
    print(f"AUC={m_n['auc']:.3f}")

    # save trained model for SHAP later
    pipes['XGB'].fit(X, y)
    pickle.dump({'model': pipes['XGB'], 'features': list(X.columns), 'X': X, 'y': y},
                open(f'results/model_{outcome_col}.pkl', 'wb'))

    # --- plots ---
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for name, (yt, yp) in all_preds.items():
        fpr, tpr, _ = roc_curve(yt, yp)
        axes[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(yt, yp):.3f})")
        prec, rec, _ = precision_recall_curve(yt, yp)
        axes[1].plot(rec, prec, label=f"{name} ({average_precision_score(yt, yp):.3f})")
        frac_pos, mean_pred = calibration_curve(yt, yp, n_bins=10, strategy='quantile')
        axes[2].plot(mean_pred, frac_pos, 's-', label=name)

    axes[0].plot([0, 1], [0, 1], 'k--', alpha=.3)
    axes[0].set_title('ROC'); axes[0].legend(fontsize=7)
    axes[1].set_title('Precision-Recall'); axes[1].legend(fontsize=7)
    axes[2].plot([0, 1], [0, 1], 'k--', alpha=.3)
    axes[2].set_title('Calibration'); axes[2].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(f'figures/models_{outcome_col}.png', dpi=300, bbox_inches='tight')
    plt.close()

    return all_results

# run both outcomes
res_dep = run_outcome(camp, 'depression', 'Depression (PHQ-9 >= 10)')
res_ptsd = run_outcome(camp, 'ptsd', 'PTSD (HTQ >= 2.5)')

# save summary table
rows = []
for outcome, res in [('depression', res_dep), ('ptsd', res_ptsd)]:
    for model, metrics in res.items():
        rows.append({'outcome': outcome, 'model': model, **metrics})
pd.DataFrame(rows).to_csv('tables/model_performance.csv', index=False)
