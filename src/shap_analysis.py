# SHAP feature importance + risk stratification
import pandas as pd
import numpy as np
import pickle, os, warnings
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
os.makedirs('figures', exist_ok=True)
os.makedirs('tables', exist_ok=True)

NICE_NAMES = {
    'age': 'Age', 'female': 'Female', 'marital': 'Marital status',
    'ever_school': 'Ever attended school', 'trauma_count': 'Trauma events',
    'high_trauma': 'High trauma (>=4)', 'food_insecurity_score': 'Food insecurity',
    'food_insecure': 'Any food insecurity', 'n_issues': 'Neighbourhood issues',
    'n_crime': 'Crime/conflict exp.', 'employed': 'Employed',
    'ht18_transit_time': 'Transit to health facility',
    'ht01_health_status': 'Self-rated health', 'ht10_spending': 'Health spending',
    'cv01_roomsin_hh': 'Rooms', 'has_electricity': 'Electricity',
    'cv07_hhshare_withoth_hhs': 'Shared dwelling',
}

for outcome in ['depression', 'ptsd']:
    print(f"\n=== {outcome} ===")
    saved = pickle.load(open(f'results/model_{outcome}.pkl', 'rb'))
    model = saved['model']
    X, y = saved['X'], saved['y']
    feat_labels = [NICE_NAMES.get(c, c) for c in X.columns]

    X_transformed = model.named_steps['imp'].transform(X)
    explainer = shap.TreeExplainer(model.named_steps['clf'])
    shap_vals = explainer.shap_values(X_transformed)

    # summary plot
    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_vals, X_transformed,
                      feature_names=feat_labels, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(f'figures/shap_{outcome}.png', dpi=300, bbox_inches='tight')
    plt.close()

    # ranking table
    importance = np.abs(shap_vals).mean(axis=0)
    order = np.argsort(importance)[::-1]
    ranking = pd.DataFrame({
        'rank': range(1, len(order) + 1),
        'feature': [feat_labels[i] for i in order],
        'raw': [list(X.columns)[i] for i in order],
        'mean_abs_shap': importance[order],
    })
    ranking.to_csv(f'tables/shap_{outcome}.csv', index=False)
    print(ranking.head(10).to_string(index=False))

    # risk stratification (tertiles)
    probs = model.predict_proba(X)[:, 1]
    cuts = np.percentile(probs, [33, 67])
    groups = np.where(probs <= cuts[0], 'Low',
                      np.where(probs <= cuts[1], 'Medium', 'High'))
    strat = pd.DataFrame({'risk': groups, 'prob': probs, 'y': y})
    summary = strat.groupby('risk').agg(
        n=('y', 'count'), prevalence=('y', 'mean'), mean_prob=('prob', 'mean')
    ).reindex(['Low', 'Medium', 'High'])
    summary.to_csv(f'tables/risk_groups_{outcome}.csv')
    print(summary)

    # dependence plots for top modifiable factors
    modifiable = ['food_insecurity_score', 'n_crime', 'ht18_transit_time',
                  'employed', 'n_issues', 'trauma_count']
    plot_vars = [v for v in modifiable if v in X.columns][:6]
    if plot_vars:
        ncols = min(3, len(plot_vars))
        nrows = int(np.ceil(len(plot_vars) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
        axes_flat = np.array(axes).flatten() if len(plot_vars) > 1 else [axes]
        for ax, v in zip(axes_flat, plot_vars):
            ix = list(X.columns).index(v)
            shap.dependence_plot(ix, shap_vals, X_transformed,
                                feature_names=feat_labels, show=False, ax=ax)
        plt.tight_layout()
        plt.savefig(f'figures/shap_dep_{outcome}.png', dpi=300, bbox_inches='tight')
        plt.close()
