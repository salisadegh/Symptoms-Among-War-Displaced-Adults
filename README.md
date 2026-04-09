# CBPS Mental Health Risk Profiling

Analysis code for risk profiling of depression and PTSD symptoms in displaced populations using the Cox's Bazar Panel Survey (2019 baseline).

## Data

CBPS baseline (2019) from Harvard Dataverse: https://doi.org/10.7910/DVN/V614VB

Download `.dta` files → place in `data_raw/`

## Setup

```
pip install -r requirements.txt
```

## Usage

```bash
# convert stata files (run once)
python src/convert_stata.py

# build analytic dataset
python src/build_dataset.py

# main models
python src/run_models.py

# shap + risk stratification
python src/shap_analysis.py

# sensitivity checks
python src/sensitivity.py

# additional analyses (calibration, geographic validation, etc.)
python src/extended.py

# clinical + policy outputs
python src/clinical.py
python src/policy.py

# figures for manuscript
python src/make_figures.py
```

Outputs go to `figures/`, `tables/`, `results/`.

## Notes

- Primary analysis is camp-resident sample only (N≈4,600)
- Host community used for cross-population comparison
- Household-grouped CV throughout to prevent leakage
- See manuscript for full methods and interpretation
