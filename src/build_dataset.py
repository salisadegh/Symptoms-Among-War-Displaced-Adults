"""
Merge CBPS modules, apply sample restrictions, construct outcomes and predictors.

Expects csv files in data_processed/csv/ from convert_stata.py.
Outputs camp.parquet and full.parquet in data_processed/.
"""
import pandas as pd
import numpy as np
import os, gc

CSV = "data_processed/csv/"
OUT = "data_processed/"
os.makedirs(OUT, exist_ok=True)

# --- load individual modules ---
# trauma & mental health (PHQ-9, HTQ) - this is the base file
tr = pd.read_csv(CSV + "aa_tr.csv", low_memory=False)
tr = tr.drop(columns=[c for c in tr.columns if 'translation_merge' in c])

# crime/conflict - long format, need to aggregate per person
cc = pd.read_csv(CSV + "aa_cc.csv",
                 usecols=['uid1_pub', 'aaid', 'cc01_neigbrhd_issue', 'cc02_experiencd'],
                 low_memory=False)
for c in ['cc01_neigbrhd_issue', 'cc02_experiencd']:
    cc[c] = pd.to_numeric(cc[c], errors='coerce')
cc_agg = cc.groupby(['uid1_pub', 'aaid']).agg(
    n_issues=('cc01_neigbrhd_issue', lambda x: (x == 1).sum()),
    n_crime=('cc02_experiencd', lambda x: (x == 1).sum()),
).reset_index()
del cc; gc.collect()

# health utilisation
ht = pd.read_csv(CSV + "aa_ht.csv",
    usecols=['uid1_pub', 'aaid', 'ht01_health_status', 'ht03_illness_yesno',
             'ht10_spending', 'ht18_transit_time', 'ht26_change_access'],
    low_memory=False)

# labour
lm = pd.read_csv(CSV + "aa_lm.csv",
    usecols=['uid1_pub', 'aaid', 'lm01_worked', 'lm03_main_job_hours'],
    low_memory=False)

# household-level: housing
cv = pd.read_csv(CSV + "hh_cv.csv",
    usecols=['uid1_pub', 'cv01_roomsin_hh', 'cv06_toilet_faclty_use',
             'cv08_source_drnkg_water', 'cv11_electricity', 'cv07_hhshare_withoth_hhs'],
    low_memory=False)

# household-level: food security
fs = pd.read_csv(CSV + "hh_fs.csv", low_memory=False)
fs = fs[[c for c in fs.columns if c == 'uid1_pub' or (c.startswith('fs0') and '_b' not in c)]]

# roster demographics
ls = pd.read_csv(CSV + "hh_ls1.csv",
    usecols=['uid1_pub', 'id', 'ls02_age', 'ls05_sex', 'ls10_marital_status',
             'ls18_school', 'ls13_ethnicity'],
    low_memory=False)

# --- merge everything ---
df = tr
del tr; gc.collect()

# adult-level merges on uid1_pub + aaid
df = df.merge(ht, on=['uid1_pub', 'aaid'], how='left', suffixes=('', '_ht'))
del ht
df = df.merge(lm, on=['uid1_pub', 'aaid'], how='left')
del lm
df = df.merge(cc_agg, on=['uid1_pub', 'aaid'], how='left')
del cc_agg

# hh-level merges on uid1_pub
df = df.merge(cv, on='uid1_pub', how='left')
del cv
df = df.merge(fs, on='uid1_pub', how='left')
del fs

# demographics: merge on uid1_pub + id (roster line number)
df = df.merge(ls, on=['uid1_pub', 'id'], how='left')
del ls
gc.collect()

print(f"merged shape: {df.shape}")

# --- sample restriction ---
df['cbps_final_selection'] = pd.to_numeric(df['cbps_final_selection'], errors='coerce')
df = df[df['cbps_final_selection'].isin([1, 2])].copy()

df['settlement_type'] = pd.to_numeric(df['settlement_type'], errors='coerce')
df['is_camp'] = (df['settlement_type'] == 1).astype(int)

n_camp = df['is_camp'].sum()
n_host = (df['is_camp'] == 0).sum()
print(f"after filter: {len(df)} (camp={n_camp}, host={n_host})")


# ======================
# OUTCOMES
# ======================

# -- PHQ-9 --
phq_cols = ['tr01_little_interest', 'tr01_feel_down', 'tr01_trouble_sleep',
            'tr01_tired', 'tr01_poor_appetite', 'tr01_feel_bad',
            'tr01_concentrate', 'tr01_slow', 'tr01_wish_dead']

for c in phq_cols:
    df[c] = pd.to_numeric(df[c], errors='coerce')

# check if 1-4 coded (should be 0-3)
if df[phq_cols].min().min() >= 1:
    for c in phq_cols:
        df[c] = df[c] - 1

# total with prorating for 7-8 items
df['phq9_total'] = df[phq_cols].sum(axis=1, min_count=7)
n_answered = df[phq_cols].notna().sum(axis=1)
need_prorate = (n_answered >= 7) & (n_answered < 9)
if need_prorate.any():
    df.loc[need_prorate, 'phq9_total'] = (
        df.loc[need_prorate, phq_cols].sum(axis=1) / n_answered[need_prorate] * 9
    ).round(0)

df['depression'] = np.where(df['phq9_total'].isna(), np.nan,
                             (df['phq9_total'] >= 10).astype(float))

# -- HTQ part IV --
htq_cols = ['tr03_recur_thoughts', 'tr03_recur_nightmares', 'tr03_feel_detached',
            'tr03_no_emotion', 'tr03_feel_irritable', 'tr03_no_interact',
            'tr03_feel_no_future', 'tr03_diff_new_situation', 'tr03_trouble_physical',
            'tr03_diff_plans', 'tr03_people_understand', 'tr03_hostile',
            'tr03_no_rely', 'tr03_no_trust', 'tr03_feel_powerless', 'tr03_think_why']

for c in htq_cols:
    df[c] = pd.to_numeric(df[c], errors='coerce')

df['htq_mean'] = df[htq_cols].mean(axis=1, skipna=True)
# require >= 12 of 16 items
df.loc[df[htq_cols].notna().sum(axis=1) < 12, 'htq_mean'] = np.nan
df['ptsd'] = np.where(df['htq_mean'].isna(), np.nan,
                       (df['htq_mean'] >= 2.5).astype(float))


# ======================
# PREDICTORS
# ======================

# trauma events (HTQ part I) - binary yes/no items
trauma_cols = ['tr02_imprison', 'tr02_injury', 'tr02_combat', 'tr02_rape',
               'tr02_isolation', 'tr02_close_death', 'tr02_family_separation',
               'tr02_muder', 'tr02_unnatural_death', 'tr02_murder_stranger',
               'tr02_lost', 'tr02_torture']
for c in trauma_cols:
    df[c] = pd.to_numeric(df[c], errors='coerce')
    # some coded 1=yes 2=no, convert
    if df[c].max() > 1:
        df[c] = (df[c] == 1).astype(float)

df['trauma_count'] = df[trauma_cols].sum(axis=1, min_count=1)
df['high_trauma'] = (df['trauma_count'] >= 4).astype(float)

# demographics
# NB: sex coding in roster - checked manually, 1=female in this dataset
df['age'] = pd.to_numeric(df.get('ls02_age'), errors='coerce')
df['female'] = (pd.to_numeric(df['ls05_sex'], errors='coerce') == 1).astype(float)
df['marital'] = pd.to_numeric(df.get('ls10_marital_status'), errors='coerce')
df['ever_school'] = (pd.to_numeric(df.get('ls18_school'), errors='coerce') == 1).astype(float)

# food security - count of positive responses
fs_cols = [c for c in df.columns if c.startswith('fs0')]
for c in fs_cols:
    df[c] = pd.to_numeric(df[c], errors='coerce')
df['food_insecurity_score'] = df[fs_cols].apply(lambda x: (x == 1).sum(), axis=1)
df['food_insecure'] = (df['food_insecurity_score'] > 0).astype(float)

# employment (past 7 days)
df['employed'] = (pd.to_numeric(df['lm01_worked'], errors='coerce') == 1).astype(float)

# health access
for c in ['ht18_transit_time', 'ht01_health_status', 'ht10_spending']:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')

# housing
for c in ['cv01_roomsin_hh', 'cv11_electricity', 'cv07_hhshare_withoth_hhs']:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')
df['has_electricity'] = (df.get('cv11_electricity') == 1).astype(float)


# ======================
# SAVE
# ======================
df.to_parquet(OUT + "full.parquet", index=False)

camp = df[df['is_camp'] == 1].copy()
camp.to_parquet(OUT + "camp.parquet", index=False)

print(f"\ncamp sample: {camp.shape}")
print(f"depression prev: {camp['depression'].mean()*100:.1f}%")
print(f"ptsd prev: {camp['ptsd'].mean()*100:.1f}%")
