#!/usr/bin/env python3
# manuscript figures
import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

os.makedirs('figures', exist_ok=True)

camp = pd.read_parquet('data_processed/camp.parquet')
full = pd.read_parquet('data_processed/full.parquet')

# --- prevalence figure ---
d = camp[camp['depression'].notna()]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

bins = pd.cut(d['phq9_total'], [-1, 4, 9, 14, 19, 27],
              labels=['None/min\n(0-4)', 'Mild\n(5-9)', 'Moderate\n(10-14)',
                      'Mod-sev\n(15-19)', 'Severe\n(20-27)'])
pcts = bins.value_counts(normalize=True, sort=False) * 100
ax1.bar(range(5), pcts.values, color=['#4caf50', '#8bc34a', '#ff9800', '#f44336', '#b71c1c'],
        edgecolor='white')
ax1.set_xticks(range(5)); ax1.set_xticklabels(pcts.index, fontsize=9)
for i, v in enumerate(pcts.values):
    ax1.text(i, v + 0.5, f'{v:.1f}%', ha='center', fontsize=9)
ax1.set_ylabel('Percentage'); ax1.set_title('PHQ-9 Severity')

ptsd_pct = d['ptsd'].mean() * 100
ax2.bar(['PTSD+', 'PTSD-'], [ptsd_pct, 100 - ptsd_pct],
        color=['#d32f2f', '#90a4ae'], width=0.5)
ax2.set_ylabel('Percentage'); ax2.set_title('PTSD')
plt.tight_layout()
plt.savefig('figures/prevalence.png', dpi=300, bbox_inches='tight')
plt.close()

# --- flowchart ---
n_all = len(full)
n_camp = (full['settlement_type'] == 1).sum()
n_phq = camp['depression'].notna().sum()
n_htq = camp['ptsd'].notna().sum()
dep_pct = camp['depression'].mean() * 100
ptsd_pct = camp['ptsd'].mean() * 100

fig, ax = plt.subplots(figsize=(9, 9))
ax.set_xlim(0, 10); ax.set_ylim(0, 11); ax.axis('off')

def bx(x, y, w, h, txt, fc='#E3F2FD', ec='#1565C0', fs=9.5, bold=False):
    r = mpatches.FancyBboxPatch((x - w/2, y - h/2), w, h,
        boxstyle='round,pad=0.12', fc=fc, ec=ec, lw=1.5)
    ax.add_patch(r)
    ax.text(x, y, txt, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal')

def ar(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color='#424242', lw=1.5))

bx(5, 10, 6, 0.7, f'CBPS Baseline 2019\nFiltered sample: {n_all:,}', bold=True)
ar(5, 9.65, 5, 9.15)
bx(5, 8.8, 5, 0.6, f'Camp residents: {n_camp:,}', fc='#C8E6C9', ec='#2E7D32', bold=True)
ar(5, 8.5, 5, 8.0)
bx(5, 7.7, 6, 0.5, f'PHQ-9 valid: {n_phq:,}  |  HTQ valid: {n_htq:,}', fc='#C8E6C9', ec='#2E7D32')
ar(3.5, 7.45, 3, 6.85)
ar(7, 7.45, 7.5, 6.85)
bx(3, 6.4, 3, 0.8, f'Depression\nN={n_phq:,}\n{dep_pct:.1f}%', fc='#FFCDD2', ec='#C62828', bold=True)
bx(7.5, 6.4, 3, 0.8, f'PTSD\nN={n_htq:,}\n{ptsd_pct:.1f}%', fc='#FFCDD2', ec='#C62828', bold=True)

plt.savefig('figures/flowchart.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print("figures done")
