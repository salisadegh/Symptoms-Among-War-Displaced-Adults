# comorbidity + PHQ-9 item breakdown
import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

os.makedirs('figures', exist_ok=True)
os.makedirs('tables', exist_ok=True)

camp = pd.read_parquet('data_processed/camp.parquet')

# comorbidity
b = camp[camp['depression'].notna() & camp['ptsd'].notna()]
n = len(b)
dep_only = ((b['depression'] == 1) & (b['ptsd'] == 0)).sum()
ptsd_only = ((b['depression'] == 0) & (b['ptsd'] == 1)).sum()
both = ((b['depression'] == 1) & (b['ptsd'] == 1)).sum()
neither = n - dep_only - ptsd_only - both

print(f"N={n}")
print(f"neither {neither} ({neither/n*100:.1f}%), dep {dep_only} ({dep_only/n*100:.1f}%), "
      f"ptsd {ptsd_only} ({ptsd_only/n*100:.1f}%), both {both} ({both/n*100:.1f}%)")
if ptsd_only + both > 0:
    print(f"{both/(ptsd_only + both)*100:.0f}% of PTSD+ also depressed")

# venn
fig, ax = plt.subplots(figsize=(7, 5))
ax.add_patch(Circle((3.2, 3), 2.3, fc='#FFCDD2', ec='#C62828', lw=2, alpha=.6))
ax.add_patch(Circle((5.3, 3), 1.8, fc='#BBDEFB', ec='#1565C0', lw=2, alpha=.6))
ax.text(2.3, 3, f'Dep only\nn={dep_only}', ha='center', fontsize=10, fontweight='bold')
ax.text(4.5, 3, f'Both\nn={both}', ha='center', fontsize=10, fontweight='bold')
ax.text(6.2, 3, f'PTSD only\nn={ptsd_only}', ha='center', fontsize=10, fontweight='bold')
ax.set_xlim(0, 8.5); ax.set_ylim(0.5, 5.5); ax.set_aspect('equal'); ax.axis('off')
ax.set_title('Depression-PTSD Comorbidity')
plt.savefig('figures/comorbidity.png', dpi=300, bbox_inches='tight')
plt.close()

# item analysis
phq_items = ['tr01_little_interest', 'tr01_feel_down', 'tr01_trouble_sleep',
             'tr01_tired', 'tr01_poor_appetite', 'tr01_feel_bad',
             'tr01_concentrate', 'tr01_slow', 'tr01_wish_dead']
labels = ['Anhedonia', 'Depressed mood', 'Sleep', 'Fatigue', 'Appetite',
          'Guilt', 'Concentration', 'Psychomotor', 'Suicidal ideation']

d = camp[camp['depression'].notna()]
rows = []
for col, lab in zip(phq_items, labels):
    v = pd.to_numeric(d[col], errors='coerce')
    rows.append({'item': lab, 'mean': v.mean(), 'any_pct': (v >= 1).mean() * 100,
                 'daily_pct': (v >= 3).mean() * 100})
pd.DataFrame(rows).to_csv('tables/phq9_items.csv', index=False)

# suicidality
si = pd.to_numeric(d['tr01_wish_dead'], errors='coerce')
print(f"\nsuicidal ideation: {(si >= 1).mean()*100:.1f}% overall")
dep_si = pd.to_numeric(d[d['depression'] == 1]['tr01_wish_dead'], errors='coerce')
print(f"among depressed: {(dep_si >= 1).mean()*100:.1f}%")
