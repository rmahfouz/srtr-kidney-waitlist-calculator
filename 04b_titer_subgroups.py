"""
04b_titer_subgroups.py - TiTER for High-Risk Subgroups

For the general population, DDKT probability always exceeds death probability.
But for HIGH-RISK patients (elderly, frail, diabetic), curves may cross.

This script calculates TiTER for clinically relevant subgroups.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from lifelines import KaplanMeierFitter
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("TiTER BY RISK SUBGROUPS")
print("=" * 70)

# Load data
df = pd.read_parquet("data/processed/cohort_analysis_ready.parquet")
df = df[df['time_days'].notna() & (df['time_days'] > 0)].copy()
df['time_years'] = df['time_days'] / 365.25
print(f"Loaded {len(df):,} records")

def get_cif(df_sub, event_type):
    """Calculate CIF for a subgroup."""
    df_event = df_sub.copy()
    df_event['event_indicator'] = (df_event['event'] == event_type).astype(int)
    
    kmf = KaplanMeierFitter()
    kmf.fit(df_event['time_years'], df_event['event_indicator'])
    
    times = kmf.survival_function_.index.values
    cif = 1 - kmf.survival_function_.values.flatten()
    return times, cif

def calculate_titer(times_ddkt, cif_ddkt, times_death, cif_death):
    """Find crossover point."""
    common_times = np.linspace(0.01, 5, 500)
    interp_ddkt = interp1d(times_ddkt, cif_ddkt, kind='linear', bounds_error=False, fill_value='extrapolate')
    interp_death = interp1d(times_death, cif_death, kind='linear', bounds_error=False, fill_value='extrapolate')
    
    cif_ddkt_interp = interp_ddkt(common_times)
    cif_death_interp = interp_death(common_times)
    
    difference = cif_ddkt_interp - cif_death_interp
    crossover_indices = np.where(np.diff(np.sign(difference)))[0]
    
    if len(crossover_indices) > 0:
        idx = crossover_indices[0]
        t1, t2 = common_times[idx], common_times[idx+1]
        d1, d2 = difference[idx], difference[idx+1]
        titer = t1 - d1 * (t2 - t1) / (d2 - d1)
        prob_at_titer = interp_ddkt(titer)
        return titer, prob_at_titer, common_times, cif_ddkt_interp, cif_death_interp
    return None, None, common_times, cif_ddkt_interp, cif_death_interp

# ============================================================
# SUBGROUP ANALYSIS
# ============================================================
print("\n" + "=" * 70)
print("SUBGROUP TITER ANALYSIS")
print("=" * 70)

subgroups = {
    'Overall Population': df,
    'Age 65+': df[df['age_group'] == '65+'],
    'Age 65+ & Diabetic': df[(df['age_group'] == '65+') & (df['esrd_cause'] == 'Diabetes')],
    'Age 65+ & Frail': df[(df['age_group'] == '65+') & (df['functional_status'] == 'Frail')],
    'Age 65+ & Diabetic & Frail': df[(df['age_group'] == '65+') & 
                                      (df['esrd_cause'] == 'Diabetes') & 
                                      (df['functional_status'] == 'Frail')],
    'Age 18-34': df[df['age_group'] == '18-34'],
    'Functional Status: Frail': df[df['functional_status'] == 'Frail'],
    'Prior Kidney Tx': df[df['prior_kidney_tx'] == 'Yes'],
}

results = []
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

for idx, (name, df_sub) in enumerate(subgroups.items()):
    n = len(df_sub)
    
    if n < 100:
        print(f"\n{name}: N={n} (too small, skipping)")
        continue
    
    times_ddkt, cif_ddkt = get_cif(df_sub, event_type=1)
    times_death, cif_death = get_cif(df_sub, event_type=2)
    
    titer, prob_at_titer, common_times, cif_ddkt_interp, cif_death_interp = calculate_titer(
        times_ddkt, cif_ddkt, times_death, cif_death
    )
    
    # Plot
    ax = axes[idx]
    ax.plot(common_times, cif_ddkt_interp * 100, label='DDKT', color='#2ecc71', linewidth=2)
    ax.plot(common_times, cif_death_interp * 100, label='Death', color='#e74c3c', linewidth=2)
    
    if titer:
        ax.axvline(x=titer, color='#3498db', linestyle='--', linewidth=1.5)
        ax.plot(titer, prob_at_titer * 100, 'ko', markersize=8)
        title_str = f"{name}\nN={n:,}, TiTER={titer:.1f}y"
        titer_str = f"{titer:.2f} years ({titer*12:.0f} months)"
    else:
        title_str = f"{name}\nN={n:,}, No TiTER"
        titer_str = "No crossover"
    
    ax.set_title(title_str, fontsize=10)
    ax.set_xlabel('Years', fontsize=8)
    ax.set_ylabel('CIF (%)', fontsize=8)
    ax.set_xlim(0, 5)
    ax.set_ylim(0, max(cif_ddkt_interp.max(), cif_death_interp.max()) * 100 + 5)
    ax.grid(True, alpha=0.3)
    if idx == 0:
        ax.legend(fontsize=8)
    
    # Store results
    results.append({
        'Subgroup': name,
        'N': n,
        'TiTER (years)': f"{titer:.2f}" if titer else "N/A",
        'TiTER (months)': f"{titer*12:.0f}" if titer else "N/A",
        'P at TiTER': f"{prob_at_titer*100:.1f}%" if prob_at_titer else "N/A",
        '5y DDKT': f"{cif_ddkt_interp[-1]*100:.1f}%",
        '5y Death': f"{cif_death_interp[-1]*100:.1f}%"
    })
    
    print(f"\n{name}:")
    print(f"  N = {n:,}")
    print(f"  TiTER = {titer_str}")
    print(f"  5-year DDKT: {cif_ddkt_interp[-1]*100:.1f}%")
    print(f"  5-year Death: {cif_death_interp[-1]*100:.1f}%")

plt.tight_layout()
plt.savefig('results/titer_subgroups.png', dpi=150, bbox_inches='tight')
print(f"\n✓ Saved subgroup plots to results/titer_subgroups.png")

# Save results table
results_df = pd.DataFrame(results)
results_df.to_csv('results/titer_subgroups.csv', index=False)
print(f"✓ Saved results to results/titer_subgroups.csv")

print("\n" + "=" * 70)
print("SUMMARY TABLE")
print("=" * 70)
print(results_df.to_string(index=False))
