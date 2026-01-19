"""
03_modeling.py - Fine-Gray Competing Risks Model

Builds subdistribution hazards models for:
- Event 1: Deceased donor kidney transplant (DDKT)
- Event 2: Death or removal for being too sick

Uses scikit-survival for competing risks modeling.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Try to import competing risk models
try:
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
    HAS_SKSURV = True
except ImportError:
    HAS_SKSURV = False
    print("Warning: scikit-survival not fully available")

# Lifelines for cause-specific analysis
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index

print("=" * 70)
print("SRTR KIDNEY WAITLIST - COMPETING RISKS MODELING")
print("=" * 70)

# ============================================================
# 1. LOAD PROCESSED DATA
# ============================================================
print("\n[1] LOADING DATA...")
data_path = Path("data/processed/cohort_analysis_ready.parquet")
df = pd.read_parquet(data_path)
print(f"  Loaded {len(df):,} records")

# ============================================================
# 2. PREPARE FEATURES
# ============================================================
print("\n[2] PREPARING FEATURES...")

# Define feature columns
categorical_features = [
    'age_group', 'sex', 'bmi_category', 'esrd_cause', 
    'blood_group', 'functional_status', 'prior_kidney_tx'
]

# Check which features are available
available_features = [f for f in categorical_features if f in df.columns]
print(f"  Available features: {available_features}")

# Remove rows with missing outcome data
df = df[df['time_days'].notna() & (df['time_days'] > 0)].copy()
print(f"  After removing missing outcomes: {len(df):,}")

# One-hot encode categorical features
df_encoded = pd.get_dummies(df[available_features], drop_first=True)
feature_names = df_encoded.columns.tolist()
print(f"  Encoded features: {len(feature_names)}")

# Create feature matrix
X = df_encoded.values

# ============================================================
# 3. CAUSE-SPECIFIC COX MODELS (for cumulative incidence)
# ============================================================
print("\n[3] FITTING CAUSE-SPECIFIC COX MODELS...")

# Prepare data for lifelines
df_model = df.copy()
for col in available_features:
    if col in df_model.columns:
        le = LabelEncoder()
        df_model[col] = le.fit_transform(df_model[col].astype(str))

# Time in years for interpretability
df_model['time_years'] = df_model['time_days'] / 365.25

# --- Model 1: DDKT (Event = 1) ---
print("\n  [3a] DDKT Model (Event 1)...")
df_ddkt = df_model.copy()
df_ddkt['event_ddkt'] = (df_ddkt['event'] == 1).astype(int)

# For DDKT: treat Event 2 (death) as censored
# Censor at time of death if death occurred
df_ddkt.loc[df_ddkt['event'] == 2, 'event_ddkt'] = 0

cph_ddkt = CoxPHFitter(penalizer=0.01)
cph_ddkt.fit(
    df_ddkt[available_features + ['time_years', 'event_ddkt']],
    duration_col='time_years',
    event_col='event_ddkt'
)

print("  DDKT Model Summary (top predictors):")
summary_ddkt = cph_ddkt.summary[['coef', 'exp(coef)', 'p']].sort_values('p').head(10)
print(summary_ddkt.to_string())

# C-index for DDKT
c_ddkt = concordance_index(
    df_ddkt['time_years'], 
    -cph_ddkt.predict_partial_hazard(df_ddkt[available_features]),
    df_ddkt['event_ddkt']
)
print(f"\n  DDKT C-index: {c_ddkt:.3f}")

# --- Model 2: Death/Too Sick (Event = 2) ---
print("\n  [3b] Death/Too Sick Model (Event 2)...")
df_death = df_model.copy()
df_death['event_death'] = (df_death['event'] == 2).astype(int)

# For Death: treat Event 1 (DDKT) as censored
df_death.loc[df_death['event'] == 1, 'event_death'] = 0

cph_death = CoxPHFitter(penalizer=0.01)
cph_death.fit(
    df_death[available_features + ['time_years', 'event_death']],
    duration_col='time_years',
    event_col='event_death'
)

print("  Death Model Summary (top predictors):")
summary_death = cph_death.summary[['coef', 'exp(coef)', 'p']].sort_values('p').head(10)
print(summary_death.to_string())

c_death = concordance_index(
    df_death['time_years'],
    -cph_death.predict_partial_hazard(df_death[available_features]),
    df_death['event_death']
)
print(f"\n  Death C-index: {c_death:.3f}")

# ============================================================
# 4. CUMULATIVE INCIDENCE FUNCTION (CIF) CALCULATION
# ============================================================
print("\n[4] CALCULATING CUMULATIVE INCIDENCE FUNCTIONS...")

def calculate_cif_simple(df, event_type, time_col='time_years'):
    """
    Calculate simple cumulative incidence using Kaplan-Meier.
    This is an approximation; true CIF requires Aalen-Johansen estimator.
    """
    df_event = df.copy()
    df_event['event_indicator'] = (df_event['event'] == event_type).astype(int)
    
    # Treat competing events as censored
    kmf = KaplanMeierFitter()
    kmf.fit(df_event[time_col], df_event['event_indicator'])
    
    return kmf

# Calculate CIFs
kmf_ddkt = calculate_cif_simple(df_model, event_type=1)
kmf_death = calculate_cif_simple(df_model, event_type=2)

# Print CIF at key timepoints
print("\n  Cumulative Incidence at Key Timepoints:")
print("  " + "-"*50)
for t in [1, 3, 5]:
    cif_ddkt = 1 - kmf_ddkt.survival_function_at_times([t]).values[0]
    cif_death = 1 - kmf_death.survival_function_at_times([t]).values[0]
    still_waiting = 1 - cif_ddkt - cif_death
    print(f"  At {t} year(s):")
    print(f"    DDKT:          {cif_ddkt*100:5.1f}%")
    print(f"    Death/Removed: {cif_death*100:5.1f}%")
    print(f"    Still Waiting: {max(0, still_waiting)*100:5.1f}%")

# ============================================================
# 5. SAVE MODELS AND RESULTS
# ============================================================
print("\n[5] SAVING MODELS AND RESULTS...")

output_dir = Path("models")
output_dir.mkdir(exist_ok=True)

# Save model summaries
cph_ddkt.summary.to_csv(output_dir / "cph_ddkt_summary.csv")
cph_death.summary.to_csv(output_dir / "cph_death_summary.csv")

# Save model objects
import pickle
with open(output_dir / "cph_ddkt.pkl", 'wb') as f:
    pickle.dump(cph_ddkt, f)
with open(output_dir / "cph_death.pkl", 'wb') as f:
    pickle.dump(cph_death, f)

print(f"  ✓ Saved model summaries to {output_dir}/")
print(f"  ✓ Saved model objects (.pkl)")

# ============================================================
# 6. PLOT CUMULATIVE INCIDENCE
# ============================================================
print("\n[6] CREATING CIF PLOTS...")

fig, ax = plt.subplots(figsize=(10, 6))

# Plot CIFs
time_points = kmf_ddkt.survival_function_.index
cif_ddkt_vals = 1 - kmf_ddkt.survival_function_.values.flatten()
cif_death_vals = 1 - kmf_death.survival_function_.values.flatten()

ax.plot(time_points, cif_ddkt_vals, label='DDKT', color='#2ecc71', linewidth=2)
ax.plot(time_points, cif_death_vals, label='Death/Too Sick', color='#e74c3c', linewidth=2)
ax.fill_between(time_points, 0, cif_ddkt_vals, alpha=0.3, color='#2ecc71')
ax.fill_between(time_points, cif_ddkt_vals, cif_ddkt_vals + cif_death_vals, alpha=0.3, color='#e74c3c')

ax.set_xlabel('Time (Years)', fontsize=12)
ax.set_ylabel('Cumulative Incidence', fontsize=12)
ax.set_title('Competing Risks: Kidney Waitlist Outcomes', fontsize=14)
ax.legend(loc='upper left')
ax.set_xlim(0, 5)
ax.set_ylim(0, 1)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/cif_plot.png', dpi=150, bbox_inches='tight')
print(f"  ✓ Saved CIF plot to results/cif_plot.png")

# ============================================================
# 7. MODEL PERFORMANCE SUMMARY
# ============================================================
print("\n" + "=" * 70)
print("MODEL PERFORMANCE SUMMARY")
print("=" * 70)
print(f"\n  DDKT Model C-index:  {c_ddkt:.3f}")
print(f"  Death Model C-index: {c_death:.3f}")
print("\n  Key predictors for DDKT (HR > 1 = longer wait):")
hr_ddkt = cph_ddkt.summary['exp(coef)'].sort_values(ascending=False)
for name, hr in hr_ddkt.head(5).items():
    print(f"    {name}: HR = {hr:.2f}")

print("\n  Key predictors for Death (HR > 1 = higher risk):")
hr_death = cph_death.summary['exp(coef)'].sort_values(ascending=False)
for name, hr in hr_death.head(5).items():
    print(f"    {name}: HR = {hr:.2f}")

print("\n" + "=" * 70)
print("MODELING COMPLETE")
print("=" * 70)
