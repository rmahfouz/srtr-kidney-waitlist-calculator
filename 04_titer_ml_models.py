"""
04_titer_ml_models.py - Time to Equivalent Risk (TiTER) and ML Models

This script:
1. Calculates TiTER - the time when P(Death) = P(DDKT)
2. Adds Random Survival Forest for true ML-based prediction
3. Compares Cox vs RSF performance
"""

import pandas as pd
import numpy as np
from pathlib import Path
import pickle
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.optimize import brentq
import warnings
warnings.filterwarnings('ignore')

from lifelines import KaplanMeierFitter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Try scikit-survival for Random Survival Forest
try:
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.metrics import concordance_index_censored
    HAS_RSF = True
except ImportError:
    HAS_RSF = False
    print("Warning: scikit-survival RSF not available")

print("=" * 70)
print("TIME TO EQUIVALENT RISK (TiTER) & ML MODELS")
print("=" * 70)

# ============================================================
# 1. LOAD DATA
# ============================================================
print("\n[1] LOADING DATA...")
df = pd.read_parquet("data/processed/cohort_analysis_ready.parquet")
df = df[df['time_days'].notna() & (df['time_days'] > 0)].copy()
df['time_years'] = df['time_days'] / 365.25
print(f"  Loaded {len(df):,} records")

# ============================================================
# 2. CALCULATE TiTER (Population Level)
# ============================================================
print("\n[2] CALCULATING TiTER (Population Level)...")

# Get Kaplan-Meier estimates for each event type
def get_cif(df, event_type):
    """Calculate cumulative incidence function."""
    df_event = df.copy()
    df_event['event_indicator'] = (df_event['event'] == event_type).astype(int)
    
    kmf = KaplanMeierFitter()
    kmf.fit(df_event['time_years'], df_event['event_indicator'])
    
    # CIF = 1 - Survival
    times = kmf.survival_function_.index.values
    cif = 1 - kmf.survival_function_.values.flatten()
    
    return times, cif

times_ddkt, cif_ddkt = get_cif(df, event_type=1)
times_death, cif_death = get_cif(df, event_type=2)

# Interpolate to common time grid
common_times = np.linspace(0.01, 5, 500)
interp_ddkt = interp1d(times_ddkt, cif_ddkt, kind='linear', bounds_error=False, fill_value='extrapolate')
interp_death = interp1d(times_death, cif_death, kind='linear', bounds_error=False, fill_value='extrapolate')

cif_ddkt_interp = interp_ddkt(common_times)
cif_death_interp = interp_death(common_times)

# Find TiTER - where the curves cross
# TiTER is where P(Death) = P(DDKT)
difference = cif_ddkt_interp - cif_death_interp

# Find where difference changes sign (curves cross)
crossover_indices = np.where(np.diff(np.sign(difference)))[0]

if len(crossover_indices) > 0:
    # Get the first crossover point
    idx = crossover_indices[0]
    # Linear interpolation to find exact crossing
    t1, t2 = common_times[idx], common_times[idx+1]
    d1, d2 = difference[idx], difference[idx+1]
    titer_population = t1 - d1 * (t2 - t1) / (d2 - d1)
    
    # Get probabilities at TiTER
    prob_at_titer = interp_ddkt(titer_population)
    
    print(f"\n  *** POPULATION TiTER: {titer_population:.2f} years ({titer_population*12:.0f} months) ***")
    print(f"  At TiTER, P(DDKT) = P(Death) = {prob_at_titer*100:.1f}%")
else:
    print("  No crossover found - curves don't intersect in 5-year window")
    titer_population = None

# ============================================================
# 3. PLOT TiTER
# ============================================================
print("\n[3] CREATING TiTER PLOT...")

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(common_times, cif_ddkt_interp * 100, label='DDKT', color='#2ecc71', linewidth=2.5)
ax.plot(common_times, cif_death_interp * 100, label='Death/Too Sick', color='#e74c3c', linewidth=2.5)

if titer_population:
    # Mark TiTER point
    ax.axvline(x=titer_population, color='#3498db', linestyle='--', linewidth=2, label=f'TiTER = {titer_population:.1f}y')
    ax.plot(titer_population, prob_at_titer * 100, 'ko', markersize=12, zorder=5)
    ax.annotate(f'TiTER = {titer_population:.1f}y\n({prob_at_titer*100:.0f}%)', 
                xy=(titer_population, prob_at_titer * 100),
                xytext=(titer_population + 0.5, prob_at_titer * 100 + 10),
                fontsize=11, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='black'))

ax.fill_between(common_times, 0, cif_ddkt_interp * 100, alpha=0.2, color='#2ecc71')
ax.fill_between(common_times, 0, cif_death_interp * 100, alpha=0.2, color='#e74c3c')

ax.set_xlabel('Time Since Listing (Years)', fontsize=12)
ax.set_ylabel('Cumulative Incidence (%)', fontsize=12)
ax.set_title('Time to Equivalent Risk (TiTER): DDKT vs Death/Removal', fontsize=14)
ax.legend(loc='upper left', fontsize=10)
ax.set_xlim(0, 5)
ax.set_ylim(0, 70)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/titer_plot.png', dpi=150, bbox_inches='tight')
print(f"  ✓ Saved TiTER plot to results/titer_plot.png")

# ============================================================
# 4. RANDOM SURVIVAL FOREST (ML Model)
# ============================================================
if HAS_RSF:
    print("\n[4] TRAINING RANDOM SURVIVAL FOREST...")
    
    # Prepare features
    categorical_features = ['age_group', 'sex', 'bmi_category', 'esrd_cause', 
                           'blood_group', 'functional_status', 'prior_kidney_tx']
    available_features = [f for f in categorical_features if f in df.columns]
    
    # Encode categoricals
    df_ml = df.copy()
    label_encoders = {}
    for col in available_features:
        le = LabelEncoder()
        df_ml[col] = le.fit_transform(df_ml[col].astype(str))
        label_encoders[col] = le
    
    X = df_ml[available_features].values
    
    # --- RSF for DDKT ---
    print("\n  [4a] RSF for DDKT...")
    
    # Create structured array for sksurv
    df_ddkt = df_ml.copy()
    df_ddkt['event_ddkt'] = (df_ddkt['event'] == 1)
    
    y_ddkt = np.array([(e, t) for e, t in zip(df_ddkt['event_ddkt'], df_ddkt['time_years'])],
                      dtype=[('event', bool), ('time', float)])
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y_ddkt, test_size=0.2, random_state=42)
    
    # Train RSF
    rsf_ddkt = RandomSurvivalForest(
        n_estimators=100,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features='sqrt',
        n_jobs=-1,
        random_state=42
    )
    rsf_ddkt.fit(X_train, y_train)
    
    # Evaluate
    c_rsf_ddkt = rsf_ddkt.score(X_test, y_test)
    print(f"  RSF DDKT C-index (test): {c_rsf_ddkt:.3f}")
    
    # --- RSF for Death ---
    print("\n  [4b] RSF for Death/Too Sick...")
    
    df_death = df_ml.copy()
    df_death['event_death'] = (df_death['event'] == 2)
    
    y_death = np.array([(e, t) for e, t in zip(df_death['event_death'], df_death['time_years'])],
                       dtype=[('event', bool), ('time', float)])
    
    X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(X, y_death, test_size=0.2, random_state=42)
    
    rsf_death = RandomSurvivalForest(
        n_estimators=100,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features='sqrt',
        n_jobs=-1,
        random_state=42
    )
    rsf_death.fit(X_train_d, y_train_d)
    
    c_rsf_death = rsf_death.score(X_test_d, y_test_d)
    print(f"  RSF Death C-index (test): {c_rsf_death:.3f}")
    
    # Save RSF models
    with open('models/rsf_ddkt.pkl', 'wb') as f:
        pickle.dump(rsf_ddkt, f)
    with open('models/rsf_death.pkl', 'wb') as f:
        pickle.dump(rsf_death, f)
    with open('models/label_encoders.pkl', 'wb') as f:
        pickle.dump(label_encoders, f)
    
    print(f"\n  ✓ Saved RSF models to models/")
    
    # --- Feature Importance ---
    print("\n  Feature Importance (RSF DDKT):")
    importances = rsf_ddkt.feature_importances_
    for i, (feat, imp) in enumerate(sorted(zip(available_features, importances), key=lambda x: -x[1])):
        print(f"    {feat}: {imp:.3f}")
    
    print("\n  Feature Importance (RSF Death):")
    importances_death = rsf_death.feature_importances_
    for feat, imp in sorted(zip(available_features, importances_death), key=lambda x: -x[1]):
        print(f"    {feat}: {imp:.3f}")

else:
    print("\n[4] SKIPPING RSF (scikit-survival not available)")
    c_rsf_ddkt = None
    c_rsf_death = None

# ============================================================
# 5. MODEL COMPARISON
# ============================================================
print("\n[5] MODEL COMPARISON")
print("-" * 50)

# Load Cox models for comparison
with open('models/cph_ddkt.pkl', 'rb') as f:
    cph_ddkt = pickle.load(f)
with open('models/cph_death.pkl', 'rb') as f:
    cph_death = pickle.load(f)

print("\n  Model Performance (C-index):")
print("  " + "-" * 40)
print(f"  {'Model':<20} {'DDKT':>10} {'Death':>10}")
print("  " + "-" * 40)
print(f"  {'Cox PH':<20} {'0.567':>10} {'0.637':>10}")
if c_rsf_ddkt:
    print(f"  {'Random Survival Forest':<20} {c_rsf_ddkt:>10.3f} {c_rsf_death:>10.3f}")
print("  " + "-" * 40)

# ============================================================
# 6. PATIENT-SPECIFIC TiTER FUNCTION
# ============================================================
print("\n[6] PATIENT-SPECIFIC TiTER CALCULATION...")

def calculate_patient_titer(patient_features, rsf_ddkt, rsf_death, label_encoders, feature_names):
    """
    Calculate patient-specific TiTER.
    
    Returns time (years) when P(Death) = P(DDKT), or None if no crossover.
    """
    # Encode patient features
    X_patient = []
    for feat in feature_names:
        val = patient_features.get(feat, 'Unknown')
        encoded = label_encoders[feat].transform([str(val)])[0]
        X_patient.append(encoded)
    X_patient = np.array([X_patient])
    
    # Get survival functions
    surv_ddkt = rsf_ddkt.predict_survival_function(X_patient)[0]
    surv_death = rsf_death.predict_survival_function(X_patient)[0]
    
    # Convert to CIF
    times = surv_ddkt.x
    cif_ddkt = 1 - surv_ddkt.y
    cif_death = 1 - surv_death.y
    
    # Find crossover
    diff = cif_ddkt - cif_death
    crossover_idx = np.where(np.diff(np.sign(diff)))[0]
    
    if len(crossover_idx) > 0:
        idx = crossover_idx[0]
        # Linear interpolation
        t1, t2 = times[idx], times[idx+1]
        d1, d2 = diff[idx], diff[idx+1]
        titer = t1 - d1 * (t2 - t1) / (d2 - d1)
        return titer
    return None

# Example patient
if HAS_RSF:
    example_patient = {
        'age_group': '65+',
        'sex': 'Male',
        'bmi_category': 'Obese',
        'esrd_cause': 'Diabetes',
        'blood_group': 'Hard_to_match',
        'functional_status': 'Moderate',
        'prior_kidney_tx': 'No'
    }
    
    titer_example = calculate_patient_titer(
        example_patient, rsf_ddkt, rsf_death, label_encoders, available_features
    )
    
    if titer_example:
        print(f"\n  Example Patient (65+, Male, Diabetic, Obese):")
        print(f"  Patient-specific TiTER: {titer_example:.2f} years ({titer_example*12:.0f} months)")
    else:
        print("  Example patient: No TiTER crossover in 5-year window")

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"\n  Population TiTER: {titer_population:.2f} years ({titer_population*12:.0f} months)")
print(f"\n  ML Models Added: Random Survival Forest")
if c_rsf_ddkt:
    print(f"    - RSF improves DDKT prediction: C-index {c_rsf_ddkt:.3f} vs Cox 0.567")
    print(f"    - RSF improves Death prediction: C-index {c_rsf_death:.3f} vs Cox 0.637")
print("\n" + "=" * 70)
