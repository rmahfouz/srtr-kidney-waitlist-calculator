"""
02_preprocessing.py - Run full preprocessing and outcome derivation pipeline

This script:
1. Loads CAND_KIPA data
2. Applies cohort criteria
3. Derives baseline features
4. Calculates competing risk outcomes
5. Saves analysis-ready dataset
"""

import pandas as pd
import numpy as np
import pyreadstat
from datetime import datetime, timedelta
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.preprocessing import load_cand_kipa, apply_cohort_criteria, derive_features
from src.outcomes import derive_competing_risk_outcome, summarize_outcomes

print("=" * 70)
print("SRTR KIDNEY WAITLIST - PREPROCESSING PIPELINE")
print("=" * 70)

# ============================================================
# 1. LOAD DATA
# ============================================================
print("\n[1] LOADING DATA...")
df, meta = load_cand_kipa()

# ============================================================
# 2. APPLY COHORT CRITERIA
# ============================================================
print("\n[2] APPLYING COHORT CRITERIA...")
df_filtered, cohort_flow = apply_cohort_criteria(df, verbose=True)
print(f"\n  Final cohort: {len(df_filtered):,} patients")

# ============================================================
# 3. DERIVE BASELINE FEATURES
# ============================================================
print("\n[3] DERIVING BASELINE FEATURES...")
df_processed = derive_features(df_filtered)

# Show feature distributions
print("\n  Feature distributions:")
for col in ['age_group', 'sex', 'bmi_category', 'esrd_cause', 'blood_group', 'functional_status', 'prior_kidney_tx']:
    if col in df_processed.columns:
        print(f"\n  {col}:")
        vc = df_processed[col].value_counts()
        for val, count in vc.head(6).items():
            pct = 100 * count / len(df_processed)
            print(f"    {val}: {count:,} ({pct:.1f}%)")

# ============================================================
# 4. DERIVE COMPETING RISK OUTCOMES
# ============================================================
print("\n[4] DERIVING COMPETING RISK OUTCOMES...")
print("  (This may take a few minutes for large datasets...)")

# Process in chunks to show progress
chunk_size = 50000
n_chunks = (len(df_processed) + chunk_size - 1) // chunk_size
results = []

for i in range(n_chunks):
    start = i * chunk_size
    end = min((i + 1) * chunk_size, len(df_processed))
    chunk = df_processed.iloc[start:end]
    chunk_processed = derive_competing_risk_outcome(chunk)
    results.append(chunk_processed)
    print(f"  Processed {end:,}/{len(df_processed):,} ({100*end/len(df_processed):.0f}%)")

df_final = pd.concat(results, ignore_index=True)

# Summarize outcomes
summarize_outcomes(df_final)

# ============================================================
# 5. SAVE PROCESSED DATA
# ============================================================
print("\n[5] SAVING PROCESSED DATA...")

output_dir = Path(__file__).parent / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

# Select columns for analysis
analysis_cols = [
    # Identifiers
    'PX_ID', 'PERS_ID',
    
    # Dates
    'CAN_LISTING_DT',
    
    # Outcomes
    'event', 'time_days', 'event_date', 'event_type',
    
    # Demographics
    'CAN_AGE_AT_LISTING', 'age_group', 'sex',
    
    # Clinical
    'CAN_BMI', 'bmi_category', 'esrd_cause', 'functional_status',
    
    # Allocation
    'CAN_ABO', 'blood_group', 'CAN_LISTING_OPO_CD',
    
    # Prior transplant
    'prior_kidney_tx',
    
    # Dialysis
    'on_dialysis',
]

# Keep only columns that exist
analysis_cols = [c for c in analysis_cols if c in df_final.columns]
df_analysis = df_final[analysis_cols].copy()

# Save as parquet
output_path = output_dir / "cohort_analysis_ready.parquet"
df_analysis.to_parquet(output_path, index=False)
print(f"  ✓ Saved {len(df_analysis):,} records to {output_path.name}")

# Also save cohort flow
cohort_flow_df = pd.DataFrame(cohort_flow, columns=['Step', 'N'])
cohort_flow_df.to_csv(output_dir / "cohort_flow.csv", index=False)
print(f"  ✓ Saved cohort flow to cohort_flow.csv")

print("\n" + "=" * 70)
print("PREPROCESSING COMPLETE")
print("=" * 70)
