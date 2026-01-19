"""
01_eda.py - Exploratory Data Analysis for SRTR Kidney Waitlist Risk Calculator

This script:
1. Loads the CAND_KIPA SAS file
2. Shows dataset dimensions and variable types
3. Analyzes key variables for the competing risk model
4. Computes cohort flow (before/after filters)
5. Explores outcome distributions
"""

import pandas as pd
import pyreadstat
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================
DATA_PATH = Path(r"C:\Users\rtp1\Downloads\Compressed\SRTR\cand_kipa.sas7bdat")
MIN_LISTING_DATE = datetime(2015, 1, 1)
ADULT_AGE_GROUPS = ['18-34', '35-49', '50-64', '65+']
FOLLOWUP_YEARS = 5

# Outcome codes
DDKT_REMOVAL_CODES = [4, 14]
DEATH_REMOVAL_CODES = [8, 13]
LDKT_REMOVAL_CODES = [15]

print("=" * 70)
print("SRTR KIDNEY WAITLIST RISK CALCULATOR - EXPLORATORY DATA ANALYSIS")
print("=" * 70)

# ============================================================
# 1. LOAD DATA
# ============================================================
print("\n[1] LOADING DATA...")
print(f"    File: {DATA_PATH}")

df, meta = pyreadstat.read_sas7bdat(DATA_PATH)
print(f"    ✓ Loaded {len(df):,} rows × {len(df.columns)} columns")

# ============================================================
# 2. BASIC DATASET INFO
# ============================================================
print("\n[2] DATASET OVERVIEW")
print("-" * 50)
print(f"    Total records: {len(df):,}")
print(f"    Total columns: {len(df.columns)}")
print(f"    Memory usage:  {df.memory_usage(deep=True).sum() / 1e9:.2f} GB")

# Date range
if 'CAN_LISTING_DT' in df.columns:
    df['CAN_LISTING_DT'] = pd.to_datetime(df['CAN_LISTING_DT'], errors='coerce')
    print(f"\n    Listing date range:")
    print(f"      Min: {df['CAN_LISTING_DT'].min()}")
    print(f"      Max: {df['CAN_LISTING_DT'].max()}")

# ============================================================
# 3. CHECK KEY VARIABLES
# ============================================================
print("\n[3] KEY VARIABLE AVAILABILITY")
print("-" * 50)

key_vars = [
    'WL_ORG', 'CAN_LISTING_DT', 'CAN_AGE_AT_LISTING',
    'CAN_GENDER', 'CAN_RACE', 'CAN_BMI', 'CAN_ABO',
    'CAN_REM_CD', 'CAN_REM_DT', 'CAN_DEATH_DT',
    'REC_TX_DT', 'DON_TY', 'CAN_DGN',
    'CAN_INIT_SRTR_PEAK_PRA', 'CAN_INIT_CUR_PRA',
    'CAN_PREV_KI', 'CAN_FUNCTN_STAT', 'CAN_DIAL'
]

for var in key_vars:
    if var in df.columns:
        n_missing = df[var].isna().sum()
        pct_missing = 100 * n_missing / len(df)
        print(f"    ✓ {var:30s} | Missing: {pct_missing:5.1f}%")
    else:
        print(f"    ✗ {var:30s} | NOT FOUND")

# ============================================================
# 4. COHORT FLOW
# ============================================================
print("\n[4] COHORT FLOW")
print("-" * 50)

cohort_flow = []
n_total = len(df)
cohort_flow.append(("Total records in CAND_KIPA", n_total))

# Filter 1: Kidney only
if 'WL_ORG' in df.columns:
    df_ki = df[df['WL_ORG'] == 'KI'].copy()
    cohort_flow.append(("After: Kidney-only (WL_ORG='KI')", len(df_ki)))
else:
    df_ki = df.copy()
    print("    ⚠ WL_ORG not found, skipping organ filter")

# Filter 2: Listing date >= 2015
df_ki = df_ki[df_ki['CAN_LISTING_DT'] >= MIN_LISTING_DATE]
cohort_flow.append((f"After: Listing ≥ {MIN_LISTING_DATE.year}", len(df_ki)))

# Filter 3: Adults only (using age at listing)
if 'CAN_AGE_AT_LISTING' in df_ki.columns:
    df_adult = df_ki[df_ki['CAN_AGE_AT_LISTING'] >= 18].copy()
    cohort_flow.append(("After: Adults (age ≥ 18)", len(df_adult)))
else:
    df_adult = df_ki.copy()
    print("    ⚠ Age variable not found, skipping age filter")

# Filter 4: 5-year follow-up restriction
data_max_dt = df_adult['CAN_LISTING_DT'].max()
listing_cutoff = data_max_dt - timedelta(days=365*FOLLOWUP_YEARS)
df_final = df_adult[df_adult['CAN_LISTING_DT'] <= listing_cutoff].copy()
cohort_flow.append((f"After: 5-year follow-up possible (listed ≤ {listing_cutoff.strftime('%Y-%m-%d')})", len(df_final)))

# Print cohort flow
print(f"\n    {'Step':<60} | N")
print("    " + "-" * 75)
for step, n in cohort_flow:
    print(f"    {step:<60} | {n:>10,}")

# ============================================================
# 5. OUTCOME DISTRIBUTION (in final cohort)
# ============================================================
print("\n[5] OUTCOME DISTRIBUTION (Final Cohort)")
print("-" * 50)

if 'CAN_REM_CD' in df_final.columns:
    rem_counts = df_final['CAN_REM_CD'].value_counts(dropna=False).sort_index()
    print("\n    CAN_REM_CD value counts:")
    for code, count in rem_counts.head(15).items():
        pct = 100 * count / len(df_final)
        print(f"      {code:>5} : {count:>8,} ({pct:5.1f}%)")
    
    # Categorize outcomes
    df_final['_has_ddkt'] = df_final['CAN_REM_CD'].isin(DDKT_REMOVAL_CODES)
    df_final['_has_death'] = df_final['CAN_REM_CD'].isin(DEATH_REMOVAL_CODES)
    df_final['_has_ldkt'] = df_final['CAN_REM_CD'].isin(LDKT_REMOVAL_CODES)
    
    print(f"\n    Outcome summary:")
    print(f"      DDKT (codes {DDKT_REMOVAL_CODES}):         {df_final['_has_ddkt'].sum():>8,} ({100*df_final['_has_ddkt'].mean():5.1f}%)")
    print(f"      Death/too sick (codes {DEATH_REMOVAL_CODES}): {df_final['_has_death'].sum():>8,} ({100*df_final['_has_death'].mean():5.1f}%)")
    print(f"      LDKT (codes {LDKT_REMOVAL_CODES}):           {df_final['_has_ldkt'].sum():>8,} ({100*df_final['_has_ldkt'].mean():5.1f}%)")

# ============================================================
# 6. PREDICTOR VARIABLE DISTRIBUTIONS
# ============================================================
print("\n[6] PREDICTOR VARIABLE DISTRIBUTIONS (Final Cohort)")
print("-" * 50)

# Age distribution
if 'CAN_AGE_AT_LISTING' in df_final.columns:
    age = df_final['CAN_AGE_AT_LISTING']
    print(f"\n    Age at listing:")
    print(f"      Mean: {age.mean():.1f}, Median: {age.median():.1f}")
    print(f"      Range: {age.min():.0f} - {age.max():.0f}")

# Sex
if 'CAN_GENDER' in df_final.columns:
    print(f"\n    Sex:")
    sex_counts = df_final['CAN_GENDER'].value_counts()
    for s, c in sex_counts.items():
        print(f"      {s}: {c:,} ({100*c/len(df_final):.1f}%)")

# Blood type
if 'CAN_ABO' in df_final.columns:
    print(f"\n    Blood type:")
    abo_counts = df_final['CAN_ABO'].value_counts()
    for abo, c in abo_counts.items():
        print(f"      {abo}: {c:,} ({100*c/len(df_final):.1f}%)")

# BMI
if 'CAN_BMI' in df_final.columns:
    bmi = df_final['CAN_BMI']
    print(f"\n    BMI:")
    print(f"      Mean: {bmi.mean():.1f}, Median: {bmi.median():.1f}")
    print(f"      Missing: {bmi.isna().sum():,} ({100*bmi.isna().mean():.1f}%)")

# cPRA
pra_var = 'CAN_INIT_SRTR_PEAK_PRA' if 'CAN_INIT_SRTR_PEAK_PRA' in df_final.columns else 'CAN_INIT_CUR_PRA'
if pra_var in df_final.columns:
    pra = df_final[pra_var]
    print(f"\n    {pra_var}:")
    print(f"      Mean: {pra.mean():.1f}, Median: {pra.median():.1f}")
    print(f"      Missing: {pra.isna().sum():,} ({100*pra.isna().mean():.1f}%)")

# Dialysis status
if 'CAN_DIAL' in df_final.columns:
    print(f"\n    Dialysis status:")
    dial_counts = df_final['CAN_DIAL'].value_counts(dropna=False)
    for d, c in dial_counts.items():
        print(f"      {d}: {c:,} ({100*c/len(df_final):.1f}%)")

# ============================================================
# 7. SAVE PROCESSED COHORT
# ============================================================
print("\n[7] SAVING PROCESSED COHORT")
print("-" * 50)

output_path = Path(r"c:\Users\rtp1\Programming projects\ai\SRTR Machine learning\data\processed\cohort_eda.parquet")
df_final.to_parquet(output_path, index=False)
print(f"    ✓ Saved {len(df_final):,} records to {output_path.name}")

print("\n" + "=" * 70)
print("EDA COMPLETE")
print("=" * 70)
