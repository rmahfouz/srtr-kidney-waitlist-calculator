"""
preprocessing.py - Data preprocessing for SRTR Kidney Waitlist Risk Calculator

Handles:
1. Loading CAND_KIPA SAS data
2. Applying cohort inclusion/exclusion criteria
3. Deriving features (BMI categories, blood groups, ESRD cause, etc.)
4. Missing data handling
"""

import pandas as pd
import numpy as np
import pyreadstat
from datetime import datetime, timedelta
from pathlib import Path

from src.config import (
    CAND_KIPA_PATH, MIN_LISTING_DATE, ADULT_AGE_GROUPS, FOLLOWUP_YEARS,
    ESRD_CAUSE_MAPPING, BLOOD_GROUP_MAPPING, BMI_CATEGORIES, FUNCSTAT_MAPPING
)


def load_cand_kipa(path=CAND_KIPA_PATH):
    """Load CAND_KIPA SAS file."""
    print(f"Loading {path}...")
    df, meta = pyreadstat.read_sas7bdat(str(path))
    print(f"  Loaded {len(df):,} rows × {len(df.columns)} columns")
    return df, meta


def apply_cohort_criteria(df, verbose=True):
    """
    Apply inclusion/exclusion criteria per readme spec.
    
    Returns filtered dataframe and cohort flow dict.
    """
    cohort_flow = []
    
    # Convert dates
    df['CAN_LISTING_DT'] = pd.to_datetime(df['CAN_LISTING_DT'], errors='coerce')
    
    n_total = len(df)
    cohort_flow.append(("Total records", n_total))
    
    # 1. Kidney only
    df = df[df['WL_ORG'] == 'KI'].copy()
    cohort_flow.append(("Kidney-only (WL_ORG='KI')", len(df)))
    
    # 2. Listing date >= 2015
    df = df[df['CAN_LISTING_DT'] >= MIN_LISTING_DATE]
    cohort_flow.append((f"Listing ≥ {MIN_LISTING_DATE.year}", len(df)))
    
    # 3. Adults only (age >= 18)
    df = df[df['CAN_AGE_AT_LISTING'] >= 18]
    cohort_flow.append(("Adults (age ≥ 18)", len(df)))
    
    # 4. 5-year follow-up restriction
    data_max_dt = df['CAN_LISTING_DT'].max()
    listing_cutoff = data_max_dt - timedelta(days=365 * FOLLOWUP_YEARS)
    df = df[df['CAN_LISTING_DT'] <= listing_cutoff]
    cohort_flow.append((f"5-year follow-up possible (≤ {listing_cutoff.strftime('%Y-%m-%d')})", len(df)))
    
    if verbose:
        print("\n=== COHORT FLOW ===")
        for step, n in cohort_flow:
            print(f"  {step}: {n:,}")
    
    return df.copy(), cohort_flow


def derive_bmi_category(bmi):
    """Categorize BMI into clinical groups."""
    if pd.isna(bmi) or bmi <= 0 or bmi > 100:  # Filter obvious errors
        return 'Unknown'
    elif bmi < 18.5:
        return 'Underweight'
    elif bmi < 25:
        return 'Normal'
    elif bmi < 30:
        return 'Overweight'
    else:
        return 'Obese'


def derive_blood_group(abo):
    """Group blood types into allocation difficulty groups."""
    if pd.isna(abo):
        return 'Unknown'
    abo_upper = str(abo).upper()
    if abo_upper in ['O', 'B']:
        return 'Hard_to_match'  # Group 1
    elif abo_upper in ['A', 'AB', 'A1', 'A2', 'A1B', 'A2B']:
        return 'Easier_to_match'  # Group 2
    else:
        return 'Unknown'


def derive_esrd_cause(dgn_code):
    """
    Map SRTR diagnosis code to ESRD cause category.
    
    SRTR uses 3000-series codes in newer data:
    - 3070: Diabetes Type 2
    - 3072: Diabetes Type 1
    - 3040: Hypertensive nephrosclerosis
    - 3069: Polycystic kidney disease (ADPKD)
    - 3004-3009, 3018, etc: Glomerulonephritis variants
    """
    if pd.isna(dgn_code):
        return 'Other'
    
    try:
        dgn = int(dgn_code)
    except (ValueError, TypeError):
        return 'Other'
    
    # Diabetes (Type 1 and Type 2)
    if dgn in [3070, 3072, 3073]:
        return 'Diabetes'
    
    # Hypertension / Nephrosclerosis
    if dgn in [3040, 3041, 3042]:
        return 'Hypertension'
    
    # Polycystic Kidney Disease (ADPKD)
    if dgn in [3069]:
        return 'ADPKD'
    
    # Glomerulonephritis (various forms)
    gn_codes = [3001, 3004, 3005, 3006, 3007, 3008, 3009, 3018, 3031, 3034, 3048, 3052, 3054]
    if dgn in gn_codes:
        return 'Glomerulonephritis'
    
    # Legacy 4000-series codes (older data)
    if 4200 <= dgn < 4300:
        return 'Diabetes'
    elif 4100 <= dgn < 4200:
        return 'Hypertension'
    elif 4300 <= dgn < 4400:
        return 'Glomerulonephritis'
    elif 4500 <= dgn < 4600:
        return 'ADPKD'
    
    return 'Other'


def derive_functional_status(funcstat):
    """
    Categorize functional status using SRTR Karnofsky scale (2000-series).
    
    SRTR uses codes like 2010-2100 representing Karnofsky percentages:
    - 2100 = 100% (Normal, no complaints)
    - 2090 = 90% (Able to carry on normal activity; minor symptoms)
    - 2080 = 80% (Normal activity with effort; some symptoms)
    - 2070 = 70% (Cares for self; unable to carry on normal activity)
    - 2060 = 60% (Requires occasional assistance)
    - 2050 = 50% (Requires considerable assistance and frequent care)
    - 2040 = 40% (Disabled; requires special care)
    - 2030 = 30% (Severely disabled)
    - 2020 = 20% (Very sick; hospitalization necessary)
    - 2010 = 10% (Moribund)
    - 998 = Unknown
    """
    if pd.isna(funcstat):
        return 'Unknown'
    
    try:
        funcstat = int(funcstat)
    except (ValueError, TypeError):
        return 'Unknown'
    
    # Good function (Karnofsky 80-100%)
    if funcstat in [2080, 2090, 2100]:
        return 'Good'
    
    # Moderate limitation (Karnofsky 60-70%)
    elif funcstat in [2060, 2070]:
        return 'Moderate'
    
    # Frail (Karnofsky 10-50%)
    elif funcstat in [2010, 2020, 2030, 2040, 2050]:
        return 'Frail'
    
    # Unknown codes (998, 999, or legacy)
    elif funcstat in [998, 999]:
        return 'Unknown'
    
    # Legacy 1-10 scale
    elif funcstat in [1, 2, 10, 20, 30]:
        return 'Good'
    elif funcstat in [3, 40, 50]:
        return 'Moderate'
    elif funcstat in [4, 5, 60, 70, 80, 90, 100]:
        return 'Frail'
    
    return 'Unknown'


def derive_age_group(age):
    """Create age group categories."""
    if pd.isna(age):
        return 'Unknown'
    elif age < 35:
        return '18-34'
    elif age < 50:
        return '35-49'
    elif age < 65:
        return '50-64'
    else:
        return '65+'


def derive_features(df):
    """
    Derive all baseline predictor features.
    """
    df = df.copy()
    
    # Demographics
    df['age_group'] = df['CAN_AGE_AT_LISTING'].apply(derive_age_group)
    df['sex'] = df['CAN_GENDER'].map({'M': 'Male', 'F': 'Female'}).fillna('Unknown')
    
    # Clinical
    df['bmi_category'] = df['CAN_BMI'].apply(derive_bmi_category)
    df['esrd_cause'] = df['CAN_DGN'].apply(derive_esrd_cause)
    df['functional_status'] = df['CAN_FUNCTN_STAT'].apply(derive_functional_status)
    
    # Prior transplant
    df['prior_kidney_tx'] = df['CAN_PREV_KI'].apply(
        lambda x: 'Yes' if x == 'Y' or x == 1 else ('No' if x == 'N' or x == 0 else 'Unknown')
    )
    
    # Allocation
    df['blood_group'] = df['CAN_ABO'].apply(derive_blood_group)
    
    # Dialysis at listing (binary, if available)
    # Note: CAN_DIAL is mostly missing, using CAN_DIAL_DT as proxy
    if 'CAN_DIAL_DT' in df.columns:
        df['on_dialysis'] = df['CAN_DIAL_DT'].notna().map({True: 'Yes', False: 'No'})
    else:
        df['on_dialysis'] = 'Unknown'
    
    return df


def preprocess_cohort(df):
    """
    Full preprocessing pipeline: apply criteria, derive features.
    """
    # Apply cohort criteria
    df_filtered, cohort_flow = apply_cohort_criteria(df)
    
    # Derive features
    df_processed = derive_features(df_filtered)
    
    return df_processed, cohort_flow
