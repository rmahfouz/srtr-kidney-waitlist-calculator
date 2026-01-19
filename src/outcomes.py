"""
outcomes.py - Competing risk outcome derivation for SRTR Kidney Waitlist Calculator

Derives the competing risk event variable:
    0 = Censored (LDKT, other removal, admin censor at 5 years)
    1 = Deceased donor kidney transplant (DDKT)
    2 = Death or removal due to clinical deterioration
"""

import pandas as pd
import numpy as np
from datetime import timedelta

# Outcome codes from readme spec
DDKT_REMOVAL_CODES = [4, 14]      # Deceased donor transplant
DEATH_REMOVAL_CODES = [8, 13]    # Died, Too sick to transplant
LDKT_REMOVAL_CODES = [15]        # Living donor transplant

FOLLOWUP_DAYS = 5 * 365  # 5 years in days


def get_earliest_death_date(row):
    """
    Get earliest death date from multiple sources.
    Returns None if no death date found.
    """
    death_cols = ['CAN_DEATH_DT', 'PERS_OPTN_DEATH_DT', 'PERS_RESTRICT_DEATH_DT', 'PERS_SSA_DEATH_DT']
    dates = []
    for col in death_cols:
        if col in row.index and pd.notna(row[col]):
            dates.append(row[col])
    return min(dates) if dates else None


def derive_competing_risk_outcome(df, max_followup_days=FOLLOWUP_DAYS):
    """
    Derive competing risk outcome variable and time-to-event.
    
    Parameters
    ----------
    df : pd.DataFrame
        Must contain: CAN_LISTING_DT, CAN_REM_CD, CAN_REM_DT, REC_TX_DT, DON_TY,
                      CAN_DEATH_DT, PERS_OPTN_DEATH_DT, PERS_RESTRICT_DEATH_DT, PERS_SSA_DEATH_DT
    max_followup_days : int
        Maximum follow-up in days (default 5 years = 1825 days)
    
    Returns
    -------
    pd.DataFrame with added columns:
        - event: 0=censored, 1=DDKT, 2=Death/too sick
        - time_days: time from listing to event/censoring in days
        - event_date: date of event/censoring
        - event_type: descriptive label
    """
    df = df.copy()
    
    # Ensure date columns are datetime
    date_cols = ['CAN_LISTING_DT', 'CAN_REM_DT', 'REC_TX_DT', 
                 'CAN_DEATH_DT', 'PERS_OPTN_DEATH_DT', 'PERS_RESTRICT_DEATH_DT', 'PERS_SSA_DEATH_DT']
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')
    
    # Initialize output columns
    df['event'] = 0  # Default: censored
    df['time_days'] = np.nan
    df['event_date'] = pd.NaT
    df['event_type'] = 'unknown'
    
    # Calculate earliest death date for each row
    df['_death_date'] = df.apply(get_earliest_death_date, axis=1)
    df['_death_date'] = pd.to_datetime(df['_death_date'], errors='coerce')
    
    for idx in df.index:
        row = df.loc[idx]
        listing_dt = row['CAN_LISTING_DT']
        
        if pd.isna(listing_dt):
            df.loc[idx, 'event_type'] = 'missing_listing_date'
            continue
        
        # Administrative censoring date (5 years from listing)
        admin_censor_dt = listing_dt + timedelta(days=max_followup_days)
        
        # Collect all potential event dates and types
        candidates = []
        
        # Check for DDKT (deceased donor transplant)
        # Option 1: REC_TX_DT exists with DON_TY == 'C' (cadaveric)
        if pd.notna(row.get('REC_TX_DT')) and row.get('DON_TY') == 'C':
            candidates.append(('ddkt', row['REC_TX_DT']))
        
        # Option 2: Removal code indicates DDKT
        if row.get('CAN_REM_CD') in DDKT_REMOVAL_CODES and pd.notna(row.get('CAN_REM_DT')):
            candidates.append(('ddkt', row['CAN_REM_DT']))
        
        # Check for death or too sick
        # Option 1: Removal code indicates death/too sick
        if row.get('CAN_REM_CD') in DEATH_REMOVAL_CODES and pd.notna(row.get('CAN_REM_DT')):
            candidates.append(('death', row['CAN_REM_DT']))
        
        # Option 2: Death date found from any source
        if pd.notna(row.get('_death_date')):
            candidates.append(('death', row['_death_date']))
        
        # Check for LDKT (living donor - censoring event)
        if row.get('DON_TY') == 'L' and pd.notna(row.get('REC_TX_DT')):
            candidates.append(('ldkt', row['REC_TX_DT']))
        if row.get('CAN_REM_CD') in LDKT_REMOVAL_CODES and pd.notna(row.get('CAN_REM_DT')):
            candidates.append(('ldkt', row['CAN_REM_DT']))
        
        # Check for other removal (censoring)
        if pd.notna(row.get('CAN_REM_DT')) and row.get('CAN_REM_CD') not in (DDKT_REMOVAL_CODES + DEATH_REMOVAL_CODES + LDKT_REMOVAL_CODES):
            candidates.append(('other_removal', row['CAN_REM_DT']))
        
        # Find earliest event
        if candidates:
            # Sort by date, take earliest
            candidates.sort(key=lambda x: x[1])
            event_type, event_date = candidates[0]
            
            # Apply admin censoring if event is beyond 5 years
            if event_date > admin_censor_dt:
                event_type = 'admin_censor'
                event_date = admin_censor_dt
        else:
            # No event found - still waiting, censor at admin date
            event_type = 'admin_censor'
            event_date = admin_censor_dt
        
        # Map event type to numeric outcome
        if event_type == 'ddkt':
            df.loc[idx, 'event'] = 1
        elif event_type == 'death':
            df.loc[idx, 'event'] = 2
        else:
            df.loc[idx, 'event'] = 0  # Censored (LDKT, other removal, admin censor)
        
        df.loc[idx, 'event_date'] = event_date
        df.loc[idx, 'event_type'] = event_type
        df.loc[idx, 'time_days'] = (event_date - listing_dt).days
    
    # Clean up temp column
    df.drop(columns=['_death_date'], inplace=True)
    
    # Ensure time is positive
    df.loc[df['time_days'] < 0, 'time_days'] = 0
    df.loc[df['time_days'] < 0, 'event'] = 0  # Treat negative time as censored at 0
    
    return df


def summarize_outcomes(df):
    """Print summary of outcome distribution."""
    print("\n=== OUTCOME SUMMARY ===")
    print(f"Total N: {len(df):,}")
    
    event_counts = df['event'].value_counts().sort_index()
    event_labels = {0: 'Censored', 1: 'DDKT', 2: 'Death/too sick'}
    
    for event_code, count in event_counts.items():
        label = event_labels.get(event_code, f'Unknown ({event_code})')
        pct = 100 * count / len(df)
        print(f"  {label}: {count:,} ({pct:.1f}%)")
    
    print("\nEvent type breakdown:")
    type_counts = df['event_type'].value_counts()
    for etype, count in type_counts.items():
        pct = 100 * count / len(df)
        print(f"  {etype}: {count:,} ({pct:.1f}%)")
    
    print(f"\nTime to event (days):")
    print(f"  Mean: {df['time_days'].mean():.0f}")
    print(f"  Median: {df['time_days'].median():.0f}")
    print(f"  Range: {df['time_days'].min():.0f} - {df['time_days'].max():.0f}")
