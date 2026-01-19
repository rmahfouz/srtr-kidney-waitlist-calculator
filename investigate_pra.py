"""Search for alternative PRA/cPRA variables in CAND_KIPA"""
import pandas as pd
import pyreadstat
from datetime import datetime

print('Loading data (metadata only for speed)...')
_, meta = pyreadstat.read_sas7bdat(
    r'C:\Users\rtp1\Downloads\Compressed\SRTR\cand_kipa.sas7bdat',
    metadataonly=True
)

# Search for PRA-related columns
print('\n=== PRA/CPRA RELATED COLUMNS ===')
pra_cols = [col for col in meta.column_names if 'PRA' in col.upper() or 'CPRA' in col.upper()]
print(f'Found {len(pra_cols)} PRA-related columns:')
for col in sorted(pra_cols):
    print(f'  - {col}')

# Now load just those columns plus listing date to check availability
print('\nLoading PRA columns to check 2015+ availability...')
df, _ = pyreadstat.read_sas7bdat(
    r'C:\Users\rtp1\Downloads\Compressed\SRTR\cand_kipa.sas7bdat',
    usecols=['CAN_LISTING_DT', 'WL_ORG', 'CAN_AGE_AT_LISTING'] + pra_cols
)
df['CAN_LISTING_DT'] = pd.to_datetime(df['CAN_LISTING_DT'], errors='coerce')

# Filter to 2015+ kidney adults
df_2015 = df[(df['WL_ORG'] == 'KI') & 
             (df['CAN_LISTING_DT'] >= datetime(2015,1,1)) & 
             (df['CAN_AGE_AT_LISTING'] >= 18)]

print(f'\n=== PRA VARIABLE AVAILABILITY IN 2015+ COHORT (n={len(df_2015):,}) ===')
for col in sorted(pra_cols):
    n_valid = df_2015[col].notna().sum()
    pct_valid = 100 * n_valid / len(df_2015)
    if pct_valid > 0.1:  # Only show if >0.1% available
        print(f'  {col}: {n_valid:,} ({pct_valid:.1f}%) available')
        # Show sample
        sample = df_2015[df_2015[col].notna()][col].head(5)
        print(f'    Sample: {sample.values}')
    else:
        print(f'  {col}: {pct_valid:.1f}% available (effectively empty)')
