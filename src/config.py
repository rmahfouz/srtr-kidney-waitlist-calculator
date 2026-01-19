"""
Configuration file for SRTR Kidney Waitlist Risk Calculator.
Contains data paths, cohort criteria, and variable mappings.
"""
from pathlib import Path
from datetime import datetime

# ====================
# DATA PATHS
# ====================
DATA_DIR = Path(r"C:\Users\rtp1\Downloads\Compressed\SRTR")
CAND_KIPA_PATH = DATA_DIR / "cand_kipa.sas7bdat"

PROJECT_DIR = Path(r"c:\Users\rtp1\Programming projects\ai\SRTR Machine learning")
PROCESSED_DATA_DIR = PROJECT_DIR / "data" / "processed"

# ====================
# COHORT CRITERIA
# ====================
# Minimum listing date for inclusion
MIN_LISTING_DATE = datetime(2015, 1, 1)

# Adult age groups to include
ADULT_AGE_GROUPS = ['18-34', '35-49', '50-64', '65+']

# Organ filter (kidney only)
ORGAN_FILTER = 'KI'

# Follow-up duration in years for administrative censoring
FOLLOWUP_YEARS = 5

# ====================
# OUTCOME CODES
# ====================
# Removal codes for DDKT events
DDKT_REMOVAL_CODES = [4, 14]  # Deceased donor transplant, Deceased donor tx (patient died)

# Removal codes for "too sick" / death
DEATH_REMOVAL_CODES = [8, 13]  # Died, Too sick to transplant

# Living donor transplant (censoring)
LDKT_REMOVAL_CODES = [15]  # Living donor transplant

# ====================
# VARIABLE MAPPINGS
# ====================
# ESRD Cause groupings from DGN codes
# Reference: SRTR Data Dictionary
ESRD_CAUSE_MAPPING = {
    # Diabetes
    'DIABETES': [250, 4200, 4201, 4202, 4203, 4204],
    # Hypertension
    'HYPERTENSION': [4100, 4101, 4102, 4103, 4104],
    # ADPKD
    'ADPKD': [4500, 4501],
    # Glomerulonephritis
    'GLOMERULONEPHRITIS': [4300, 4301, 4302, 4303, 4304, 4305, 4306, 4307, 4308, 4309, 4310],
}

# Blood group allocation groups
BLOOD_GROUP_MAPPING = {
    'HARD_TO_MATCH': ['O', 'B'],   # Group 1: harder allocation
    'EASIER_TO_MATCH': ['A', 'AB'] # Group 2: easier allocation
}

# BMI Categories
BMI_CATEGORIES = {
    'UNDERWEIGHT': (0, 18.5),
    'NORMAL': (18.5, 25),
    'OVERWEIGHT': (25, 30),
    'OBESE': (30, float('inf'))
}

# Functional Status Groupings (from FUNCSTAT codes)
FUNCSTAT_MAPPING = {
    'GOOD': [1, 2],           # No limitation / Some limitation
    'MODERATE': [3],          # Moderate limitation  
    'FRAIL': [4, 5],          # Severe limitation / In bed >50%
    'UNKNOWN': [996, 998]     # Not applicable / Unknown
}

# ====================
# KEY VARIABLES
# ====================
# Variables to load from CAND_KIPA
REQUIRED_VARIABLES = [
    # Identifiers
    'PX_ID', 'PERS_ID',
    
    # Listing info
    'CAN_LISTING_DT', 'WL_ORG', 'CAN_LISTING_CTR_CD',
    
    # Demographics
    'CAN_AGE_AT_LISTING', 'CAN_GENDER', 'CAN_RACE', 'CAN_ETHNICITY_SRTR',
    
    # Clinical
    'CAN_BMI', 'CAN_DIAL', 'CAN_DIAB_TY', 'CAN_DGN', 'CAN_DGN2',
    
    # Immunologic
    'CAN_INIT_SRTR_PEAK_PRA', 'CAN_INIT_CUR_PRA',
    
    # Allocation
    'CAN_ABO', 'CAN_LISTING_OPO_CD',
    
    # Prior transplant
    'CAN_PREV_KI', 'CAN_PREV_TX',
    
    # Functional status
    'CAN_FUNCTN_STAT',
    
    # Removal/outcomes
    'CAN_REM_CD', 'CAN_REM_DT',
    
    # Death dates
    'CAN_DEATH_DT', 'PERS_OPTN_DEATH_DT', 'PERS_RESTRICT_DEATH_DT', 'PERS_SSA_DEATH_DT',
    
    # Transplant info
    'REC_TX_DT', 'DON_TY',
    
    # Age group
    'CAN_AGE_IN_MONTHS_AT_LISTING',
]
