# SRTR Kidney Waitlist Competing Risk Calculator

## Project Overview
This project builds a **clinically defensible machine learning / statistical risk calculator** for adult kidney transplant candidates using **SRTR Standard Analysis Files (SAF)**.

Primary objective:
Estimate **competing risks on the kidney waitlist** at the time of listing:

1. **Deceased donor kidney transplant (DDKT)**
2. **Death or removal due to clinical deterioration**
3. **Still waiting**

The model uses **proper survival analysis** (not classification) and produces **absolute cumulative incidence** suitable for a clinical calculator.

---

## Data Source

- SRTR SAF
- File used (current phase): **CAND_KIPA**
- Data dictionary: https://www.srtr.org/requesting-srtr-data/saf-data-dictionary/

---

## Cohort Definition

### Inclusion
- Kidney listings only: `WL_ORG == 'KI'`
- Listing date ≥ 2015-01-01
- Adult candidates only:
  - Keep AGE9A in: `18-34`, `35-49`, `50-64`, `65+`

### Exclusion
- Multi-organ listings

### Follow-up restriction
To ensure **all patients have opportunity for 5-year follow-up**:

1. Compute:
   ```
   data_max_dt = max(all event dates)
   listing_cutoff = data_max_dt - 5 years
   ```
2. Keep only:
   ```
   CAN_LISTING_DT <= listing_cutoff
   ```

Administrative censoring:
- `t0 + 5 years`

---

## Time Scale

- Time zero: `CAN_LISTING_DT`
- Time unit: **days**

---

## Competing Risks Outcome Definition

Single event variable:

| Code | Meaning |
|------|---------|
| 0 | Censored |
| 1 | Deceased donor kidney transplant |
| 2 | Death or removal for being too sick |

### Event 1 (DDKT)
Trigger if **earliest event** is:

- `REC_TX_DT` exists AND `DON_TY == 'C'`
- OR `CAN_REM_CD` in `{4, 14}`

### Event 2 (Death / too sick)
Trigger if **earliest event** is:

- `CAN_REM_CD` in `{8, 13}`
- OR death occurs

Death date = earliest of:
- `CAN_DEATH_DT`
- `PERS_OPTN_DEATH_DT`
- `PERS_RESTRICT_DEATH_DT`
- `PERS_SSA_DEATH_DT`

### Censoring

- Living donor transplant:
  - `DON_TY == 'L'` OR `CAN_REM_CD == 15`
  - Censor at transplant / removal date

- Other removal reasons → censor
- Still waiting at 5 years → administrative censor

### Date precedence

- **Earliest date always wins**
- Later events ignored

---

## Baseline Predictors

All variables are known **at listing only**.

### Demographics
- Age group (`AGE9A`)
- Sex
- Race/ethnicity (grouped)

### Clinical
- BMI category
  - <18.5
  - 18.5–24.9
  - 25–29.9
  - ≥30

- Dialysis
  - Status (yes/no)
  - Duration (years)

- Prior kidney transplant
  - `CAN_PREV_KI`

### ESRD Cause (Primary Driver)
Using `DGN` mapped into:

- Diabetes
- Hypertension
- ADPKD
- Glomerulonephritis
- Other

### Immunologic
- cPRA
  - Primary: `CAN_INIT_SRTR_PEAK_PRA`
  - Fallback: `CAN_INIT_CUR_PRA`
  - Modeled continuous with splines

### Allocation
- Blood group
  - Group 1: O + B
  - Group 2: A + AB

- OPTN Region

### Functional status
- Derived from `FUNCSTAT`

Collapsed into:
- Good function
- Moderate limitation
- Frail
- Unknown

---

## Modeling Framework

Primary model:

- **Fine–Gray subdistribution hazards model**

Why:
- Correct handling of competing risks
- Produces absolute cumulative incidence
- Suitable for clinical calculator

Planned extensions:
- Cause-specific Cox
- Random Survival Forest (competing risks)
- Gradient boosted survival models

---

## Model Evaluation

Time-dependent metrics only:

- Time-dependent C-index
- Cause-specific AUC
- Brier score

Calibration (mandatory):

- 1-year
- 3-year
- 5-year

Using:
- Calibration curves
- Observed vs predicted CIF

---

## Calculator Output

For each candidate at listing:

At 1, 3, and 5 years:

- Probability of DDKT
- Probability of death / too sick
- Probability of still waiting

Example:

```
At 3 years:
DDKT: 42%
Death/removal: 18%
Still waiting: 40%
```

---

## Missing Data

Training:
- **Multiple imputation (MICE)**

Deployment:
- Frozen medians/modes
- Deterministic imputation

---

## Project Structure (Suggested)

```
project/
├── data/
│   ├── raw/
│   ├── processed/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_modeling.ipynb
├── src/
│   ├── preprocessing.py
│   ├── outcomes.py
│   ├── modeling.py
│   ├── evaluation.py
├── models/
├── results/
├── README.md
```

---

## Guardrails

- No post-listing variables
- No post-transplant info
- No leakage
- No binary ML framing
- Interpretability first

---

## Future Work

- SHAP explanations
- Web calculator
- Center-level effects
- Time-varying models
- External validation

---

## Author

Physician-led modeling
Statistically rigorous
Clinically defensible
Publication-ready

---

## License

Internal research use

