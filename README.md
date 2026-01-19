# SRTR Kidney Waitlist Risk Calculator

A competing risk calculator for adult kidney transplant candidates using SRTR SAF data.

## Features

- **Competing Risk Models**: Predicts DDKT, Death/Removal, and Still Waiting probabilities
- **TiTER Analysis**: Time to Equivalent Risk for high-risk subgroups
- **ML Models**: Random Survival Forest with improved discrimination
- **Interactive Calculator**: Streamlit web app

## Key Results

### TiTER by Subgroup

| Subgroup | N | TiTER | 5y DDKT | 5y Death |
|----------|--:|-------|--------:|--------:|
| Overall | 182,912 | N/A | 60.5% | 37.8% |
| Age 65+ & Diabetic | 16,053 | **3.4 years** | 55.7% | 63.5% |
| Age 65+ & Frail | 2,764 | 4.9 years | 72.2% | 72.5% |

### Model Performance (C-index)

| Model | Cox PH | Random Survival Forest |
|-------|--------|------------------------|
| DDKT | 0.567 | 0.595 |
| Death | 0.637 | 0.669 |

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Run EDA
python 01_eda.py

# Run preprocessing
python 02_preprocessing.py

# Train models
python 03_modeling.py

# TiTER analysis
python 04_titer_ml_models.py
python 04b_titer_subgroups.py

# Launch calculator app
streamlit run app.py
```

## Project Structure

```
├── src/
│   ├── config.py          # Data paths, variable mappings
│   ├── preprocessing.py   # Cohort filtering, feature derivation
│   └── outcomes.py        # Competing risk outcome logic
├── 01_eda.py              # Exploratory data analysis
├── 02_preprocessing.py    # Full preprocessing pipeline
├── 03_modeling.py         # Cox PH model training
├── 04_titer_ml_models.py  # TiTER + Random Survival Forest
├── 04b_titer_subgroups.py # Subgroup TiTER analysis
├── app.py                 # Streamlit calculator
├── data/
│   └── processed/         # Analysis-ready datasets
├── models/                # Trained models (.pkl)
└── results/               # Plots and outputs
```

## Data

Uses SRTR Standard Analysis Files (CAND_KIPA). Data not included due to PHI restrictions.

## Cohort

- **N = 183,200** adult kidney-only candidates
- Listed 2015-2019 with 5-year follow-up
- Outcomes: DDKT 41.4%, Death/Removal 17.6%, Censored 41.1%

## License

Research use only.
