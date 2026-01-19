"""
SRTR Kidney Waitlist Risk Calculator - Streamlit App

Predicts competing risks at 1, 3, and 5 years:
- Probability of DDKT
- Probability of Death/Too Sick
- Probability of Still Waiting
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import plotly.graph_objects as go

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Kidney Waitlist Risk Calculator",
    page_icon="🫘",
    layout="wide"
)

# ============================================================
# LOAD MODEL COEFFICIENTS FROM CSV
# ============================================================
@st.cache_data
def load_model_coefficients():
    """Load Cox PH model coefficients from CSV summary files."""
    model_dir = Path("models")
    
    # Load DDKT model coefficients
    ddkt_df = pd.read_csv(model_dir / "cph_ddkt_summary.csv")
    ddkt_coefs = dict(zip(ddkt_df['covariate'], ddkt_df['coef']))
    
    # Load Death model coefficients
    death_df = pd.read_csv(model_dir / "cph_death_summary.csv")
    death_coefs = dict(zip(death_df['covariate'], death_df['coef']))
    
    return ddkt_coefs, death_coefs

def compute_hazard_ratio(coefs, encoded_values):
    """
    Compute hazard ratio from coefficients and encoded feature values.
    HR = exp(sum(coef_i * x_i))
    """
    log_hr = 0
    for feature, value in encoded_values.items():
        if feature in coefs:
            log_hr += coefs[feature] * value
    return np.exp(log_hr)

def calculate_patient_titer(baseline_cif, hr_ddkt, hr_death, max_months=60):
    """
    Calculate patient-specific TiTER (Time to Equivalent Risk) in months.
    
    Returns the month when P(Death/Removal) = P(DDKT), or None if no crossover.
    Also returns the patient-specific CIF curves for plotting.
    """
    # Create fine time grid (monthly for 60 months = 5 years)
    months = np.arange(1, max_months + 1)
    
    # Interpolate baseline CIF to monthly intervals
    # Using known points at 12, 36, 60 months (1, 3, 5 years)
    baseline_months = np.array([12, 36, 60])
    baseline_ddkt = np.array([baseline_cif[1]['ddkt'], baseline_cif[3]['ddkt'], baseline_cif[5]['ddkt']])
    baseline_death = np.array([baseline_cif[1]['death'], baseline_cif[3]['death'], baseline_cif[5]['death']])
    
    # Interpolate baseline values to monthly grid
    cif_ddkt_baseline = np.interp(months, baseline_months, baseline_ddkt)
    cif_death_baseline = np.interp(months, baseline_months, baseline_death)
    
    # Apply patient-specific hazard ratios
    cif_ddkt = 1 - (1 - cif_ddkt_baseline) ** hr_ddkt
    cif_death = 1 - (1 - cif_death_baseline) ** hr_death
    
    # Find crossover point where death risk equals DDKT probability
    diff = cif_death - cif_ddkt
    crossover_idx = np.where(np.diff(np.sign(diff)) != 0)[0]
    
    if len(crossover_idx) > 0:
        idx = crossover_idx[0]
        # Linear interpolation for exact month
        m1, m2 = months[idx], months[idx + 1]
        d1, d2 = diff[idx], diff[idx + 1]
        titer_months = m1 - d1 * (m2 - m1) / (d2 - d1)
        return titer_months, cif_ddkt, cif_death, months
    
    return None, cif_ddkt, cif_death, months

try:
    ddkt_coefs, death_coefs = load_model_coefficients()
    models_loaded = True
except FileNotFoundError:
    models_loaded = False
    st.error("Model coefficient files not found. Please ensure cph_ddkt_summary.csv and cph_death_summary.csv exist in models/ directory.")

# ============================================================
# SIDEBAR - Patient Input Form (Compact)
# ============================================================
with st.sidebar:
    st.markdown("### 🫘 Patient Profile")
    
    if models_loaded:
        # Demographics
        age_group = st.selectbox("Age", ['18-34', '35-49', '50-64', '65+'], index=2)
        sex = st.selectbox("Sex", ['Male', 'Female'], index=0)
        
        # Clinical
        esrd_cause = st.selectbox("ESRD Cause", ['Diabetes', 'Hypertension', 'Glomerulonephritis', 'ADPKD', 'Other'], index=0)
        bmi_category = st.selectbox("BMI", ['Normal', 'Overweight', 'Obese', 'Underweight'], index=1)
        functional_status = st.selectbox("Function", ['Good (80-100%)', 'Moderate (60-70%)', 'Frail (<60%)'], index=0)
        
        # Transplant
        blood_group = st.selectbox("Blood Group", ['O', 'B', 'A', 'AB'], index=0, help="O and B are harder to match")
        prior_kidney_tx = st.selectbox("Prior Tx", ['No', 'Yes'], index=0)
        
        st.markdown("---")
        calculate_clicked = st.button("🔮 Calculate", type="primary", use_container_width=True)
        
        st.caption("OPTN/SRTR Data | Research Only")


# ============================================================
# MAIN CONTENT AREA - Header
# ============================================================
st.title("🫘 Kidney Waitlist Risk Calculator")

st.markdown("""
**Competing risk prediction for adult kidney transplant candidates**

Estimates probabilities of DDKT, Death/Removal, and Still Waiting at 1, 3, and 5 years.
""")

st.divider()

if models_loaded:
    # ============================================================
    # CALCULATE PREDICTIONS (when button clicked)
    # ============================================================
    if calculate_clicked:
        
        # Encode inputs to match model training
        blood_group_encoded = 'Hard_to_match' if blood_group in ['O', 'B'] else 'Easier_to_match'
        
        func_map = {
            'Good (80-100%)': 'Good',
            'Moderate (60-70%)': 'Moderate', 
            'Frail (<60%)': 'Frail'
        }
        functional_status_encoded = func_map[functional_status]
        
        # Create input dataframe
        input_data = pd.DataFrame({
            'age_group': [age_group],
            'sex': [sex],
            'bmi_category': [bmi_category],
            'esrd_cause': [esrd_cause],
            'blood_group': [blood_group_encoded],
            'functional_status': [functional_status_encoded],
            'prior_kidney_tx': [prior_kidney_tx]
        })
        
        # Encode categoricals as numeric values for coefficient calculation
        # The Cox model used label encoding (alphabetical order = 0, 1, 2, ...)
        from sklearn.preprocessing import LabelEncoder
        
        all_cats = {
            'age_group': ['18-34', '35-49', '50-64', '65+'],
            'sex': ['Female', 'Male'],
            'bmi_category': ['Normal', 'Obese', 'Overweight', 'Underweight', 'Unknown'],
            'esrd_cause': ['ADPKD', 'Diabetes', 'Glomerulonephritis', 'Hypertension', 'Other'],
            'blood_group': ['Easier_to_match', 'Hard_to_match'],
            'functional_status': ['Frail', 'Good', 'Moderate', 'Unknown'],
            'prior_kidney_tx': ['No', 'Yes']
        }
        
        encoded_values = {}
        for col in ['age_group', 'sex', 'bmi_category', 'esrd_cause', 'blood_group', 'functional_status', 'prior_kidney_tx']:
            le = LabelEncoder()
            le.fit(all_cats[col])
            if col == 'blood_group':
                val = blood_group_encoded
            elif col == 'functional_status':
                val = functional_status_encoded
            elif col == 'age_group':
                val = age_group
            elif col == 'sex':
                val = sex
            elif col == 'bmi_category':
                val = bmi_category
            elif col == 'esrd_cause':
                val = esrd_cause
            else:
                val = prior_kidney_tx
            encoded_values[col] = le.transform([val])[0]
        
        # Compute patient-specific hazard ratios using coefficients
        hr_ddkt = compute_hazard_ratio(ddkt_coefs, encoded_values)
        hr_death = compute_hazard_ratio(death_coefs, encoded_values)
        
        # Baseline CIF values (from population averages)
        baseline_cif = {
            1: {'ddkt': 0.19, 'death': 0.047},
            3: {'ddkt': 0.40, 'death': 0.196},
            5: {'ddkt': 0.605, 'death': 0.378}
        }
        
        # Adjust for patient-specific hazard ratios
        # This is a simplified approximation
        results = {}
        for t in [1, 3, 5]:
            # Adjust using exponential approximation
            ddkt_prob = 1 - (1 - baseline_cif[t]['ddkt']) ** hr_ddkt
            death_prob = 1 - (1 - baseline_cif[t]['death']) ** hr_death
            
            # Ensure probabilities sum to ≤ 1
            total = ddkt_prob + death_prob
            if total > 0.98:
                scale = 0.98 / total
                ddkt_prob *= scale
                death_prob *= scale
            
            still_waiting = max(0, 1 - ddkt_prob - death_prob)
            
            results[t] = {
                'DDKT': ddkt_prob,
                'Death/Too Sick': death_prob,
                'Still Waiting': still_waiting
            }
        
        # Calculate patient-specific TiTER
        titer_months, cif_ddkt_curve, cif_death_curve, months_grid = calculate_patient_titer(
            baseline_cif, hr_ddkt, hr_death
        )
        
        # ============================================================
        # DISPLAY RESULTS - Two Column Layout
        # ============================================================
        
        # Create main layout: Charts (left) | Outcomes Summary (right)
        main_col, outcomes_col = st.columns([2, 1])
        
        with outcomes_col:
            # Right sidebar - Predicted Outcomes
            st.markdown("### 📊 Outcomes")
            
            # Create a clean display dataframe
            display_df = pd.DataFrame({
                '1 Year': [f"{results[1]['DDKT']*100:.1f}%", f"{results[1]['Death/Too Sick']*100:.1f}%", f"{results[1]['Still Waiting']*100:.1f}%"],
                '3 Years': [f"{results[3]['DDKT']*100:.1f}%", f"{results[3]['Death/Too Sick']*100:.1f}%", f"{results[3]['Still Waiting']*100:.1f}%"],
                '5 Years': [f"{results[5]['DDKT']*100:.1f}%", f"{results[5]['Death/Too Sick']*100:.1f}%", f"{results[5]['Still Waiting']*100:.1f}%"]
            }, index=['🟢 DDKT', '🔴 Death', '⚪ Wait'])
            
            st.table(display_df)
            
            # TiTER Summary in outcomes panel
            st.divider()
            st.markdown("### ⏱️ TiTER")
            if titer_months is not None:
                st.metric("Time to Equal Risk", f"{titer_months:.0f} months")
            elif cif_death_curve[-1] > cif_ddkt_curve[-1]:
                st.error("Death risk > DDKT")
            else:
                st.success("DDKT > Death risk")
        
        with main_col:
            # Left side - Charts and detailed TiTER info
            
            # TiTER Alert
            # ============================================================
            # TiTER DISPLAY
            # ============================================================
            st.subheader("⏱️ Time to Equivalent Risk (TiTER)")
            
            if titer_months is not None:
                titer_years = titer_months / 12
                st.warning(f"""
                ⚠️ **TiTER: {titer_months:.0f} months** ({titer_years:.1f} years)
                
                At this point, the cumulative risk of **death/removal equals the probability of receiving a DDKT**.
                This is a critical decision point for transplant planning.
                """)
            else:
                # Check if death risk is higher or DDKT is higher at 5 years
                if cif_death_curve[-1] > cif_ddkt_curve[-1]:
                    # Death/removal risk is always higher - unfavorable prognosis
                    st.error("""
                    ⚠️ **Death/removal risk exceeds DDKT probability throughout 5 years**
                    
                    For this patient, the risk of death/removal is higher than the probability of receiving a DDKT 
                    throughout the entire 5-year window. Consider discussing treatment options with the care team.
                    """)
                else:
                    # DDKT probability is always higher - favorable prognosis
                    st.success("""
                    ✅ **No TiTER within 5 years**
                    
                    For this patient, the probability of receiving a DDKT exceeds the death/removal risk 
                    throughout the 5-year window. This is a favorable prognosis for waitlist outcomes.
                    """)
            
            # TiTER Curves Plot
            fig_titer = go.Figure()
            
            fig_titer.add_trace(go.Scatter(
                x=months_grid,
                y=cif_ddkt_curve * 100,
                mode='lines',
                name='DDKT',
                line=dict(color='#2ecc71', width=3)
            ))
            
            fig_titer.add_trace(go.Scatter(
                x=months_grid,
                y=cif_death_curve * 100,
                mode='lines',
                name='Death/Removal',
                line=dict(color='#e74c3c', width=3)
            ))
            
            # Add TiTER marker if exists
            if titer_months is not None:
                titer_prob = np.interp(titer_months, months_grid, cif_ddkt_curve) * 100
                fig_titer.add_trace(go.Scatter(
                    x=[titer_months],
                    y=[titer_prob],
                    mode='markers+text',
                    name=f'TiTER ({titer_months:.0f} mo)',
                    marker=dict(size=15, color='#f39c12', symbol='diamond'),
                    text=[f'TiTER: {titer_months:.0f} mo'],
                    textposition='top center'
                ))
                
                # Add vertical line at TiTER
                fig_titer.add_vline(x=titer_months, line_dash="dash", line_color="#f39c12", opacity=0.7)
            
            fig_titer.update_layout(
                title='Cumulative Incidence Over Time',
                xaxis_title='Months on Waitlist',
                yaxis_title='Cumulative Incidence (%)',
                xaxis=dict(range=[0, 60], dtick=12),
                yaxis=dict(range=[0, 100]),
                legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5),
                height=350
            )
            
            st.plotly_chart(fig_titer, use_container_width=True)
        
        # Disclaimer at bottom
        st.divider()
        st.info("""
        **Disclaimer**: This calculator provides estimates based on population-level data from SRTR. 
        Individual outcomes may vary. Use in conjunction with clinical judgment.
        
        **Model Details**: Cause-specific Cox proportional hazards models trained on 183,200 adult 
        kidney-only candidates listed 2015-2019 with 5-year follow-up.
        """)
    
    else:
        # Show placeholder when no calculation has been performed
        st.markdown("""
        ### 👈 Enter Patient Information
        
        Use the sidebar on the left to enter patient characteristics, then click **Calculate Risk** to see predictions.
        
        ---
        
        #### What This Calculator Provides:
        
        | Outcome | Description |
        |---------|-------------|
        | 🟢 **DDKT** | Probability of receiving a deceased donor kidney transplant |
        | 🔴 **Death/Removal** | Probability of death or being removed from waitlist |
        | ⚪ **Still Waiting** | Probability of remaining on the waitlist |
        | ⏱️ **TiTER** | Time to Equivalent Risk (when death risk = DDKT probability) |
        
        ---
        
        *Based on Cox proportional hazards models trained on 183,200 adult kidney-only candidates (2015-2019).*
        """)

