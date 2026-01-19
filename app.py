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
# LOAD MODELS
# ============================================================
@st.cache_resource
def load_models():
    model_dir = Path("models")
    with open(model_dir / "cph_ddkt.pkl", 'rb') as f:
        cph_ddkt = pickle.load(f)
    with open(model_dir / "cph_death.pkl", 'rb') as f:
        cph_death = pickle.load(f)
    return cph_ddkt, cph_death

try:
    cph_ddkt, cph_death = load_models()
    models_loaded = True
except FileNotFoundError:
    models_loaded = False
    st.error("Models not found. Please run 03_modeling.py first.")

# ============================================================
# HEADER
# ============================================================
st.title("🫘 Kidney Waitlist Risk Calculator")
st.markdown("""
**Competing risk prediction for adult kidney transplant candidates**

This calculator estimates the probability of different outcomes while on the kidney transplant waitlist:
- **Deceased Donor Kidney Transplant (DDKT)**
- **Death or Removal (Too Sick)**
- **Still Waiting**
""")

st.divider()

if models_loaded:
    # ============================================================
    # INPUT FORM
    # ============================================================
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📋 Patient Characteristics")
        
        age_group = st.selectbox(
            "Age Group",
            options=['18-34', '35-49', '50-64', '65+'],
            index=2
        )
        
        sex = st.selectbox(
            "Sex",
            options=['Male', 'Female'],
            index=0
        )
        
        bmi_category = st.selectbox(
            "BMI Category",
            options=['Normal', 'Overweight', 'Obese', 'Underweight'],
            index=1
        )
        
        esrd_cause = st.selectbox(
            "ESRD Cause",
            options=['Diabetes', 'Hypertension', 'Glomerulonephritis', 'ADPKD', 'Other'],
            index=0
        )
    
    with col2:
        st.subheader("🏥 Clinical Factors")
        
        blood_group = st.selectbox(
            "Blood Group",
            options=['O', 'B', 'A', 'AB'],
            index=0,
            help="O and B are harder to match"
        )
        
        functional_status = st.selectbox(
            "Functional Status (Karnofsky)",
            options=['Good (80-100%)', 'Moderate (60-70%)', 'Frail (<60%)'],
            index=0
        )
        
        prior_kidney_tx = st.selectbox(
            "Prior Kidney Transplant",
            options=['No', 'Yes'],
            index=0
        )

    st.divider()
    
    # ============================================================
    # CALCULATE PREDICTIONS
    # ============================================================
    if st.button("Calculate Risk", type="primary", use_container_width=True):
        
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
        
        # Encode categoricals as the model expects
        from sklearn.preprocessing import LabelEncoder
        input_encoded = input_data.copy()
        for col in input_encoded.columns:
            le = LabelEncoder()
            # Fit on same categories used in training
            all_cats = {
                'age_group': ['18-34', '35-49', '50-64', '65+'],
                'sex': ['Female', 'Male'],
                'bmi_category': ['Normal', 'Obese', 'Overweight', 'Underweight', 'Unknown'],
                'esrd_cause': ['ADPKD', 'Diabetes', 'Glomerulonephritis', 'Hypertension', 'Other'],
                'blood_group': ['Easier_to_match', 'Hard_to_match'],
                'functional_status': ['Frail', 'Good', 'Moderate', 'Unknown'],
                'prior_kidney_tx': ['No', 'Yes']
            }
            le.fit(all_cats[col])
            input_encoded[col] = le.transform(input_encoded[col])
        
        # Get baseline survival and hazard ratios
        # Using simplified prediction based on partial hazards
        hr_ddkt = np.exp(cph_ddkt.predict_partial_hazard(input_encoded).values[0])
        hr_death = np.exp(cph_death.predict_partial_hazard(input_encoded).values[0])
        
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
        
        # ============================================================
        # DISPLAY RESULTS
        # ============================================================
        st.subheader("📊 Predicted Outcomes")
        
        # Create results table
        result_df = pd.DataFrame(results).T
        result_df.index.name = 'Years'
        result_df = result_df * 100  # Convert to percentages
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("At 1 Year", " ")
            st.write(f"🟢 DDKT: **{results[1]['DDKT']*100:.1f}%**")
            st.write(f"🔴 Death/Removed: **{results[1]['Death/Too Sick']*100:.1f}%**")
            st.write(f"⚪ Still Waiting: **{results[1]['Still Waiting']*100:.1f}%**")
        
        with col2:
            st.metric("At 3 Years", " ")
            st.write(f"🟢 DDKT: **{results[3]['DDKT']*100:.1f}%**")
            st.write(f"🔴 Death/Removed: **{results[3]['Death/Too Sick']*100:.1f}%**")
            st.write(f"⚪ Still Waiting: **{results[3]['Still Waiting']*100:.1f}%**")
        
        with col3:
            st.metric("At 5 Years", " ")
            st.write(f"🟢 DDKT: **{results[5]['DDKT']*100:.1f}%**")
            st.write(f"🔴 Death/Removed: **{results[5]['Death/Too Sick']*100:.1f}%**")
            st.write(f"⚪ Still Waiting: **{results[5]['Still Waiting']*100:.1f}%**")
        
        st.divider()
        
        # Create stacked bar chart
        fig = go.Figure()
        
        times = [1, 3, 5]
        ddkt_vals = [results[t]['DDKT']*100 for t in times]
        death_vals = [results[t]['Death/Too Sick']*100 for t in times]
        waiting_vals = [results[t]['Still Waiting']*100 for t in times]
        
        fig.add_trace(go.Bar(
            name='DDKT',
            x=['1 Year', '3 Years', '5 Years'],
            y=ddkt_vals,
            marker_color='#2ecc71',
            text=[f'{v:.1f}%' for v in ddkt_vals],
            textposition='inside'
        ))
        
        fig.add_trace(go.Bar(
            name='Death/Too Sick',
            x=['1 Year', '3 Years', '5 Years'],
            y=death_vals,
            marker_color='#e74c3c',
            text=[f'{v:.1f}%' for v in death_vals],
            textposition='inside'
        ))
        
        fig.add_trace(go.Bar(
            name='Still Waiting',
            x=['1 Year', '3 Years', '5 Years'],
            y=waiting_vals,
            marker_color='#95a5a6',
            text=[f'{v:.1f}%' for v in waiting_vals],
            textposition='inside'
        ))
        
        fig.update_layout(
            barmode='stack',
            title='Predicted Outcomes Over Time',
            yaxis_title='Probability (%)',
            yaxis=dict(range=[0, 100]),
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5),
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Disclaimer
        st.info("""
        **Disclaimer**: This calculator provides estimates based on population-level data from SRTR. 
        Individual outcomes may vary. Use in conjunction with clinical judgment.
        
        **Model Details**: Cause-specific Cox proportional hazards models trained on 183,200 adult 
        kidney-only candidates listed 2015-2019 with 5-year follow-up.
        """)

# ============================================================
# FOOTER
# ============================================================
st.divider()
st.caption("Built with SRTR SAF data | For research purposes only")
