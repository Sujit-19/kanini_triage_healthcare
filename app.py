import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
from io import StringIO
import pypdf

def parse_ehr_file(uploaded_file):
    """Simple parser to extract patient details from text/pdf"""
    content = ""
    try:
        if uploaded_file.type == "application/pdf":
            reader = pypdf.PdfReader(uploaded_file)
            for page in reader.pages:
                content += page.extract_text() + "\n"
        else: # text file
            stringio = StringIO(uploaded_file.getvalue().decode("utf-8"))
            content = stringio.read()
            
        # Extract Data using Regex
        data = {}
        
        # Age
        age_match = re.search(r"Age:\s*(\d+)", content, re.IGNORECASE)
        if age_match: data["Age"] = int(age_match.group(1))
        
        # Gender
        if re.search(r"Gender:\s*Male", content, re.IGNORECASE): data["Gender"] = "Male"
        elif re.search(r"Gender:\s*Female", content, re.IGNORECASE): data["Gender"] = "Female"
        
        # Vitals
        bp_match = re.search(r"BP_Systolic:\s*(\d+)", content, re.IGNORECASE)
        if bp_match: data["BP"] = int(bp_match.group(1))
        
        hr_match = re.search(r"Heart_Rate:\s*(\d+)", content, re.IGNORECASE)
        if hr_match: data["HR"] = int(hr_match.group(1))
        
        temp_match = re.search(r"Temperature:\s*([\d\.]+)", content, re.IGNORECASE)
        if temp_match: data["Temp"] = float(temp_match.group(1))
        
        # Symptoms (Keywords)
        found_symptoms = []
        possible_symptoms = ["Chest Pain", "Fever", "Headache", "Cough", "Breathing Difficulty", "Dizziness", "Abdominal Pain", "Vomiting", "Confusion", "Rash"]
        for s in possible_symptoms:
            if re.search(rf"\b{s}\b", content, re.IGNORECASE):
                found_symptoms.append(s)
        if found_symptoms: data["Symptoms"] = found_symptoms
        
        # Conditions
        found_conditions = []
        possible_conditions = ["Diabetes", "Hypertension", "Asthma", "Heart Disease", "Kidney Disease", "Liver Disease", "COPD"]
        for c in possible_conditions:
             if re.search(rf"\b{c}\b", content, re.IGNORECASE):
                found_conditions.append(c)
        if found_conditions: data["Conditions"] = found_conditions
        
        return data, content
        
    except Exception as e:
        return None, str(e)

# Layout Config
st.set_page_config(
    page_title="AI Smart Patient Triage",
    page_icon="🏥",
    layout="wide"
)

# =========================
# 1. LOAD ARTIFACTS
# =========================
@st.cache_resource
def load_artifacts():
    try:
        models = {
            "risk_model": joblib.load("triage_model.pkl"),
            "dept_model": joblib.load("department_model.pkl"),
            "le_gender": joblib.load("le_gender.pkl"),
            "le_risk": joblib.load("le_target.pkl"),
            "le_dept": joblib.load("le_dept.pkl"),
            "feature_columns": joblib.load("feature_columns.pkl"),
            "stats": joblib.load("model_stats.pkl")
        }
        return models
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None

artifacts = load_artifacts()

import sqlite3
from datetime import datetime

# =========================
# 1.5 DATABASE SETUP
# =========================
def init_db():
    conn = sqlite3.connect('patients.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT,
            timestamp TEXT,
            age INTEGER,
            gender TEXT,
            risk_level TEXT,
            risk_score INTEGER,
            department TEXT,
            vitals TEXT,
            symptoms TEXT,
            conditions TEXT,
            status TEXT DEFAULT 'Active'
        )
    ''')
    conn.commit()
    conn.close()

# Initialize DB on load
init_db()

if 'patient_queue' not in st.session_state:
    st.session_state['patient_queue'] = []

# =========================
# 2. HEADER & SIDEBAR
# =========================
# --- Sidebar: EHR Upload ---
with st.sidebar:
    st.header("📂 Intake Operations")
    st.info("Upload standard EHR/EMR files to auto-fill patient data.")
    uploaded_file = st.file_uploader("Upload Patient Record (TXT/PDF)", type=['txt', 'pdf'])
    
    extracted_data = {}
    if uploaded_file is not None:
        extracted_data, raw_text = parse_ehr_file(uploaded_file)
        if extracted_data:
            st.success("✅ Data Extracted!")
            with st.expander("View Raw Content"):
                st.text(raw_text)
        elif raw_text: # Error message
            st.error(f"Error: {raw_text}")

st.title("🏥 AI Smart Patient Triage System")
st.markdown("### Intelligent Triage & Department Recommendation")

tab1, tab2, tab3, tab4 = st.tabs([
    "🩺 Patient Triage",
    "📊 Analytics Dashboard",
    "🔬 Simulation (Beta)",
    "📋 Nurse Station (Queue)"
])

# =========================
# 3. TRIAGE FORM (Tab 1)
# =========================
with tab1:
    st.header("Patient Assessment")

    # Determine Defaults (Manual or Extracted)
    default_age = extracted_data.get("Age", 45)
    default_gender_idx = 0 
    if extracted_data.get("Gender", "Male") == "Female": default_gender_idx = 1
    
    default_bp = extracted_data.get("BP", 120)
    default_hr = extracted_data.get("HR", 80)
    default_temp = extracted_data.get("Temp", 98.6)
    
    # Symptoms & Conditions Defaults
    # Filter against known options to avoid errors
    symptom_options = ["Chest Pain", "Fever", "Headache", "Cough", "Breathing Difficulty", "Dizziness", "Abdominal Pain", "Vomiting", "Confusion", "Rash"]
    valid_symptoms = [s for s in extracted_data.get("Symptoms", []) if s in symptom_options]
    
    condition_options = ["Diabetes", "Hypertension", "Asthma", "Heart Disease", "Kidney Disease", "Liver Disease", "COPD"]
    valid_conditions = [c for c in extracted_data.get("Conditions", []) if c in condition_options]

    col1, col2 = st.columns(2)

    with col1:
        patient_id = st.text_input("Patient ID", "P-1001")
        age = st.slider("Age", 1, 100, default_age)
        gender = st.selectbox("Gender", ["Male", "Female"], index=default_gender_idx)

        symptom_list = st.multiselect("Symptoms", symptom_options, default=valid_symptoms)

    with col2:
        bp = st.number_input("Blood Pressure (Systolic)", 50, 250, default_bp)
        hr = st.number_input("Heart Rate", 30, 200, default_hr)
        temp = st.number_input("Temperature (°F)", 95.0, 108.0, default_temp)

        condition_list = st.multiselect("Pre-Existing Conditions", condition_options, default=valid_conditions)

    submit = st.button("🚑 Prioritize & Recommend", type="primary")

    if submit and artifacts:
        # --- Preprocessing ---
        try:
            # 1. Encode Gender
            gender_val = artifacts["le_gender"].transform([gender])[0]
        except:
            gender_val = 0 # Fallback

        input_dict = {
            "Age": age,
            "Gender": gender_val,
            "BP_Systolic": bp,
            "Heart_Rate": hr,
            "Temperature": temp
        } 
        

        # 2. One-Hot Encode Symptoms
        # Note: Must use exact same list as training
        master_symptoms = ["Chest Pain", "Fever", "Headache", "Cough", "Breathing Difficulty", "Abdominal Pain", "Vomiting", "Confusion", "Rash"]
        for s in master_symptoms:
            col = f"Has_{s.replace(' ', '_')}"
            input_dict[col] = 1 if s in symptom_list else 0

        # 3. One-Hot Encode Conditions
        master_conditions = ["Diabetes", "Hypertension", "Asthma", "Heart Disease", "Kidney Disease", "Liver Disease", "COPD"]
        for c in master_conditions:
            col = f"Has_{c.replace(' ', '_')}"
            input_dict[col] = 1 if c in condition_list else 0

        # Create DataFrame and ensure column order
        input_df = pd.DataFrame([input_dict])
        
        # Reorder columns to match training
        # If feature columns are saved, use them to enforce order
        if "feature_columns" in artifacts:
            input_df = input_df[artifacts["feature_columns"]]

        # --- Prediction ---
        # Risk Prediction
        risk_model = artifacts["risk_model"]
        risk_pred_idx = risk_model.predict(input_df)[0]
        risk_label = artifacts["le_risk"].inverse_transform([risk_pred_idx])[0]
        risk_proba = np.max(risk_model.predict_proba(input_df)) * 100

        # Department Prediction
        dept_model = artifacts["dept_model"]
        dept_pred_idx = dept_model.predict(input_df)[0]
        dept_label = artifacts["le_dept"].inverse_transform([dept_pred_idx])[0]
        
        # --- Save to Database (Nurse Station) ---
        try:
            conn = sqlite3.connect('patients.db')
            c = conn.cursor()
            
            # Risk Score for Sorting (High=0, Med=1, Low=2)
            r_score = 0 if risk_label == "High" else (1 if risk_label == "Medium" else 2)
            
            c.execute('''
                INSERT INTO patients (patient_id, timestamp, age, gender, risk_level, risk_score, department, vitals, symptoms, conditions)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                patient_id,
                datetime.now().strftime("%Y-%m-%d %H:%M"),
                age,
                gender,
                risk_label,
                r_score,
                dept_label,
                f"BP: {bp} | HR: {hr} | Temp: {temp}",
                ", ".join(symptom_list),
                ", ".join(condition_list)
            ))
            conn.commit()
            conn.close()
            st.toast(f"Patient {patient_id} added to Nurse Station DB!", icon="💾")
        except Exception as e:
            st.error(f"Database Error: {e}")
        


        # --- Display Results ---
        st.divider()
        r_col1, r_col2 = st.columns(2)

        with r_col1:
            # Color logic
            color = "green"
            if risk_label == "High": color = "red"
            elif risk_label == "Medium": color = "orange"
            
            st.markdown(f"### 🚦 Risk Level: :{color}[{risk_label}]")
            st.write(f"**Confidence:** {risk_proba:.1f}%")
            
            if risk_label == "High":
                st.error("⚠️ Immediate Attention Required")
            elif risk_label == "Medium":
                st.warning("⚠️ Urgent Evaluation Needed")
            else:
                st.success("✅ Standard Triage Queue")

        with r_col2:
            st.markdown(f"### 🏥 Recommended Dept: **{dept_label}**")
            
            # Logic Explanation for Department
            dept_reason = "Based on clinical presentation."
            
            if dept_label == "Pulmonology":
                if "Asthma" in condition_list or "COPD" in condition_list: dept_reason = "Known Respiratory condition (Asthma/COPD) prioritizes Pulmonology."
                elif "Cough" in symptom_list: dept_reason = "Symptom-based routing: Cough -> Pulmonology."
                else: dept_reason = "Respiratory complaint."
                
            elif dept_label == "General Medicine":
                if "Hypertension" in condition_list and bp < 160: dept_reason = "Routine Hypertension management."
                elif "Fever" in symptom_list: dept_reason = "Basic symptom (Fever) -> General Medicine."
                elif "Chest Pain" in symptom_list: dept_reason = "Non-Cardiac Chest Pain (Low Risk)."
                else: dept_reason = "General assessment for basic symptoms."

            elif dept_label == "Cardiology":
                if "Heart Disease" in condition_list: dept_reason = "Patient History (Heart Disease) prioritizes Cardiology."
                elif "Chest Pain" in symptom_list: dept_reason = "Chest Pain with Risk Factors."
                elif bp > 160: dept_reason = "Hypertensive Crisis levels."
                
            elif dept_label == "Neurology":
                 if "Cough" in symptom_list and "Headache" in symptom_list: dept_reason = "Complex presentation (Cough + Headache) -> Neurology."
                 elif "Confusion" in symptom_list: dept_reason = "Altered Mental Status directs to Neuro."
                 elif "Headache" in symptom_list: dept_reason = "Primary neurological complaint (Headache)."

            elif dept_label == "Gastroenterology":
                 if "Liver Disease" in condition_list: dept_reason = "Known Liver Disease prioritizes Gastro."
                 else: dept_reason = "Abdominal symptoms (Pain/Vomiting)."
                 
            elif dept_label == "Dermatology":
                 dept_reason = "Skin presentation (Rash)."
            elif dept_label == "Nephrology":
                 if "Kidney Disease" in condition_list: dept_reason = "Known Kidney Disease prioritizes Nephrology."
                 else: dept_reason = "Renal System."
            elif dept_label == "Endocrinology":
                 if "Diabetes" in condition_list: dept_reason = "Diabetes management prioritizes Endocrinology."
                 else: dept_reason = "Metabolic concern."
             
            st.info(dept_reason)

        # --- Explainability (Rule-based Insights) ---
        st.subheader("💡 Clinical Analysis Insights")
        reasons = []
        
        # Clinical states calculation for consistency with backend
        is_shock_risk = (hr > bp) and (bp < 90)
        is_htn_crisis = (bp > 180)
        is_sepsis_risk = ("Fever" in symptom_list) and (hr > 100 or bp < 100)
        is_resp_distress = "Breathing Difficulty" in symptom_list
        
        # High Risk Reasons
        if risk_label == "High":
             if temp > 104.0:
                 reasons.append(f"• ⚠️ Hyperpyrexia (Temp {temp}°F) - Critical")

             if is_shock_risk:
                 reasons.append("• ⚠️ Possible Shock State (Hypotension + Tachycardia)")
             if is_htn_crisis:
                 reasons.append(f"• ⚠️ Hypertensive Crisis (BP {bp})")
             if is_sepsis_risk and age > 65:
                 reasons.append("• ⚠️ Sepsis Warning (Elderly + Fever + Vitals)")
             
             if "Chest Pain" in symptom_list:
                 if age > 40: reasons.append("• Cardiac Risk Criteria: Age > 40 + Chest Pain")
                 elif "Heart Disease" in condition_list: reasons.append("• Cardiac History + Chest Pain")
                 else: reasons.append("• Chest Pain with concerning vitals")
             
             if is_resp_distress:
                 reasons.append("• Severe Respiratory Distress Context")
                 
             if "Confusion" in symptom_list:
                 reasons.append("• ⚠️ Altered Mental Status (Neurological Event)")
             if "Vomiting" in symptom_list and "Headache" in symptom_list:
                 reasons.append("• ⚠️ Neurological Red Flag (Headache + Vomiting)")

        # Medium Risk Reasons
        elif risk_label == "Medium":
             if age < 12 and "Fever" in symptom_list:
                 reasons.append("• Pediatric Fever Monitor")
             if age > 65 and "Headache" in symptom_list:
                 reasons.append("• Geriatric Neurological Watch")
             
             if "Chest Pain" in symptom_list:
                 reasons.append("• Chest Pain (Stable vitals / Young) - Exclusion required")
             if "Abdominal Pain" in symptom_list:
                 reasons.append("• Acute Abdomen eval required")
             
             if bp > 160 or bp < 90: reasons.append(f"• Abnormal Blood Pressure ({bp})")
             if hr > 110 or hr < 50: reasons.append(f"• Abnormal Heart Rate ({hr})")

        # Low Risk Reasons
        elif risk_label == "Low":
             reasons.append("• Vitals stable.")
             reasons.append("• No critical syndromes identified.")
             if symptom_list:
                 reasons.append("• Symptoms appear non-emergent / self-limiting.")

        # Catch-all
        if not reasons:
             reasons.append(f"• Multifactorial assessment consistent with {risk_label} risk.")

        for r in reasons:
            st.write(r)

# =========================
# 4. DASHBOARD (Tab 2)
# =========================
with tab2:
    st.header("System Analytics & Capacity")
    
    if artifacts and artifacts["stats"]:
        stats = artifacts["stats"]
        
        d_col1, d_col2 = st.columns(2)
        
        with d_col1:
            st.subheader("Risk Distribution (Training Data)")
            risk_counts = stats["risk_counts"]
            fig1, ax1 = plt.subplots()
            ax1.pie(risk_counts.values(), labels=risk_counts.keys(), autopct='%1.1f%%', colors=['#ff9999','#66b3ff','#99ff99'])
            st.pyplot(fig1)
            
        with d_col2:
            st.subheader("Department Demand Forecast")
            dept_counts = stats["dept_counts"]
            st.bar_chart(dept_counts)
            
        st.divider()
        st.subheader("Model Quality Scores (Performance Metrics)")
        
        # Display Accuracy
        st.metric(label="Overall Model Accuracy", value=f"{stats['test_accuracy_risk']*100:.1f}%")
        
        # Display Detailed Class Metrics if available
        if "risk_report" in stats:
            report = stats["risk_report"]
            
            # Create 3 columns for High, Medium, Low
            m_col1, m_col2, m_col3 = st.columns(3)
            
            with m_col1:
                st.markdown("#### 🔴 High Risk Quality")
                high_stats = report.get("High", {})
                st.write(f"**Precision:** {high_stats.get('precision', 0)*100:.1f}%")
                st.write(f"**Recall (Sensitivity):** {high_stats.get('recall', 0)*100:.1f}%")
                st.write(f"**F1-Score:** {high_stats.get('f1-score', 0)*100:.1f}%")
                st.caption("*High Recall means we rarely miss critical patients.*")
                
            with m_col2:
                st.markdown("#### 🟡 Medium Risk Quality")
                med_stats = report.get("Medium", {})
                st.write(f"**Precision:** {med_stats.get('precision', 0)*100:.1f}%")
                st.write(f"**Recall:** {med_stats.get('recall', 0)*100:.1f}%")
                st.write(f"**F1-Score:** {med_stats.get('f1-score', 0)*100:.1f}%")

            with m_col3:
                st.markdown("#### 🟢 Low Risk Quality")
                low_stats = report.get("Low", {})
                st.write(f"**Precision:** {low_stats.get('precision', 0)*100:.1f}%")
                st.write(f"**Recall:** {low_stats.get('recall', 0)*100:.1f}%")
                st.write(f"**F1-Score:** {low_stats.get('f1-score', 0)*100:.1f}%")
        else:
            st.warning("model_stats.pkl found but no detailed report. Please retrain.")
    else:
        st.warning("No statistics available. Please retrain model to generate stats.")

# =========================
# 5. SIMULATION (Tab 3)
# =========================
with tab3:
    st.header("🔬 Real-Time Triage Simulation")
    st.info("Simulate a busy ER shift to test AI prioritization logic under load.")
    
    col_sim1, col_sim2 = st.columns([1, 3])
    
    with col_sim1:
        st.subheader("Simulation Controls")
        num_patients = st.slider("Number of Incoming Patients", 5, 50, 20)
        include_outliers = st.checkbox("Inject Critical Edge Cases", value=True)
        
        run_sim = st.button("▶️ Start Simulation", type="primary")
        
    if run_sim and artifacts:
        # 1. Generate Random Patients
        sim_data = []
        import random
        
        symptoms_pool = ["Chest Pain", "Fever", "Headache", "Cough", "Breathing Difficulty", "Dizziness", "Abdominal Pain", "Vomiting", "Confusion", "Rash"]
        conditions_pool = ["Diabetes", "Hypertension", "Asthma", "Heart Disease", "Trauma", "Kidney Disease", "Liver Disease", "COPD", "None"]
        
        for i in range(num_patients):
            # Base Randomness
            age = random.randint(5, 90)
            gender = random.choice([0, 1]) # 0=Male, 1=Female
            
            # Vitals (Normal-ish distribution with outliers)
            bp = int(np.random.normal(120, 15))
            hr = int(np.random.normal(80, 15))
            temp = round(np.random.normal(98.6, 0.5), 1)
            
            # Random Symptoms
            s_count = random.randint(1, 3)
            symptoms = random.sample(symptoms_pool, s_count)
            
            # Random Conditions
            c_count = random.randint(0, 2)
            conditions = random.sample(conditions_pool, c_count)
            conds_clean = [c for c in conditions if c != "None"]
            
            # Inject Outliers if requested (10% chance)
            if include_outliers and random.random() < 0.1:
                type_rng = random.random()
                if type_rng < 0.3: # Shock
                    hr = random.randint(120, 150)
                    bp = random.randint(60, 85)
                elif type_rng < 0.6: # Hyperpyrexia
                    temp = round(random.uniform(104.5, 106.0), 1)
                    symptoms.append("Fever")
                else: # Hypertensive Crisis
                    bp = random.randint(190, 220)
                    symptoms.append("Headache")

            sim_data.append({
                "Patient_ID": f"Sim-{100+i}",
                "Age": age,
                "Gender": gender,
                "BP_Systolic": bp,
                "Heart_Rate": hr,
                "Temperature": temp,
                "Symptoms": symptoms,
                "Conditions": conds_clean
            })
            
        # 2. Process through AI Models
        results = []
        for p in sim_data:
            # Preprocess features
            input_dict = {
                "Age": p["Age"],
                "Gender": p["Gender"],
                "BP_Systolic": p["BP_Systolic"],
                "Heart_Rate": p["Heart_Rate"],
                "Temperature": p["Temperature"]
            }
            
            # Encoding
            master_symptoms = ["Chest Pain", "Fever", "Headache", "Cough", "Breathing Difficulty", "Abdominal Pain", "Vomiting", "Confusion", "Rash"]
            for s in master_symptoms:
                input_dict[f"Has_{s.replace(' ', '_')}"] = 1 if s in p["Symptoms"] else 0
                
            master_conditions = ["Diabetes", "Hypertension", "Asthma", "Heart Disease", "Kidney Disease", "Liver Disease", "COPD"]
            for c in master_conditions:
                 input_dict[f"Has_{c.replace(' ', '_')}"] = 1 if c in p["Conditions"] else 0
                 
            # Predict
            df_in = pd.DataFrame([input_dict])
            if "feature_columns" in artifacts:
                df_in = df_in[artifacts["feature_columns"]]
                
            risk_idx = artifacts["risk_model"].predict(df_in)[0]
            risk_label = artifacts["le_risk"].inverse_transform([risk_idx])[0]
            
            dept_idx = artifacts["dept_model"].predict(df_in)[0]
            dept_label = artifacts["le_dept"].inverse_transform([dept_idx])[0]
            
            # Calculate Wait Time Estimate
            wait_time = 0 
            if risk_label == "High": wait_time = 0
            elif risk_label == "Medium": wait_time = random.randint(15, 60)
            else: wait_time = random.randint(60, 240)
            
            p["Risk"] = risk_label
            p["Department"] = dept_label
            p["Est_Wait_Min"] = wait_time
            results.append(p)
            
        # 3. Display Results (The "Live Board")
        df_res = pd.DataFrame(results)
        
        with col_sim2:
            st.subheader("🏥 Live Waiting Room Status")
            
            # Sort by Priority: High -> Medium -> Low
            priority_map = {"High": 0, "Medium": 1, "Low": 2}
            df_res["_sort"] = df_res["Risk"].map(priority_map)
            df_res = df_res.sort_values("_sort").drop(columns=["_sort"])
            
            # Visual Metrics
            high_risk_count = len(df_res[df_res["Risk"]=="High"])
            avg_wait = df_res["Est_Wait_Min"].mean()
            
            m1, m2, m3 = st.columns(3)
            m1.metric("Current Queue Size", f"{num_patients} Patients")
            m2.metric("Critical Cases (Red)", f"{high_risk_count}", delta_color="inverse")
            m3.metric("Avg Wait Time", f"{int(avg_wait)} min")
            
            # Style the dataframe
            def color_risk(val):
                color = 'white'
                if val == 'High': color = '#ffcccc' # Light Red
                elif val == 'Medium': color = '#ffebcc' # Light Orange
                elif val == 'Low': color = '#ccffcc' # Light Green
                return f'background-color: {color}; color: black'

            st.dataframe(
                df_res[["Patient_ID", "Risk", "Department", "Est_Wait_Min", "Symptoms", "BP_Systolic", "Temperature"]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Risk": st.column_config.TextColumn("Triage Category"),
                    "Est_Wait_Min": st.column_config.ProgressColumn("Wait Time", format="%d min", min_value=0, max_value=240),
                }
            )
            
            if high_risk_count > 0:
                st.warning(f"⚠️ **ACTION REQUIRED:** {high_risk_count} Critical patients identified! Mobilize Emergency Team.")
            else:
                st.success("✅ No critical patients. Standard operations.")

# =========================
# 6. NURSE STATION (Tab 4)
# =========================
with tab4:
    st.header("📋 Nurse Station (Active Queue)")
    st.info("Real-time list of active patients from the Database. Auto-sorted by urgency.")
    
    # Auto-refresh button
    if st.button("🔄 Refresh Queue"):
        st.rerun()
    
    try:
        conn = sqlite3.connect('patients.db')
        conn.row_factory = sqlite3.Row # Access columns by name
        c = conn.cursor()
        
        # Fetch Active Patients, Sorted by Risk Score (0=High)
        c.execute("SELECT * FROM patients WHERE status='Active' ORDER BY risk_score ASC, timestamp DESC")
        rows = c.fetchall()
        
        if not rows:
            st.write("✅ No active patients in waiting room.")
        else:
            for row in rows:
                p = dict(row)
                
                # Color Coding
                risk = p['risk_level']
                emoji = "🟢"
                if risk == "High": emoji = "🔴"
                elif risk == "Medium": emoji = "🟡"
                
                # Expandable Card
                title = f"{emoji} **[{p['patient_id']}]** {risk} Risk  |  Dept: **{p['department']}**  |  Arrived: {p['timestamp']}"
                
                with st.expander(title):
                    c1, c2, c3 = st.columns([2, 2, 1])
                    
                    with c1:
                        st.markdown(f"**Vitals:** `{p['vitals']}`")
                        st.markdown(f"**Demographics:** {p['gender']}, {p['age']} yo")
                    
                    with c2:
                        st.markdown(f"**Symptoms:** {p['symptoms']}")
                        st.markdown(f"**Conditions:** {p['conditions']}")
                        
                    with c3:
                        # Discharge Button
                        if st.button(f"✅ Mark Seen", key=f"seen_{p['id']}"):
                            # Update DB
                            c.execute("UPDATE patients SET status='Discharged' WHERE id=?", (p['id'],))
                            conn.commit()
                            st.success(f"Patient {p['patient_id']} discharged!")
                            st.rerun()
                            
        conn.close()
        
    except Exception as e:
        st.error(f"Error connecting to database: {e}")

    