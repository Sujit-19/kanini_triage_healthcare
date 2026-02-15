import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
from io import StringIO
import pypdf

# Validates sequential ID
def get_next_patient_id():
    try:
        conn = sqlite3.connect('patients.db')
        c = conn.cursor()
        # Ensure table exists before querying
        c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='patients'")
        if not c.fetchone(): return "P-0"
        
        c.execute("SELECT patient_id FROM patients ORDER BY id DESC LIMIT 1")
        last_id = c.fetchone()
        conn.close()
        
        if last_id and last_id[0] and last_id[0].startswith("P-"):
            num = int(last_id[0].split("-")[1])
            return f"P-{num + 1}"
    except:
        pass
    return "P-0"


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
    page_title="நுண்மதி",
    layout="wide"
)

# =========================
# 0. UI POLISH (CSS)
# =========================
st.markdown("""
    <style>
    /* Import Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Login & Containers */
    .stApp {
        background-color: #f8fafc; /* Light Slate */
    }
    
    /* Custom Card Style for Containers */
    div[data-testid="stVerticalBlock"] > div[style*="flex-direction: column;"] > div[data-testid="stVerticalBlock"] {
        /* This targets inner containers mostly, specifically st.container(border=True) */
    }
    
    /* Enhancing st.container(border=True) */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        background-color: white;
        border: 1px solid #e2e8f0;
    }
    
    /* Primary Buttons */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s;
    }
    div.stButton > button:first-child:hover {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.2);
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #1e293b;
        font-weight: 700;
        letter-spacing: -0.025em;
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #f1f5f9;
        border-right: 1px solid #e2e8f0;
    }
    
    /* Inputs */
    .stTextInput > div > div > input {
        border-radius: 8px;
    }
    
    /* Badges (Custom) */
    .risk-badge {
        padding: 4px 8px;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .risk-high { background-color: #fee2e2; color: #991b1b; }
    .risk-med { background-color: #fef3c7; color: #92400e; }
    .risk-low { background-color: #dcfce7; color: #166534; }
    
    </style>
""", unsafe_allow_html=True)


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
import hashlib

def make_hashes(password):
    return hashlib.sha256(str.encode(password)).hexdigest()

def check_hashes(password, hashed_text):
    if make_hashes(password) == hashed_text:
        return True
    return False

# =========================
# 1.5 DATABASE SETUP
# =========================
def init_db():
    conn = sqlite3.connect('patients.db')
    c = conn.cursor()
    
    # Patients Table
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
    
    # Users Table
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password TEXT
        )
    ''')
    
    # Create Default User if not exists
    c.execute('SELECT * FROM users WHERE username = "suchit"')
    if not c.fetchone():
        c.execute('INSERT INTO users (username, password) VALUES (?, ?)', ("suchit", make_hashes("suchit123$")))
        
    conn.commit()
    conn.close()

def login_user(username, password):
    conn = sqlite3.connect('patients.db')
    c = conn.cursor()
    c.execute('SELECT * FROM users WHERE username = ?', (username,))
    data = c.fetchall()
    conn.close()
    
    if data:
        if check_hashes(password, data[0][1]):
            return True
    return False

def add_user(username, password):
    conn = sqlite3.connect('patients.db')
    c = conn.cursor()
    c.execute('INSERT INTO users(username, password) VALUES (?,?)', (username, make_hashes(password)))
    conn.commit()
    conn.close()





# Initialize DB on load
init_db()

if 'patient_queue' not in st.session_state:
    st.session_state['patient_queue'] = []

if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False

# =========================
# 2. AUTHENTICATION LOGIC
# =========================
if not st.session_state['logged_in']:
    st.markdown(
    """
    <h1 style='text-align: center; color: #2E86C1; margin-top: 20px;'>
        Nunnmadhi (நுண்மதி) - Login
    </h1>
    """,
    unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1,1.5,1])
    with col2:
        with st.container():
            st.markdown("### 🔐 Secure Access")
            st.markdown("Please sign in to continue to the Triage Portal.")
            
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            
            if st.button("Login", type="primary", use_container_width=True):
                if login_user(username, password):
                    st.session_state['logged_in'] = True
                    st.success("Logged In Successfully!")
                    st.rerun()
                else:
                    st.error("Invalid Username or Password")
    
    # Stop execution if not logged in
    st.stop()

# --- Sidebar: EHR Upload & Logout ---
with st.sidebar:
    st.header("📂 Intake Operations")
    
    if st.button("Logout", use_container_width=True):
        st.session_state['logged_in'] = False
        st.rerun()
        
    st.divider()
    
    # Debug/Reset Tool
    if st.button("⚠️ Reset Database (Start IDs at 0)", use_container_width=True):
        conn = sqlite3.connect('patients.db')
        c = conn.cursor()
        c.execute("DELETE FROM patients") # Clear all data
        # c.execute("DELETE FROM sqlite_sequence WHERE name='patients'") # Reset auto-increment
        conn.commit()
        conn.close()
        # Reset Session State
        for key in ['form_pid', 'form_gender', 'form_age', 'intake_data']:
             if key in st.session_state: del st.session_state[key]
        st.success("Database Reset! IDs will start from P-0.")
        st.rerun()
        
    st.divider()
    
    # --- VOICE ASSISTANT (BROWSER BASED) ---
    import speech_recognition as sr
    from streamlit_mic_recorder import mic_recorder
    import io
    import imageio_ffmpeg
    import subprocess
    from deep_translator import GoogleTranslator
    
    # --- HELPER: Normalize Voice for Parser ---
    # --- HELPER: Normalize Voice for Parser ---
    def normalize_voice_input(text):
        """Converts natural speech into 'Key: Value' format for existing parser."""
        text = text.lower()
        normalized = text
        
        # Age Patterns
        # Matches: "50 years", "50 yo", "age 50", "aged 50"
        age_patterns = [
            r'\b(\d{1,3})\s*(?:years?|yrs?|yo|y/o)\b',
            r'\b(?:age|aged)\s*(?:is|of)?\s*(\d{1,3})\b'
        ]
        for p in age_patterns:
            m = re.search(p, text)
            if m:
                normalized += f"\nAge: {m.group(1)}"
                break
            
        # Gender Patterns
        if any(w in text for w in ["male", "man", "boy", "gentleman"]):
            normalized += "\nGender: Male"
        elif any(w in text for w in ["female", "woman", "girl", "lady"]):
            normalized += "\nGender: Female"
            
        # Vitals
        bp_match = re.search(r'\b(?:bp|blood pressure|pressure)\s*(?:is|of)?\s*(\d{2,3})', text)
        if bp_match: normalized += f"\nBP_Systolic: {bp_match.group(1)}"
        
        hr_match = re.search(r'\b(?:heart rate|hr|rate|pulse)\s*(?:is|of)?\s*(\d{2,3})', text)
        if hr_match: normalized += f"\nHeart_Rate: {hr_match.group(1)}"
             
        temp_match = re.search(r'\b(?:temp|temperature|fever)\s*(?:is|of)?\s*(\d{2,3}(?:\.\d)?)', text)
        if temp_match: normalized += f"\nTemperature: {temp_match.group(1)}"
             
        return normalized

    def transribe_audio_bytes(audio_bytes, lang_code='en-US'):
        r = sr.Recognizer()
        
        try:
            # 1. Write Input File (WebM/Opus from browser)
            with open("temp_input.webm", "wb") as f:
                f.write(audio_bytes)
            
            # 2. Get FFmpeg Binary Path
            ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
            
            # 3. Convert to WAV using Subprocess (Direct Call)
            # cmd: ffmpeg -i temp_input.webm -y temp_audio.wav
            subprocess.run(
                [ffmpeg_path, "-i", "temp_input.webm", "-y", "temp_audio.wav"],
                check=True,
                stdout=subprocess.DEVNULL, # Silence logs
                stderr=subprocess.DEVNULL
            )
            
            # 4. Transcribe
            with sr.AudioFile("temp_audio.wav") as source:
                audio_data = r.record(source)
                # Transcribe in selected language
                text = r.recognize_google(audio_data, language=lang_code)
                
                # If Tamil, Translate to English for Parser
                if lang_code == 'ta-IN':
                     try:
                        translated = GoogleTranslator(source='ta', target='en').translate(text)
                        # Append original for verification
                        return f"{translated} (Original: {text})"
                     except:
                        return text # Fallback
                return text
                
        except subprocess.CalledProcessError:
            st.error("Audio conversion failed (FFmpeg error).")
            return None
        except Exception as e:
            st.error(f"Processing Error: {e}")
            return None

    st.subheader("Voice / Text Direct Add")
    
    # Language Selector
    lang_choice = st.radio("Language / மொழி", ["English", "Tamil (தமிழ்)"], horizontal=True)
    lang_code = "ta-IN" if "Tamil" in lang_choice else "en-US"
    
    if 'voice_data' not in st.session_state:
        st.session_state['voice_data'] = None
    if 'voice_text_buffer' not in st.session_state:
        st.session_state['voice_text_buffer'] = ""

    # 1. Voice Capture (Browser) using mic_recorder
    # Returns dictionary: {'bytes': b'...', 'sample_rate': 44100}
    audio = mic_recorder(
        start_prompt="🔴 Record Voice",
        stop_prompt="⏹ Stop Recording",
        just_once=False,
        key='recorder'
    )
    
    if audio:
        # Check if new audio
        audio_id = audio.get("id", "audio") # some versions return ID
        audio_bytes = audio['bytes']
        
        # Simple check to avoid reprocessing same audio repeatedly
        if 'last_audio_bytes' not in st.session_state or st.session_state['last_audio_bytes'] != audio_bytes:
            st.session_state['last_audio_bytes'] = audio_bytes
            
            with st.spinner("Transcribing..."):
                text = transribe_audio_bytes(audio_bytes, lang_code)
            
            if text:
                st.session_state['voice_text_buffer'] = text
                st.success("Audio Captured!")
            else:
                st.warning("Could not understand audio.")
        
    # 2. Manual Input / Edit
    input_text = st.text_area("Spoken or Typed Details:", value=st.session_state['voice_text_buffer'], height=100)
    
    # 3. Process
    if st.button("Process Input"):
        if input_text:
            # Normalize natural language to Key variable format
            normalized_text = normalize_voice_input(input_text)
            
            # Helper Mock for existing parser
            class MockFile:
                def __init__(self, text): self.content = text
                def getvalue(self): return self.content.encode('utf-8')
                @property
                def type(self): return "text/plain"
            
            # Send NORMALIZED text to parser
            extracted, _ = parse_ehr_file(MockFile(normalized_text))
            
            if extracted:
                st.session_state['voice_data'] = extracted
                st.success("✅ Data Extracted!")
            else:
                st.warning("Found no medical data. Try: 'Age 45, Fever, BP 120'.")
        else:
             st.warning("Please record voice or type details.")

    # Preview & Approve
    if st.session_state['voice_data']:
        v_data = st.session_state['voice_data']
        with st.expander("📝 Review Extracted Data", expanded=True):
            st.json(v_data)
            
        if st.button("✅ Approve & Add Patient", type="primary"):
            # --- PREDICTION & SAVE LOGIC (Duplicated from Main) ---
            try:
                # Defaults
                age = v_data.get("Age", 45)
                gender = v_data.get("Gender", "Male")
                bp = v_data.get("BP", 120)
                hr = v_data.get("HR", 80)
                temp = v_data.get("Temp", 98.6)
                symptom_list = v_data.get("Symptoms", [])
                condition_list = v_data.get("Conditions", [])
                
                # Preprocessing
                if artifacts:
                    # Encode Gender
                    try:
                        gender_val = artifacts["le_gender"].transform([gender])[0]
                    except:
                        gender_val = 0
                    
                    input_dict = {
                        "Age": age, "Gender": gender_val,
                        "BP_Systolic": bp, "Heart_Rate": hr, "Temperature": temp
                    }
                    
                    # One-Hot Encoding
                    master_symptoms = ["Chest Pain", "Fever", "Headache", "Cough", "Breathing Difficulty", "Abdominal Pain", "Vomiting", "Confusion", "Rash"]
                    for s in master_symptoms: input_dict[f"Has_{s.replace(' ', '_')}"] = 1 if s in symptom_list else 0
                    
                    master_conditions = ["Diabetes", "Hypertension", "Asthma", "Heart Disease", "Kidney Disease", "Liver Disease", "COPD"]
                    for c in master_conditions: input_dict[f"Has_{c.replace(' ', '_')}"] = 1 if c in condition_list else 0
                    
                    # Create DF
                    input_df = pd.DataFrame([input_dict])
                    if "feature_columns" in artifacts:
                        input_df = input_df[artifacts["feature_columns"]]
                        
                    # Predict
                    risk_model = artifacts["risk_model"]
                    risk_pred_idx = risk_model.predict(input_df)[0]
                    risk_label = artifacts["le_risk"].inverse_transform([risk_pred_idx])[0]
                    
                    dept_model = artifacts["dept_model"]
                    dept_pred_idx = dept_model.predict(input_df)[0]
                    dept_label = artifacts["le_dept"].inverse_transform([dept_pred_idx])[0]
                    
                    # Save to DB
                    conn = sqlite3.connect('patients.db')
                    c = conn.cursor()
                    r_score = 0 if risk_label == "High" else (1 if risk_label == "Medium" else 2)
                    p_id = get_next_patient_id()
                    
                    c.execute('''
                        INSERT INTO patients (patient_id, timestamp, age, gender, risk_level, risk_score, department, vitals, symptoms, conditions)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        p_id, datetime.now().strftime("%Y-%m-%d %H:%M"), age, gender, risk_label, r_score, dept_label,
                        f"BP: {bp} | HR: {hr} | Temp: {temp}", ", ".join(symptom_list), ", ".join(condition_list)
                    ))
                    conn.commit()
                    conn.close()
                    
                    st.toast(f"Patient {p_id} Added via Voice/Text!", icon="✅")
                    st.session_state['voice_data'] = None # Clear
                    st.session_state['voice_text_buffer'] = "" # Clear text
                    st.rerun()
                    
            except Exception as e:
                st.error(f"Error saving: {e}")

    st.divider()
    uploaded_file = st.file_uploader("Upload Patient Record (TXT/PDF)", type=['txt', 'pdf'])
    
    # Initialize Persistent Data for Form
    if 'intake_data' not in st.session_state:
        st.session_state['intake_data'] = {}
        
    # Helper to update session state
    def update_intake_form(data):
        st.session_state['intake_data'].update(data)
        # Explicitly push to form widgets
        if "Gender" in data: st.session_state.form_gender = data["Gender"]
        if "Age" in data: st.session_state.form_age = data["Age"]
        st.success("✅ Data Extracted & Applied!")
    
    if uploaded_file is not None:
        extracted, raw_text = parse_ehr_file(uploaded_file)
        if extracted:
            update_intake_form(extracted)
            with st.expander("View Raw Content"):
                st.text(raw_text)
        elif raw_text: # Error message
            st.error(f"Error: {raw_text}")


# --- GLOBAL SCOPE INITIALIZATION ---
# Load from Session State to Main App if available, else empty (MOVED HERE)
extracted_data = st.session_state.get('intake_data', {})

st.title("Nunnmadhi (நுண்மதி) - AI Triage")
# st.markdown("### Intelligent Triage & Department Recommendation")

# NEW LAYOUT: Unified Dashboard vs Analytics
main_tab, analytics_tab = st.tabs([
    "🏥 Main Dashboard (Triage & Queue)",
    "📊 Analytics & Insights"
])

# =========================
# 3. MAIN DASHBOARD (Combined)
# =========================
with main_tab:
    # Create Split Layout
    left_col, right_col = st.columns([1, 1.2], gap="large")
    
    # Determine Defaults (Manual or Extracted)
    default_age = extracted_data.get("Age", 45)
    
    # Initialize Session Keys if missing
    if 'form_gender' not in st.session_state:
        st.session_state.form_gender = extracted_data.get("Gender", "Male")
    if 'form_age' not in st.session_state:
        st.session_state.form_age = default_age

    default_bp = extracted_data.get("BP", 120)
    default_hr = extracted_data.get("HR", 80)
    default_temp = extracted_data.get("Temp", 98.6)
    
    # Symptoms & Conditions Defaults
    symptom_options = ["Chest Pain", "Fever", "Headache", "Cough", "Breathing Difficulty", "Dizziness", "Abdominal Pain", "Vomiting", "Confusion", "Rash"]
    valid_symptoms = [s for s in extracted_data.get("Symptoms", []) if s in symptom_options]
    
    condition_options = ["Diabetes", "Hypertension", "Asthma", "Heart Disease", "Kidney Disease", "Liver Disease", "COPD"]
    valid_conditions = [c for c in extracted_data.get("Conditions", []) if c in condition_options]

    with left_col:
        with st.container(border=True):
            st.subheader("Patient Intake Form")
            st.caption("Enter patient vitals and symptoms.")

            l_c1, l_c2 = st.columns(2)
            with l_c1:
                # Persistent Patient ID
                if 'form_pid' not in st.session_state:
                    st.session_state.form_pid = get_next_patient_id()
                
                patient_id = st.text_input("Patient ID", key="form_pid")
                
                # Age (Synced)
                age = st.slider("Age", 1, 100, key="form_age")
                
                # Gender (Synced)
                gender = st.selectbox("Gender", ["Male", "Female"], key="form_gender")
                
                symptom_list = st.multiselect("Symptoms", symptom_options, default=valid_symptoms)

            with l_c2:
                bp = st.number_input("Systolic BP", 50, 250, default_bp)
                hr = st.number_input("Heart Rate", 30, 200, default_hr)
                temp = st.number_input("Temp (°F)", 95.0, 108.0, default_temp)
                condition_list = st.multiselect("Conditions", condition_options, default=valid_conditions)

            submit = st.button("Prioritize & Recommend", type="primary", use_container_width=True)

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
            
            # Create DF
            input_df = pd.DataFrame([input_dict])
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
                st.toast(f"Patient {patient_id} Saved!")
            except Exception as e:
                st.error(f"DB Error: {e}")

            # --- Save Analysis to Session State for Bottom Display ---
            st.session_state['last_result'] = {
                "id": patient_id,
                "risk": risk_label,
                "prob": risk_proba,
                "dept": dept_label,
                "symptoms": symptom_list,
                "conditions": condition_list,
                "vitals": {"bp": bp, "hr": hr, "temp": temp, "age": age}
            }
            
            # Refresh to Update Queue
            st.rerun()

    # --- RIGHT COLUMN: ACTIVE QUEUE (Nurse Station) ---
    with right_col:
        # Fixed Height Container for "Same Length" feel
        with st.container(height=550, border=True):
            st.subheader("Active Patient Queue")
            st.caption("Live list of prioritized patients.")
            
            # Auto-refresh button (Small)
            if st.button("🔄 Refresh"):
                st.rerun()
                
            try:
                conn = sqlite3.connect('patients.db')
                conn.row_factory = sqlite3.Row
                c = conn.cursor()
                
                # Fetch Active Patients, Sorted by Risk Score (0=High)
                c.execute("SELECT * FROM patients WHERE status='Active' ORDER BY risk_score ASC, timestamp DESC")
                rows = c.fetchall()
                
                if not rows:
                    st.info("✅ Queue is empty. Waiting for patients...")
                else:
                    for row in rows:
                        p = dict(row)
                        
                        # Color Coding
                        risk = p['risk_level'] # Restored
                        
                        # Default visual elements
                        status_color = "green"
                        status_emoji = "🟢"
                        
                        if risk == "High":
                            status_color = "red"
                            status_emoji = "🔴"
                        elif risk == "Medium":
                            status_color = "orange"
                            status_emoji = "🟡"
                            
                        # Robust Card Container
                        with st.container(border=True):
                            # 1. Colored Header Banner
                            if risk == "High":
                                st.error(f"🚨 High Risk (Patient {p['patient_id']})")
                            elif risk == "Medium":
                                st.warning(f"⚠️ Medium Risk (Patient {p['patient_id']})")
                            else:
                                st.success(f"✅ Stable (Patient {p['patient_id']})")
                                
                            # 2. Details & Action
                            c1, c2 = st.columns([3, 1])
                            with c1:
                                st.markdown(f"**{p['age']}yo {p['gender']}** • {p['department']}")
                                st.caption(f"🕒 {p['timestamp']}")
                            with c2:
                                if st.button("✅ Done", key=f"d_{p['id']}"):
                                    c.execute("UPDATE patients SET status='Discharged' WHERE id=?", (p['id'],))
                                    conn.commit()
                                    st.rerun()
                                    
                            with st.expander("See Details"):
                                st.write(f"**Symptoms:** {p['symptoms']}")
                                st.write(f"**Conditions:** {p['conditions']}")
                                st.write(f"**Vitals:** {p['vitals']}")
                                
                conn.close()
                
            except Exception as e:
                st.error(f"DB Error: {e}")

    # --- BOTTOM SECTION: EXPLAINABILITY (Cross-Column) ---
    if 'last_result' in st.session_state:
        res = st.session_state['last_result']
        
        # Unpack for compatibility with original logic
        risk_label = res['risk']
        risk_proba = res['prob']
        dept_label = res['dept']
        symptom_list = res['symptoms']
        condition_list = res['conditions']
        bp = res['vitals']['bp']
        hr = res['vitals']['hr']
        temp = res['vitals']['temp']
        age = res['vitals']['age']

        st.divider()
        st.markdown(f"#### Clinical Analysis for **{res['id']}**")
        
        r_col1, r_col2 = st.columns(2)

        with r_col1:
            # Color logic
            badge_cls = "risk-high" if risk_label == "High" else ("risk-med" if risk_label == "Medium" else "risk-low")
            
            st.markdown(f"### 🚦 Risk Level: <span class='risk-badge {badge_cls}'>{risk_label}</span>", unsafe_allow_html=True)
            st.write(f"**Confidence:** {risk_proba:.1f}%")
            
            if risk_label == "High":
                st.error("⚠️ Immediate Attention Required")
            elif risk_label == "Medium":
                st.warning("⚠️ Urgent Evaluation Needed")
            else:
                st.success("✅ Standard Triage Queue")

        with r_col2:
            st.markdown(f"Recommended Dept: **{dept_label}**")
            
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

        # # --- Explainability (Rule-based Insights) ---
        # st.subheader("💡 Clinical Analysis Insights")
        # reasons = []
        
        # # Clinical states calculation for consistency with backend
        # is_shock_risk  = (hr > bp) and (bp < 90)
        # is_htn_crisis = (bp > 180)
        # is_sepsis_risk = ("Fever" in symptom_list) and (hr > 100 or bp < 100)
        # is_resp_distress = "Breathing Difficulty" in symptom_list
        
        # # High Risk Reasons
        # if risk_label == "High":
        #      if temp > 104.0:
        #          reasons.append(f"• ⚠️ Hyperpyrexia (Temp {temp}°F) - Critical")

        #      if is_shock_risk:
        #          reasons.append("• ⚠️ Possible Shock State (Hypotension + Tachycardia)")
        #      if is_htn_crisis:
        #          reasons.append(f"• ⚠️ Hypertensive Crisis (BP {bp})")
        #      if is_sepsis_risk and age > 65:
        #          reasons.append("• ⚠️ Sepsis Warning (Elderly + Fever + Vitals)")
             
        #      if "Chest Pain" in symptom_list:
        #          if age > 40: reasons.append("• Cardiac Risk Criteria: Age > 40 + Chest Pain")
        #          elif "Heart Disease" in condition_list: reasons.append("• Cardiac History + Chest Pain")
        #          else: reasons.append("• Chest Pain with concerning vitals")
             
        #      if is_resp_distress:
        #          reasons.append("• Severe Respiratory Distress Context")
                 
        #      if "Confusion" in symptom_list:
        #          reasons.append("• ⚠️ Altered Mental Status (Neurological Event)")
        #      if "Vomiting" in symptom_list and "Headache" in symptom_list:
        #          reasons.append("• ⚠️ Neurological Red Flag (Headache + Vomiting)")

        # # Medium Risk Reasons
        # elif risk_label == "Medium":
        #      if age < 12 and "Fever" in symptom_list:
        #          reasons.append("• Pediatric Fever Monitor")
        #      if age > 65 and "Headache" in symptom_list:
        #          reasons.append("• Geriatric Neurological Watch")
             
        #      if "Chest Pain" in symptom_list:
        #          reasons.append("• Chest Pain (Stable vitals / Young) - Exclusion required")
        #      if "Abdominal Pain" in symptom_list:
        #          reasons.append("• Acute Abdomen eval required")
             
        #      if bp > 160 or bp < 90: reasons.append(f"• Abnormal Blood Pressure ({bp})")
        #      if hr > 110 or hr < 50: reasons.append(f"• Abnormal Heart Rate ({hr})")

        # # Low Risk Reasons
        # elif risk_label == "Low":
        #      reasons.append("• Vitals stable.")
        #      reasons.append("• No critical syndromes identified.")
        #      if symptom_list:
        #          reasons.append("• Symptoms appear non-emergent / self-limiting.")

        # # Catch-all
        # if not reasons:
        #      reasons.append(f"• Multifactorial assessment consistent with {risk_label} risk.")

        # for r in reasons:
        #     st.write(r)
            
        # if st.button("Clear Analysis"):
        #     del st.session_state['last_result']
        #     st.rerun()

# =========================
# 4. ANALYTICS (Tab 2)
# =========================
with analytics_tab:
    st.header("📊 Live System Analytics")
    st.info("Real-time insights based on actual patient inflow (Database).")
    
    try:
        # 1. Fetch Data
        conn = sqlite3.connect('patients.db')
        df_live = pd.read_sql_query("SELECT * FROM patients", conn)
        conn.close()
        
        if df_live.empty:
            st.warning("No patient data recorded yet. Triage some patients to see analytics!")
        else:
            # 2. Key Metrics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Patients Processed", len(df_live))
            m2.metric("High Risk Cases", len(df_live[df_live['risk_level']=="High"]))
            m3.metric("Avg Wait Time", "12 min") # Placeholder/Calculated later
            m4.metric("Active Queue", len(df_live[df_live['status']=='Active']))
            
            st.divider()
            
            # 3. Visualizations
            c1, c2 = st.columns(2)
            
            with c1:
                st.subheader("Department Load")
                dept_counts = df_live['department'].value_counts()
                st.bar_chart(dept_counts)
                
            with c2:
                st.subheader("Risk Distribution")
                risk_counts = df_live['risk_level'].value_counts()
                
                # Custom Donut Chart using Matplotlib
                fig, ax = plt.subplots()
                colors = {'High': '#ff4b4b', 'Medium': '#ffa500', 'Low': '#4caf50'}
                # Map colors to existing keys
                pie_colors = [colors.get(x, '#cccccc') for x in risk_counts.index]
                
                ax.pie(risk_counts, labels=risk_counts.index, autopct='%1.1f%%', startangle=90, colors=pie_colors)
                ax.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
                st.pyplot(fig)
            
            st.divider()
            
            # 4. Demographics
            st.subheader("Patient Demographics")
            cm1, cm2 = st.columns(2)
            
            with cm1:
                st.caption("Age Distribution")
                st.bar_chart(df_live['age'])
                
            with cm2: 
                st.caption("Gender Split")
                st.bar_chart(df_live['gender'].value_counts())
                
            # 5. Model Performance (Static)
            with st.expander("View Model Performance Stats (Training Data)"):
                if artifacts and artifacts["stats"]:
                   st.write(f"**Test Accuracy:** {artifacts['stats']['test_accuracy_risk']*100:.1f}%")
                   
    except Exception as e:
        st.error(f"Error loading analytics: {e}")

# =========================
# 5. SIMULATION (Tab 3)
# =========================
# with tab3:
#     st.header("🔬 Real-Time Triage Simulation")
#     st.info("Simulate a busy ER shift to test AI prioritization logic under load.")
    
#     col_sim1, col_sim2 = st.columns([1, 3])
    
#     with col_sim1:
#         st.subheader("Simulation Controls")
#         num_patients = st.slider("Number of Incoming Patients", 5, 50, 20)
#         include_outliers = st.checkbox("Inject Critical Edge Cases", value=True)
        
#         run_sim = st.button("▶️ Start Simulation", type="primary")
        
#     if run_sim and artifacts:
#         # 1. Generate Random Patients
#         sim_data = []
#         import random
        
#         symptoms_pool = ["Chest Pain", "Fever", "Headache", "Cough", "Breathing Difficulty", "Dizziness", "Abdominal Pain", "Vomiting", "Confusion", "Rash"]
#         conditions_pool = ["Diabetes", "Hypertension", "Asthma", "Heart Disease", "Trauma", "Kidney Disease", "Liver Disease", "COPD", "None"]
        
#         for i in range(num_patients):
#             # Base Randomness
#             age = random.randint(5, 90)
#             gender = random.choice([0, 1]) # 0=Male, 1=Female
            
#             # Vitals (Normal-ish distribution with outliers)
#             bp = int(np.random.normal(120, 15))
#             hr = int(np.random.normal(80, 15))
#             temp = round(np.random.normal(98.6, 0.5), 1)
            
#             # Random Symptoms
#             s_count = random.randint(1, 3)
#             symptoms = random.sample(symptoms_pool, s_count)
            
#             # Random Conditions
#             c_count = random.randint(0, 2)
#             conditions = random.sample(conditions_pool, c_count)
#             conds_clean = [c for c in conditions if c != "None"]
            
#             # Inject Outliers if requested (10% chance)
#             if include_outliers and random.random() < 0.1:
#                 type_rng = random.random()
#                 if type_rng < 0.3: # Shock
#                     hr = random.randint(120, 150)
#                     bp = random.randint(60, 85)
#                 elif type_rng < 0.6: # Hyperpyrexia
#                     temp = round(random.uniform(104.5, 106.0), 1)
#                     symptoms.append("Fever")
#                 else: # Hypertensive Crisis
#                     bp = random.randint(190, 220)
#                     symptoms.append("Headache")

#             sim_data.append({
#                 "Patient_ID": f"Sim-{100+i}",
#                 "Age": age,
#                 "Gender": gender,
#                 "BP_Systolic": bp,
#                 "Heart_Rate": hr,
#                 "Temperature": temp,
#                 "Symptoms": symptoms,
#                 "Conditions": conds_clean
#             })
            
#         # 2. Process through AI Models
#         results = []
#         for p in sim_data:
#             # Preprocess features
#             input_dict = {
#                 "Age": p["Age"],
#                 "Gender": p["Gender"],
#                 "BP_Systolic": p["BP_Systolic"],
#                 "Heart_Rate": p["Heart_Rate"],
#                 "Temperature": p["Temperature"]
#             }
            
#             # Encoding
#             master_symptoms = ["Chest Pain", "Fever", "Headache", "Cough", "Breathing Difficulty", "Abdominal Pain", "Vomiting", "Confusion", "Rash"]
#             for s in master_symptoms:
#                 input_dict[f"Has_{s.replace(' ', '_')}"] = 1 if s in p["Symptoms"] else 0
                
#             master_conditions = ["Diabetes", "Hypertension", "Asthma", "Heart Disease", "Kidney Disease", "Liver Disease", "COPD"]
#             for c in master_conditions:
#                  input_dict[f"Has_{c.replace(' ', '_')}"] = 1 if c in p["Conditions"] else 0
                 
#             # Predict
#             df_in = pd.DataFrame([input_dict])
#             if "feature_columns" in artifacts:
#                 df_in = df_in[artifacts["feature_columns"]]
                
#             risk_idx = artifacts["risk_model"].predict(df_in)[0]
#             risk_label = artifacts["le_risk"].inverse_transform([risk_idx])[0]
            
#             dept_idx = artifacts["dept_model"].predict(df_in)[0]
#             dept_label = artifacts["le_dept"].inverse_transform([dept_idx])[0]
            
#             # Calculate Wait Time Estimate
#             wait_time = 0 
#             if risk_label == "High": wait_time = 0
#             elif risk_label == "Medium": wait_time = random.randint(15, 60)
#             else: wait_time = random.randint(60, 240)
            
#             p["Risk"] = risk_label
#             p["Department"] = dept_label
#             p["Est_Wait_Min"] = wait_time
#             results.append(p)
            
#         # 3. Display Results (The "Live Board")
#         df_res = pd.DataFrame(results)
        
#         with col_sim2:
#             st.subheader("🏥 Live Waiting Room Status")
            
#             # Sort by Priority: High -> Medium -> Low
#             priority_map = {"High": 0, "Medium": 1, "Low": 2}
#             df_res["_sort"] = df_res["Risk"].map(priority_map)
#             df_res = df_res.sort_values("_sort").drop(columns=["_sort"])
            
#             # Visual Metrics
#             high_risk_count = len(df_res[df_res["Risk"]=="High"])
#             avg_wait = df_res["Est_Wait_Min"].mean()
            
#             m1, m2, m3 = st.columns(3)
#             m1.metric("Current Queue Size", f"{num_patients} Patients")
#             m2.metric("Critical Cases (Red)", f"{high_risk_count}", delta_color="inverse")
#             m3.metric("Avg Wait Time", f"{int(avg_wait)} min")
            
#             # Style the dataframe
#             def color_risk(val):
#                 color = 'white'
#                 if val == 'High': color = '#ffcccc' # Light Red
#                 elif val == 'Medium': color = '#ffebcc' # Light Orange
#                 elif val == 'Low': color = '#ccffcc' # Light Green
#                 return f'background-color: {color}; color: black'

#             st.dataframe(
#                 df_res[["Patient_ID", "Risk", "Department", "Est_Wait_Min", "Symptoms", "BP_Systolic", "Temperature"]],
#                 use_container_width=True,
#                 hide_index=True,
#                 column_config={
#                     "Risk": st.column_config.TextColumn("Triage Category"),
#                     "Est_Wait_Min": st.column_config.ProgressColumn("Wait Time", format="%d min", min_value=0, max_value=240),
#                 }
#             )
            
#             if high_risk_count > 0:
#                 st.warning(f"⚠️ **ACTION REQUIRED:** {high_risk_count} Critical patients identified! Mobilize Emergency Team.")
#             else:
#                 st.success("✅ No critical patients. Standard operations.")



    