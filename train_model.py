import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# =========================
# 1. LOAD DATA
# =========================
try:
    df = pd.read_csv("sdv_medical_text_8000.csv")
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'sdv_medical_text_8000.csv' not found. Please ensure the file exists.")
    exit()

# Handle missing values
df.fillna("", inplace=True)

# =========================
# 2. FEATURE ENGINEERING
# =========================

# Corrected Symptom List based on data inspection
# Old: "Shortness of Breath", "Dizziness" (Not in data)
# New: "Breathing Difficulty", "Chest Pain", "Fever", "Headache", "Cough"
# New: Added Abdominal Pain, Vomiting, Confusion, Rash
symptom_list = [
    "Chest Pain",
    "Fever",
    "Headache",
    "Cough",
    "Breathing Difficulty",
    "Abdominal Pain",
    "Vomiting",
    "Confusion",
    "Rash"
]

for symptom in symptom_list:
    df[f"Has_{symptom.replace(' ', '_')}"] = df["Symptoms"].apply(
        lambda x: 1 if symptom in str(x) else 0
    )

# Corrected Condition List based on data inspection
# New: Added Kidney Disease, Liver Disease, COPD
condition_list = ["Diabetes", "Hypertension", "Asthma", "Heart Disease", "Kidney Disease", "Liver Disease", "COPD"]

for condition in condition_list:
    df[f"Has_{condition.replace(' ', '_')}"] = df["Pre_Existing_Conditions"].apply(
        lambda x: 1 if condition in str(x) else 0
    )

# Encode Gender
le_gender = LabelEncoder()
df["Gender"] = le_gender.fit_transform(df["Gender"].astype(str))

# =========================
# 3. GENERATE SYNTHETIC LABELS (Risk & Department)
# =========================
# The provided Risk_Level is random (correlations ~0), so we must regenerate it
# based on medical logic to train a functional AI.

def assign_risk(row):
    # Get values & Normalize
    age = row["Age"]
    sys_bp = row["BP_Systolic"]
    hr = row["Heart_Rate"]
    temp = row["Temperature"]
    symptoms = str(row["Symptoms"])
    conditions = str(row["Pre_Existing_Conditions"])
    
    # --- 1. Define Clinical States (Syndromes) ---
    is_shock_risk = (hr > sys_bp) and (sys_bp < 90)
    is_htn_crisis = (sys_bp > 180) or (sys_bp > 160 and "Headache" in symptoms)
    is_sepsis_risk = ("Fever" in symptoms) and (hr > 100 or sys_bp < 100)
    is_severe_fever = (temp > 104.0) # Hyperpyrexia
    is_moderate_fever = (temp > 101.5)
    
    # --- 2. High Risk Rules (Red Tags) ---
    if "Chest Pain" in symptoms:
        if age > 40 or "Heart Disease" in conditions or "Hypertension" in conditions or is_shock_risk:
            return "High"
            
    if "Confusion" in symptoms and (age > 60 or "Diabetes" in conditions): return "High" # Stroke/Hypoglycemia
    if "Vomiting" in symptoms and "Headache" in symptoms: return "High" # Meningitis/ICP
    
    if is_shock_risk: return "High"
    if is_htn_crisis: return "High"
    if is_severe_fever: return "High" # Immediate cooling needed
    if is_sepsis_risk and age > 65: return "High"
    if "Breathing Difficulty" in symptoms and ("Asthma" in conditions or "COPD" in conditions or age > 60): return "High"
    
    # --- 3. Medium Risk Rules (Yellow Tags) ---
    # Pediatric Specific
    if age < 12:
        if "Fever" in symptoms and temp > 102: return "Medium"
        if "Breathing Difficulty" in symptoms: return "Medium"
        if "Vomiting" in symptoms: return "Medium" # Dehydration risk
        
    # Geriatric Specific
    if age > 65:
        if "Fever" in symptoms: return "Medium"
        if "Dizziness" in symptoms or "Headache" in symptoms: return "Medium"
        if "Abdominal Pain" in symptoms: return "Medium"
        
    # Vitals derived
    if sys_bp > 160 or sys_bp < 90: return "Medium"
    if hr > 110 or hr < 50: return "Medium"
    if is_moderate_fever: return "Medium"
    
    # Contextual
    if "Chest Pain" in symptoms: return "Medium" # Stable vitals/Young
    if "Breathing Difficulty" in symptoms: return "Medium"
    if "Abdominal Pain" in symptoms and "Fever" in symptoms: return "Medium"
    
    if len(conditions) > 0 and ("Fever" in symptoms or "Headache" in symptoms): return "Medium"

    # --- 4. Low Risk (Green Tags) ---
    return "Low"

def assign_department(row):
    symptoms = str(row["Symptoms"])
    conditions = str(row["Pre_Existing_Conditions"])
    age = row["Age"]
    sys_bp = row["BP_Systolic"]
    
    # --- Priority 1: Specific User Rules & Neuro Critical ---
    
    # User Request: Cough + Headache -> Neurology
    if "Cough" in symptoms and "Headache" in symptoms:
        return "Neurology"
        
    if "Confusion" in symptoms:
        return "Neurology"

    # --- Priority 1.5: Chest Pain (Safety First) ---
    if "Chest Pain" in symptoms:
        # Only route to Cardiology if HIGH probability
        if "Heart Disease" in conditions: return "Cardiology"
        if age > 40 and (sys_bp > 150 or sys_bp < 90): return "Cardiology"
        if "Trauma" in conditions: return "Orthopedics"
        # Otherwise, could be Musculoskeletal (Orthopedics) or GERD (Gen Med) or Respiratory (Pulm)
        if "Cough" in symptoms: return "Pulmonology"
        
    # --- Priority 2: Pre-Existing Conditions (Dominance Rule) ---
    # User: "if they have pre-existing conditions, put them to their respective departments"
    
    # NEPHROLOGY (Kidney) - Added Priority
    if "Kidney Disease" in conditions: return "Nephrology"
    
    # CARDIOLOGY
    if "Heart Disease" in conditions: return "Cardiology"
    
    # PULMONOLOGY
    if "Asthma" in conditions or "COPD" in conditions: return "Pulmonology"
    
    # GENERAL MEDICINE (Diabetes/HTN often managed here unless complications)
    if "Diabetes" in conditions: return "Endocrinology" # Or Gen Med if unavailable
    if "Hypertension" in conditions: return "Cardiology" # Often Cardio, but can be Gen Med
    
    if "Liver Disease" in conditions: return "Gastroenterology" # Or Gen Med
    if "Kidney Disease" in conditions: return "Nephrology"
    if "Liver Disease" in conditions: return "Gastroenterology"
    if "Asthma" in conditions or "COPD" in conditions: return "Pulmonology"
    if "Diabetes" in conditions: return "Endocrinology"
    
    # Hypertension Exception: Routine HTN -> Gen Med, Crisis -> Cardio
    if "Hypertension" in conditions:
        if sys_bp > 160: return "Cardiology"
        # Else fall through to Gen Med logic
        
    # --- Priority 3: Primary Symptom Mapping ---
    
    if "Cough" in symptoms: return "Pulmonology" # "Simple cough is pulmonary"
    
    if "Abdominal Pain" in symptoms or "Vomiting" in symptoms:
        return "Gastroenterology"
        
    if "Rash" in symptoms:
        return "Dermatology"
        
    if "Headache" in symptoms:
        if sys_bp > 180: return "Cardiology"
        return "Neurology" # Migraine/Tension
        
    if "Dizziness" in symptoms:
        if sys_bp > 150 or sys_bp < 90: return "Cardiology"
        return "Neurology"

    if "Breathing Difficulty" in symptoms:
        # If no conditions caught above, likely acute issue
        return "Pulmonology"

    # --- Priority 4: General / Basic ---
    if "Fever" in symptoms:
        return "General Medicine"
        
    return "General Medicine"

# Apply Logic to existing data
df["Risk_Level"] = df.apply(assign_risk, axis=1)
df["Department"] = df.apply(assign_department, axis=1)

# =========================
# 3.5. INJECT SYNTHETIC EDGE CASES
# =========================
# The original dataset may lack extreme values (e.g., Temp 105), leading to poor model generalization.
# We inject these edge cases to force the model to learn them.

edge_cases = []
# Case 1: Hyperpyrexia (The User Bug)
edge_cases.append({
    "Age": 45, "Gender": 1, "BP_Systolic": 120, "Heart_Rate": 80, "Temperature": 105.6,
    "Symptoms": "Fever, Headache", "Pre_Existing_Conditions": "",
    "Risk_Level": "High", "Department": "General Medicine"
})
# Case 2: Hypertensive Crisis
edge_cases.append({
    "Age": 50, "Gender": 0, "BP_Systolic": 200, "Heart_Rate": 90, "Temperature": 98.6,
    "Symptoms": "Headache", "Pre_Existing_Conditions": "Hypertension",
    "Risk_Level": "High", "Department": "Cardiology"
})
# Case 3: Hypotensive Shock
edge_cases.append({
    "Age": 60, "Gender": 1, "BP_Systolic": 70, "Heart_Rate": 130, "Temperature": 98.6,
    "Symptoms": "Dizziness", "Pre_Existing_Conditions": "",
    "Risk_Level": "High", "Department": "Cardiology"
})
# Case 4: Severe Bradycardia
edge_cases.append({
    "Age": 70, "Gender": 0, "BP_Systolic": 110, "Heart_Rate": 35, "Temperature": 98.6,
    "Symptoms": "Dizziness", "Pre_Existing_Conditions": "Heart Disease",
    "Risk_Level": "High", "Department": "Cardiology"
})
# Case 5: Sepsis
edge_cases.append({
    "Age": 80, "Gender": 0, "BP_Systolic": 95, "Heart_Rate": 110, "Temperature": 102.0,
    "Symptoms": "Fever", "Pre_Existing_Conditions": "",
    "Risk_Level": "High", "Department": "General Medicine"
})

# Add multiple copies of edge cases to weight them
for _ in range(50):
    for case in edge_cases:
        # Manually encode features as they would be after processing
        row = case.copy()
        # Add 'Has_' columns
        for s in symptom_list:
            row[f"Has_{s.replace(' ', '_')}"] = 1 if s in str(case["Symptoms"]) else 0
        for c in condition_list:
            row[f"Has_{c.replace(' ', '_')}"] = 1 if c in str(case["Pre_Existing_Conditions"]) else 0
        
        # Remove raw text columns not used in X
        del row["Symptoms"]
        del row["Pre_Existing_Conditions"]
        
        # We need to add this to the dataframe later, 
        # BUT df structure is different now (has text cols). 
        # Strategy: Create DataFrame of edge cases matching 'df' structure and append, then re-apply processing.
        pass 

# Better Strategy: Create a small DF of edge cases with raw text, append to main DF, THEN process.
edge_df_data = [
    [45, "Male", 120, 80, 105.6, "Fever, Headache", ""], # 1
    [50, "Female", 200, 90, 98.6, "Headache", "Hypertension"], # 2
    [60, "Male", 70, 130, 98.6, "Dizziness", ""], # 3
    [70, "Female", 110, 35, 98.6, "Dizziness", "Heart Disease"], # 4
    [80, "Female", 95, 110, 102.0, "Fever", ""], # 5
]
# Replicate
edge_df_data = edge_df_data * 20 

edge_df = pd.DataFrame(edge_df_data, columns=["Age", "Gender", "BP_Systolic", "Heart_Rate", "Temperature", "Symptoms", "Pre_Existing_Conditions"])

# Append to original DF
df = pd.concat([df, edge_df], ignore_index=True)

# Re-Process Features for ALL rows (including new ones)
df.fillna("", inplace=True)
df["Gender"] = le_gender.fit_transform(df["Gender"].astype(str))

for symptom in symptom_list:
    df[f"Has_{symptom.replace(' ', '_')}"] = df["Symptoms"].apply(lambda x: 1 if symptom in str(x) else 0)

for condition in condition_list:
    df[f"Has_{condition.replace(' ', '_')}"] = df["Pre_Existing_Conditions"].apply(lambda x: 1 if condition in str(x) else 0)

# Re-Apply Logic (Labels)
df["Risk_Level"] = df.apply(assign_risk, axis=1)
df["Department"] = df.apply(assign_department, axis=1) 


# =========================
# 4. PREPARE TRAINING DATA
# =========================
feature_columns = [
    "Age",
    "Gender",
    "BP_Systolic",
    "Heart_Rate",
    "Temperature",
] + \
[f"Has_{s.replace(' ', '_')}" for s in symptom_list] + \
[f"Has_{c.replace(' ', '_')}" for c in condition_list]

X = df[feature_columns]
y_risk = df["Risk_Level"]
y_dept = df["Department"]

# Encode Targets
le_risk = LabelEncoder()
y_risk_encoded = le_risk.fit_transform(y_risk)

le_dept = LabelEncoder()
y_dept_encoded = le_dept.fit_transform(y_dept)

# Train Test Split
X_train, X_test, y_risk_train, y_risk_test, y_dept_train, y_dept_test = train_test_split(
    X, y_risk_encoded, y_dept_encoded, test_size=0.2, random_state=42, stratify=y_risk_encoded
)

# =========================
# 5. TRAIN MODELS
# =========================

# --- Risk Model ---
print("\nTraining Risk Model...")
risk_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    class_weight="balanced",
    random_state=42
)
risk_model.fit(X_train, y_risk_train)

y_risk_pred = risk_model.predict(X_test)
print(f"Risk Model Accuracy: {accuracy_score(y_risk_test, y_risk_pred):.4f}")
print(classification_report(y_risk_test, y_risk_pred, target_names=le_risk.classes_))

# --- Department Model ---
print("\nTraining Department Model...")
dept_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)
dept_model.fit(X_train, y_dept_train)

y_dept_pred = dept_model.predict(X_test)
print(f"Department Model Accuracy: {accuracy_score(y_dept_test, y_dept_pred):.4f}")
print(classification_report(y_dept_test, y_dept_pred, target_names=le_dept.classes_))

# =========================
# 6. SAVE ARTIFACTS
# =========================
joblib.dump(risk_model, "triage_model.pkl")
joblib.dump(dept_model, "department_model.pkl")
joblib.dump(feature_columns, "feature_columns.pkl")
joblib.dump(le_gender, "le_gender.pkl")
joblib.dump(le_risk, "le_target.pkl") 
joblib.dump(le_dept, "le_dept.pkl")

# Save simple stats for dashboard
stats = {
    "risk_counts": df["Risk_Level"].value_counts().to_dict(),
    "dept_counts": df["Department"].value_counts().to_dict(),
    "test_accuracy_risk": accuracy_score(y_risk_test, y_risk_pred),
    "risk_report": classification_report(y_risk_test, y_risk_pred, target_names=le_risk.classes_, output_dict=True)
}
joblib.dump(stats, "model_stats.pkl")

print("\nAll models and artifacts saved successfully.")
