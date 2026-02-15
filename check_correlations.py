import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# Load Corrected Data if possible, or re-process
df = pd.read_csv("sdv_medical_text_8000.csv")
df.fillna("", inplace=True)

symptom_list = ["Chest Pain", "Fever", "Headache", "Cough", "Breathing Difficulty"]
for symptom in symptom_list:
    df[f"Has_{symptom.replace(' ', '_')}"] = df["Symptoms"].apply(lambda x: 1 if symptom in str(x) else 0)

condition_list = ["Diabetes", "Hypertension", "Asthma", "Heart Disease"]
for condition in condition_list:
    df[f"Has_{condition.replace(' ', '_')}"] = df["Pre_Existing_Conditions"].apply(lambda x: 1 if condition in str(x) else 0)

# Encode Risk
risk_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
df['Risk_Encoded'] = df['Risk_Level'].map(risk_mapping)

# Check Correlations
features = [f"Has_{s.replace(' ', '_')}" for s in symptom_list] + \
           [f"Has_{c.replace(' ', '_')}" for c in condition_list] + ['Age', 'Heart_Rate']

print("Correlation with Risk_Level:")
print(df[features + ['Risk_Encoded']].corr()['Risk_Encoded'].sort_values(ascending=False))
