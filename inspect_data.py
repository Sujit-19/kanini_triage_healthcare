import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
try:
    df = pd.read_csv("sdv_medical_text_8000.csv")
    print("Dataset Loaded Successfully")
    print(f"Shape: {df.shape}")
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

# 1. Class Distribution
print("\n--- Risk Level Distribution ---")
print(df['Risk_Level'].value_counts(normalize=True))

# 2. Missing Values
print("\n--- Missing Values ---")
print(df.isnull().sum())

# 3. Symptoms Analysis
print("\n--- Symptoms Analysis ---")
# Split symptoms by comma if they are multiple
all_symptoms = df['Symptoms'].str.split(',').explode().str.strip()
print(all_symptoms.value_counts().head(20))

# 4. Conditions Analysis
print("\n--- Conditions Analysis ---")
all_conditions = df['Pre_Existing_Conditions'].str.split(',').explode().str.strip()
print(all_conditions.value_counts().head(20))

# 5. Correlation (Numerical)
print("\n--- Correlation with Risk Level ---")
# Encode Risk Level for correlation
risk_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
df['Risk_Encoded'] = df['Risk_Level'].map(risk_mapping)
numerical_cols = ['Age', 'BP_Systolic', 'Heart_Rate', 'Temperature', 'Risk_Encoded']
print(df[numerical_cols].corr()['Risk_Encoded'].sort_values(ascending=False))
