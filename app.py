import streamlit as st

st.set_page_config(
    page_title="AI Smart Patient Triage",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 AI Smart Patient Triage System")
st.markdown("AI-powered patient risk classification & department recommendation")

tab1, tab2, tab3 = st.tabs([
    "🩺 Patient Triage",
    "📊 Dashboard",
    "🔬 Simulation"
])
with tab1:
    st.header("Enter Patient Details")

    col1, col2 = st.columns(2)

    with col1:
        patient_id = st.text_input("Patient ID")
        age = st.slider("Age", 1, 100)
        gender = st.selectbox("Gender", ["Male", "Female"])

        symptoms = st.multiselect(
            "Symptoms",
            ["Chest Pain", "Fever", "Headache",
             "Cough", "Shortness of Breath", "Dizziness"]
        )

    with col2:
        bp = st.number_input("Blood Pressure", 80, 220, 120)
        hr = st.number_input("Heart Rate", 50, 180, 80)
        temp = st.number_input("Temperature", 95.0, 110.0, 98.6)

        conditions = st.multiselect(
            "Pre-Existing Conditions",
            ["Diabetes", "Hypertension", "Asthma", "None"]
        )

    submit = st.button("🚑 Predict Risk")
    if submit:
        st.success("Prediction module will connect here.")
