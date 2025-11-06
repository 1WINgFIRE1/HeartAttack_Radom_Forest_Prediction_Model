import streamlit as st
import pandas as pd
import joblib
import os

# --- Configuration ---
MODEL_FILENAME = 'heart_model.joblib'

# --- Helper Functions ---

@st.cache_resource
def load_model(model_path):
    """
    Loads the saved model and column data from a joblib file.
    Uses st.cache_resource to load only once.
    """
    if not os.path.exists(model_path):
        return None, None
    try:
        model_data = joblib.load(model_path)
        model = model_data.get('model')
        model_columns = model_data.get('columns')
        
        if model is None or model_columns is None:
            st.error("Error: The model file is not in the expected format.")
            return None, None
            
        return model, model_columns
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

def get_patient_data(model_columns):
    """
    Displays sidebar inputs and collects patient data into a dictionary.
    """
    st.sidebar.header("Patient Data")
    
    # Helper dictionaries for selectbox descriptions
    sex_options = {0: "Female", 1: "Male"}
    cp_options = {
        0: "0: Typical Angina",
        1: "1: Atypical Angina",
        2: "2: Non-anginal Pain",
        3: "3: Asymptomatic"
    }
    fbs_options = {0: "False (< 120 mg/dl)", 1: "True (> 120 mg/dl)"}
    restecg_options = {
        0: "0: Normal",
        1: "1: ST-T Wave Abnormality",
        2: "2: Probable/Definite LVH"
    }
    exang_options = {0: "No", 1: "Yes"}
    slope_options = {
        0: "0: Upsloping",
        1: "1: Flat",
        2: "2: Downsloping"
    }
    thal_options = {
        0: "0: (Not in data)",
        1: "1: Fixed Defect",
        2: "2: Normal",
        3: "3: Reversible Defect"
    }

    # Collect inputs
    # We use a dictionary to store them
    input_data = {}

    st.sidebar.markdown("---")
    input_data['age'] = st.sidebar.number_input("Age", min_value=1, max_value=120, value=52, step=1)
    input_data['sex'] = st.sidebar.selectbox("Sex", options=list(sex_options.keys()), format_func=lambda x: sex_options[x], index=1)
    
    st.sidebar.markdown("---")
    input_data['cp'] = st.sidebar.selectbox("Chest Pain Type (cp)", options=list(cp_options.keys()), format_func=lambda x: cp_options[x])
    input_data['trestbps'] = st.sidebar.number_input("Resting Blood Pressure (trestbps)", min_value=50, max_value=300, value=125, step=1)
    input_data['chol'] = st.sidebar.number_input("Cholesterol (chol)", min_value=100, max_value=600, value=212, step=1)
    input_data['fbs'] = st.sidebar.selectbox("Fasting Blood Sugar (fbs)", options=list(fbs_options.keys()), format_func=lambda x: fbs_options[x])
    
    st.sidebar.markdown("---")
    input_data['restecg'] = st.sidebar.selectbox("Resting ECG (restecg)", options=list(restecg_options.keys()), format_func=lambda x: restecg_options[x])
    input_data['thalach'] = st.sidebar.number_input("Max Heart Rate Achieved (thalach)", min_value=50, max_value=250, value=168, step=1)
    input_data['exang'] = st.sidebar.selectbox("Exercise Induced Angina (exang)", options=list(exang_options.keys()), format_func=lambda x: exang_options[x])
    
    st.sidebar.markdown("---")
    input_data['oldpeak'] = st.sidebar.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    input_data['slope'] = st.sidebar.selectbox("Slope of Peak Exercise ST (slope)", options=list(slope_options.keys()), format_func=lambda x: slope_options[x], index=2)
    input_data['ca'] = st.sidebar.selectbox("Major Vessels Colored (ca)", options=[0, 1, 2, 3, 4], index=2)
    input_data['thal'] = st.sidebar.selectbox("Thalassemia (thal)", options=list(thal_options.keys()), format_func=lambda x: thal_options[x], index=3)

    return input_data

# --- Main Application ---

st.title("Heart Disease Predictor 🩺")
st.write("""
This app predicts the likelihood of a patient having heart disease based on 
their clinical data. Please enter the patient's information in the sidebar.
""")

# Load model
model, model_columns = load_model(MODEL_FILENAME)

if model is None or model_columns is None:
    st.error(f"Fatal Error: Model file '{MODEL_FILENAME}' not found or is invalid.")
    st.write("Please follow these steps:")
    st.markdown("1. Run the `colab_training.py` script in Google Colab.")
    st.markdown("2. Upload your `heart_disease_data_large.csv` file there.")
    st.markdown("3. Download the resulting `heart_model.joblib` file.")
    st.markdown(f"4. Place `heart_model.joblib` in the same directory as this Streamlit app.")
    st.stop()

# Get data from sidebar
input_data_dict = get_patient_data(model_columns)

# 'Predict' button
st.sidebar.markdown("---")
if st.sidebar.button("Predict Likelihood", type="primary"):
    
    # 1. Convert dictionary to DataFrame
    input_df = pd.DataFrame([input_data_dict])
    
    # 2. Reorder columns to match model's training order
    try:
        input_df = input_df[model_columns]
    except Exception as e:
        st.error(f"Error preparing data for model: {e}")
        st.stop()

    # 3. Make prediction
    try:
        prediction = model.predict(input_df)
        probability = model.predict_proba(input_df)
        
        prob_no_disease = probability[0][0]
        prob_disease = probability[0][1]

        # 4. Display results
        st.markdown("---")
        st.subheader("Prediction Result")

        if prediction[0] == 1:
            st.error(f"**Prediction: High Likelihood of Heart Disease**")
            st.metric(label="Confidence (Probability of Disease)", value=f"{prob_disease*100:.2f}%")
            st.write(f"Probability of No Disease: {prob_no_disease*100:.2f}%")
        else:
            st.success(f"**Prediction: Low Likelihood of Heart Disease**")
            st.metric(label="Confidence (Probability of No Disease)", value=f"{prob_no_disease*100:.2f}%")
            st.write(f"Probability of Disease: {prob_disease*100:.2f}%")
            
        # Show the data that was used
        st.subheader("Input Data Used for Prediction:")
        st.dataframe(input_df)

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")

else:
    st.info("Enter patient data in the sidebar and click 'Predict Likelihood' to see the result.")