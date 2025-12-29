import streamlit as st
import pandas as pd
import pickle
import joblib

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Medical Cost Prediction",
    page_icon="🏥",
    layout="centered"
)

# -----------------------------
# Custom Styling
# -----------------------------
st.markdown(
    """
    <style>
    body {
        background: linear-gradient(to right, #fdfbfb, #ebedee);
    }
    .main {
        background-color: #ffffff;
        padding: 30px;
        border-radius: 20px;
        box-shadow: 0px 0px 15px rgba(0,0,0,0.1);
    }
    h1 {
        color: #2c7be5;
        text-align: center;
    }
    h3 {
        color: #28a745;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Header Section
# -----------------------------
st.markdown("<h1>🏥 Medical Cost Prediction App</h1>", unsafe_allow_html=True)
st.markdown("<h3>Predict your medical insurance cost 💙</h3>", unsafe_allow_html=True)

st.image(
    "https://img.freepik.com/free-vector/doctor-character-background_1270-84.jpg",
    use_container_width=True
)

st.divider()

# -----------------------------
# Load Model & Scaler
# -----------------------------
@st.cache_resource
def load_files():
    model = pickle.load(open("medical_cost_model.pkl", "rb"))
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_files()

# -----------------------------
# User Inputs
# -----------------------------
st.subheader("📝 Enter Your Details")

age = st.slider("Age", 1, 100, 30)
bmi = st.slider("BMI", 10.0, 50.0, 25.0)
children = st.slider("Children", 0, 10, 0)

sex = st.selectbox("Sex", ["male", "female"])
smoker = st.selectbox("Smoker", ["yes", "no"])
region = st.selectbox(
    "Region",
    ["southwest", "southeast", "northwest", "northeast"]
)

# -----------------------------
# Create Input DataFrame
# -----------------------------
input_data = pd.DataFrame({
    "age": [age],
    "bmi": [bmi],
    "children": [children],
    "sex_male": [1 if sex == "male" else 0],
    "smoker_yes": [1 if smoker == "yes" else 0],
    "region_northwest": [1 if region == "northwest" else 0],
    "region_southeast": [1 if region == "southeast" else 0],
    "region_southwest": [1 if region == "southwest" else 0]
})

st.divider()

# -----------------------------
# Prediction Section
# -----------------------------
if st.button("💰 Predict Medical Cost"):
    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data)

    st.balloons()  # 🎈 Balloons animation

    st.success(f"🌸 Estimated Medical Cost: ₹ {prediction[0]:,.2f}")

    st.image(
        "https://img.freepik.com/free-vector/healthcare-medical-team-concept-illustration_114360-2070.jpg",
        use_container_width=True
    )

    st.markdown(
        """
        🌼 **Take care of your health**  
        💐 **Health is Wealth**  
        👩‍⚕️ **Consult doctors regularly**
        """
    )

# -----------------------------
# Footer
# -----------------------------
st.divider()
st.markdown(
    "<center>💙 Developed by Pranathi | Medical Cost Prediction ML Project 💙</center>",
    unsafe_allow_html=True
)
