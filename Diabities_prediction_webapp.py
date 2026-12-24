import numpy as np
import pickle
import streamlit as st
import time
import os
import google.generativeai as genai

# ======== SETUP GEMINI API KEY ========
# Updated with your new API key
genai.configure(api_key="AQ.Ab8RN6IsdmmbTMbcoRT1q0d6MqwrRZtk6uzOydiJooO0QMA3EA")

try:
    # FIX: Replaced 'gemini-1.5-pro-latest' with the currently active 'gemini-3.5-flash'
    gemini_model = genai.GenerativeModel("gemini-3.5-flash")
except Exception as e:
    st.error(f"❌ Gemini API Initialization Error: {e}")
    st.stop()

# ======== LOAD DIABETES MODEL ========
model_path = 'D:/Users/USER/Downloads/trained_model.sav'

if not os.path.exists(model_path):
    st.error("🚨 Model file not found at: " + model_path)
    st.stop()

loaded_model = pickle.load(open(model_path, 'rb'))

# ======== PREDICTION FUNCTION ========
def diabetes_prediction(input_data):
    input_data_as_numpy_array = np.asarray(input_data, dtype=np.float32).reshape(1, -1)
    if hasattr(loaded_model, 'predict_proba'):
        probabilities = loaded_model.predict_proba(input_data_as_numpy_array)
        confidence_score = round(probabilities[0][1] * 100, 2)
    else:
        confidence_score = 100
        probabilities = [[0, loaded_model.predict(input_data_as_numpy_array)[0]]]

    is_diabetic = probabilities[0][1] > 0.5
    health_score = round(10 - (confidence_score / 10), 1)
    health_score = max(0, min(10, health_score))
    return is_diabetic, health_score

def get_health_status_text(score):
    if score >= 8:
        return "Excellent 💚"
    elif score >= 6:
        return "Good 💙"
    elif score >= 4:
        return "Moderate 🟡"
    elif score >= 2:
        return "Poor 🟠"
    else:
        return "Critical 🔴"

def get_diet_chart():
    return """
### 🥗 Recommended Diet Chart for Diabetic Patients:
**Breakfast (7:00 AM - 9:00 AM)** ✅ Whole grains (oats, quinoa, whole wheat)  
✅ Boiled eggs or scrambled tofu  
✅ Nuts (almonds, walnuts)  
✅ Green tea or lemon water  

**Mid-Morning Snack (10:30 AM - 11:00 AM)** ✅ Fruits with low glycemic index (apple, guava, berries)  
✅ A handful of seeds (flaxseeds, pumpkin seeds)  

**Lunch (12:30 PM - 2:00 PM)** ✅ Brown rice or whole wheat roti  
✅ Lean protein (grilled chicken, fish, paneer, dal)  
✅ Green leafy vegetables  
✅ Greek yogurt  

**Evening Snack (4:00 PM - 5:00 PM)** ✅ Roasted chickpeas or nuts  
✅ Herbal tea or buttermilk  

**Dinner (7:00 PM - 8:30 PM)** ✅ Light meal (vegetable soup, salad, boiled eggs)  
✅ Avoid rice, potatoes, or high-carb foods  

### 🚫 **Foods to Avoid**:  
❌ Sugary drinks & processed foods  
❌ White bread, refined flour, and fried food  
❌ Excess salt and packaged snacks  

### 🏃‍♂️ **Lifestyle Tips**:  
✅ 30 minutes of exercise daily (walking, yoga, cycling)  
✅ Drink plenty of water  
✅ Sleep for at least 7-8 hours  

_⚕️ Consult your doctor before making any dietary changes._
"""

# ======== UI CONFIGURATION ========
st.set_page_config(page_title="AI Diabetes Prediction, Recommendation & AI Assistant", page_icon="🧬", layout="wide")
st.title("🔬 AI Diabetes Prediction, Recommendation & AI Assistant")
st.write("Input health details to assess diabetes risk and ask questions to AI about health and lifestyle.")

# ======== SIDEBAR FOR USER INPUT ========
st.sidebar.header("📋 Enter Your Health Details")
Pregnancies = st.sidebar.number_input('🤰 Pregnancies', min_value=0, max_value=20, step=1)
Glucose = st.sidebar.number_input('🩸 Glucose Level', min_value=0, max_value=300, step=1)
BloodPressure = st.sidebar.number_input('💓 Blood Pressure', min_value=0, max_value=200, step=1)
SkinThickness = st.sidebar.number_input('📏 Skin Thickness', min_value=0, max_value=100, step=1)
Insulin = st.sidebar.number_input('💉 Insulin Level', min_value=0, max_value=900, step=1)
BMI = st.sidebar.number_input('⚖️ BMI', min_value=0.0, max_value=60.0, step=0.1)
DiabetesPedigreeFunction = st.sidebar.number_input('🧬 Diabetes Pedigree Function', min_value=0.000, max_value=2.500, step=0.001, format="%.3f")
Age = st.sidebar.number_input('🎂 Age', min_value=0, max_value=120, step=1)

# ======== PREDICT ON BUTTON CLICK ========
if st.sidebar.button('💡 Get Diabetes Test Result'):
    input_data = [Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age]

    if all(val == 0 for val in input_data):
        st.warning("⚠️ Please enter valid health values. All values cannot be zero.")
    else:
        with st.spinner('🔎 Analyzing your inputs...'):
            time.sleep(1)

        is_diabetic, health_score = diabetes_prediction(input_data)
        status = get_health_status_text(health_score)

        st.subheader(f"🏥 Your Health Score: {health_score}/10 → **{status}**")

        if is_diabetic:
            st.error("🚨 Based on the analysis, the person is **Diabetic**.")
            st.markdown(get_diet_chart())
        else:
            st.success("✅ Based on the analysis, the person is **Not Diabetic**.")

# ======== GEMINI CHAT SECTION ========
st.markdown("---")
st.header("💬 SwasthaGPT")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_input = st.text_input("🗣️ You:", placeholder="Ask anything about diabetes, diet, exercise...")

if user_input:
    with st.spinner("🤖 Thinking..."):
        try:
            response = gemini_model.generate_content(user_input)
            answer = response.text
        except Exception as e:
            answer = f"⚠️ Gemini Error: {e}"

        st.session_state.chat_history.append(("🧑 You", user_input))
        st.session_state.chat_history.append(("🤖 Gemini", answer))

# ======== DISPLAY CHAT ========
for sender, message in st.session_state.chat_history:
    st.markdown(f"**{sender}:** {message}")