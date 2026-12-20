
import streamlit as st
import pandas as pd
import joblib
from groq import Groq
import os
import shap # Import shap
import matplotlib.pyplot as plt # Import matplotlib

# Load Groq API key securely from environment variable (or Streamlit secrets)
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    try:
        groq_api_key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        groq_api_key = None

if not groq_api_key:
    st.error("GROQ_API_KEY is not set. Set it as an environment variable or in Streamlit secrets.")
    st.stop()

client = Groq(api_key=groq_api_key)

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Startup Success Prediction",
    page_icon="🚀",
    layout="wide"
)

# -----------------------------
# Title
# -----------------------------
st.title("🚀 Startup Success Prediction System")
st.write("Predict Startup Revenue, Outcome and Get AI Business Analysis")

# -----------------------------
# Load Models and SHAP Data
# -----------------------------
# Check if models exist before loading
if not os.path.exists("revenue_prediction_model.pkl") or \
   not os.path.exists("startup_outcome_model.pkl") or \
   not os.path.exists("scaler.pkl") or \
   not os.path.exists("feature_columns.pkl") or \
   not os.path.exists("shap_background_data.pkl"):
    st.error("Model or SHAP data files not found. Please ensure all required .pkl files are in the same directory.")
    st.stop() # Stop the app if files are missing

reg_model = joblib.load("revenue_prediction_model.pkl")
clf_model = joblib.load("startup_outcome_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")
shap_background_data = joblib.load("shap_background_data.pkl")

st.success("✅ Models and SHAP data Loaded Successfully")

# Convert shap_background_data (NumPy array) to a DataFrame for the SHAP explainer
# This ensures the explainer has column names matching the original data.
shap_background_df = pd.DataFrame(shap_background_data, columns=feature_columns)

# -----------------------------
# User Inputs
# -----------------------------
st.header("Enter Startup Details")

funding_rounds = st.number_input("Funding Rounds", min_value=0, value=4)

founder_experience = st.number_input(
    "Founder Experience (Years)",
    min_value=0,
    value=12
)

traction = st.number_input(
    "Product Traction (Users)",
    min_value=0,
    value=500000
)

burn_rate = st.number_input(
    "Burn Rate (Million)",
    min_value=0.0,
    value=15.0
)

investor = st.selectbox(
    "Investor Type",
    ["none", "tier1_vc", "tier2_vc"]
)

sector = st.selectbox(
    "Sector",
    [
        "AI",
        "Climate",
        "Crypto",
        "Ecommerce",
        "Fintech",
        "Health",
        "SaaS"
    ]
)

background = st.selectbox(
    "Founder Background",
    [
        "academic",
        "first_time",
        "ex_bigtech",
        "serial_founder"
    ]
)

# Note: market_size and team_size were missing from the Streamlit UI inputs
# Adding them back here based on their presence in the original `sample` DataFrame construction.
market_size = st.number_input("Market Size (Billion)", min_value=0.0, value=48.0)
team_size = st.number_input("Team Size", min_value=1, value=150)

if st.button("Predict Startup"):
    # Create Input Data DataFrame for a single sample
    sample = pd.DataFrame({
        "funding_rounds":[funding_rounds],
        "founder_experience_years":[founder_experience],
        "team_size":[team_size],
        "market_size_billion":[market_size],
        "product_traction_users":[traction],
        "burn_rate_million":[burn_rate],

        # Investor type one-hot encoding
        "investor_type_none":[1 if investor=="none" else 0],
        "investor_type_tier1_vc":[1 if investor=="tier1_vc" else 0],
        "investor_type_tier2_vc":[1 if investor=="tier2_vc" else 0],
        # 'investor_type_angel' is dropped as `drop_first=True` was used during training

        # Sector one-hot encoding
        "sector_Climate":[1 if sector=="Climate" else 0],
        "sector_Crypto":[1 if sector=="Crypto" else 0],
        "sector_Ecommerce":[1 if sector=="Ecommerce" else 0],
        "sector_Fintech":[1 if sector=="Fintech" else 0],
        "sector_Health":[1 if sector=="Health" else 0],
        "sector_SaaS":[1 if sector=="SaaS" else 0],
        # 'sector_AI' was dropped

        # Founder background one-hot encoding
        "founder_background_ex_bigtech":[1 if background=="ex_bigtech" else 0],
        "founder_background_first_time":[1 if background=="first_time" else 0],
        "founder_background_serial_founder":[1 if background=="serial_founder" else 0]
        # 'founder_background_academic' was dropped

    }, columns=feature_columns) # Ensure order and presence of all columns used in training

    # Scale Input
    sample_scaled = scaler.transform(sample)

    # Revenue Prediction
    predicted_revenue = reg_model.predict(sample_scaled)

    # Startup Outcome Prediction
    # IMPORTANT: Use sample_scaled for prediction as the model was trained on scaled data
    predicted_outcome = clf_model.predict(sample_scaled)

    labels = {
        0:"Acquisition",
        1:"Failure",
        2:"IPO"
    }

    st.subheader("Predicted Revenue")
    st.write(f"${predicted_revenue[0]:,.2f}")

    st.subheader("Startup Outcome")
    st.write(labels[predicted_outcome[0]])

    st.subheader("🤖 AI Business Analysis")

    # Construct the prompt for the AI analysis
    analysis_prompt = f"""
You are an AI Startup Business Consultant.

Startup Details:
- Funding Rounds: {funding_rounds}
- Founder Experience: {founder_experience} years
- Team Size: {team_size}
- Market Size: {market_size} Billion
- Product Traction: {traction} users
- Burn Rate: {burn_rate} Million
- Predicted Revenue: {predicted_revenue[0]:,.2f}
- Predicted Outcome: {labels[predicted_outcome[0]]}
- Investor Type: {investor}
- Sector: {sector}
- Founder Background: {background}

Analyze this startup and provide:
1. Startup Summary
2. Strengths
3. Weaknesses
4. Investment Recommendation
5. Growth Suggestions
"""

    chat = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": analysis_prompt
            }
        ]
    )

    st.markdown(chat.choices[0].message.content)

    st.subheader("📊 Explainable AI (SHAP)")

    # Initialize SHAP explainer with the regression model and the background data (DataFrame)
    explainer = shap.Explainer(reg_model, shap_background_df)

    # Convert the single sample_scaled (NumPy array) back to DataFrame for SHAP
    # This is important for SHAP to correctly associate feature names.
    sample_scaled_df = pd.DataFrame(sample_scaled, columns=feature_columns)

    # Calculate SHAP values for the current user input
    shap_values = explainer(sample_scaled_df)

    # Create and display the waterfall plot
    fig = plt.figure(figsize=(10,5))
    shap.plots.waterfall(shap_values[0], show=False)

    st.pyplot(fig)

    plt.close()
