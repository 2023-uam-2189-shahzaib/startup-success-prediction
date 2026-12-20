# Startup Success Prediction System

A Streamlit machine learning web application that predicts startup **revenue** (regression) and **outcome** (`Acquisition`, `Failure`, or `IPO` classification), explains predictions with **SHAP**, and generates **AI business analysis** using Groq (`llama-3.3-70b-versatile`).

## Tech Stack

- **Python** & **Streamlit**
- **Data & ML**: `pandas`, `joblib`, `scikit-learn` (`.pkl` models & scaler)
- **Explainable AI**: `shap`, `matplotlib`
- **LLM Analysis**: `groq` (`llama-3.3-70b-versatile`)

## Files

- `app.py` — Streamlit web application
- `Startup_Project_Cleaned_Colab_(1) (2).ipynb` — Model training & experimentation notebook
- `startup_success_dataset.csv` — Dataset
- `revenue_prediction_model (1).pkl`, `startup_outcome_model (1).pkl`, `scaler (1).pkl`, `feature_columns.pkl`, `shap_background_data.pkl` — Saved model artifacts *(note: rename the ` (1)` files to match the filenames expected by `app.py` before running)*
- `.env.example` — Environment variable template

## Setup & Run

1. Install dependencies:
   ```bash
   pip install streamlit pandas joblib scikit-learn shap matplotlib groq
   ```
2. Set your Groq API key via environment variable (or `.streamlit/secrets.toml`):
   ```bash
   # PowerShell
   $env:GROQ_API_KEY="your_groq_api_key_here"

   # macOS/Linux
   export GROQ_API_KEY="your_groq_api_key_here"
   ```
3. Ensure the `.pkl` filenames in the folder match the names loaded in `app.py`.
4. Run the app:
   ```bash
   streamlit run app.py
   ```
