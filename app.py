"""
Loan Sanction Prediction — Streamlit App
==========================================
Run:  streamlit run app.py
"""

import os
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from tensorflow import keras

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Sanction Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main header */
    .main-header {
        background: linear-gradient(135deg, #1a237e 0%, #0d47a1 50%, #1565c0 100%);
        padding: 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(13,71,161,0.3);
    }
    .main-header h1 { color: white; font-size: 2.4rem; margin: 0; }
    .main-header p  { color: #90caf9; margin: 0.4rem 0 0; font-size: 1.05rem; }

    /* Result cards */
    .result-approved {
        background: linear-gradient(135deg, #1b5e20, #2e7d32);
        color: white; padding: 1.8rem; border-radius: 16px;
        text-align: center; font-size: 1.6rem; font-weight: 700;
        box-shadow: 0 8px 24px rgba(46,125,50,0.4);
    }
    .result-rejected {
        background: linear-gradient(135deg, #b71c1c, #c62828);
        color: white; padding: 1.8rem; border-radius: 16px;
        text-align: center; font-size: 1.6rem; font-weight: 700;
        box-shadow: 0 8px 24px rgba(198,40,40,0.4);
    }

    /* Metric cards */
    .metric-card {
        background: #f0f4ff; border-left: 4px solid #1565c0;
        padding: 1rem 1.2rem; border-radius: 10px; margin: 0.4rem 0;
    }
    .metric-label { color: #555; font-size: 0.85rem; }
    .metric-value { color: #1a237e; font-size: 1.3rem; font-weight: 700; }

    /* Sidebar */
    .sidebar-title {
        font-size: 1.1rem; font-weight: 700;
        color: #1565c0; margin-bottom: 0.6rem;
    }

    /* Probability bar */
    .prob-container { margin: 1rem 0; }
    .prob-bar-bg {
        background: #e3e8ff; border-radius: 999px;
        height: 20px; position: relative; overflow: hidden;
    }
    .prob-bar-fill {
        height: 100%; border-radius: 999px;
        transition: width 0.6s ease;
    }

    /* Info box */
    .info-box {
        background: #e8f4fd; border: 1px solid #90caf9;
        border-radius: 10px; padding: 1rem 1.2rem; margin: 1rem 0;
        font-size: 0.9rem; color: #1a237e;
    }

    /* Factor badge */
    .factor-positive { background:#e8f5e9; color:#2e7d32; padding:0.2rem 0.7rem;
                       border-radius:999px; font-size:0.82rem; margin:0.2rem; display:inline-block; }
    .factor-negative { background:#ffebee; color:#c62828; padding:0.2rem 0.7rem;
                       border-radius:999px; font-size:0.82rem; margin:0.2rem; display:inline-block; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Load model & artifacts
# ══════════════════════════════════════════════════════════════════════════════

ARTIFACTS_DIR = "artifacts"

@st.cache_resource(show_spinner="Loading model …")
def load_artifacts():
    model    = keras.models.load_model(os.path.join(ARTIFACTS_DIR, "loan_model.keras"))
    scaler   = joblib.load(os.path.join(ARTIFACTS_DIR, "scaler.pkl"))
    encoders = joblib.load(os.path.join(ARTIFACTS_DIR, "encoders.pkl"))
    config   = joblib.load(os.path.join(ARTIFACTS_DIR, "config.pkl"))
    return model, scaler, encoders, config

try:
    model, scaler, encoders, config = load_artifacts()
    THRESHOLD = config.get("threshold", 0.5)
    MODEL_LOADED = True
except Exception as e:
    MODEL_LOADED = False
    LOAD_ERROR   = str(e)


# ══════════════════════════════════════════════════════════════════════════════
# Preprocessing
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_input(data: dict, encoders, scaler) -> np.ndarray:
    df = pd.DataFrame([data])

    # Feature engineering
    df["TotalIncome"]         = df["ApplicantIncome"] + df["CoapplicantIncome"]
    df["EMI"]                 = df["LoanAmount"] / max(df["Loan_Amount_Term"].values[0], 1)
    df["IncomePerLoanAmount"] = df["TotalIncome"] / (df["LoanAmount"] + 1)
    df["LogTotalIncome"]      = np.log1p(df["TotalIncome"])
    df["LogLoanAmount"]       = np.log1p(df["LoanAmount"])
    df["DebtToIncome"]        = df["LoanAmount"] / (df["TotalIncome"] + 1)

    # Encode
    cat_cols = ["Gender", "Married", "Education", "Self_Employed", "Property_Area"]
    for col in cat_cols:
        df[col] = encoders[col].transform(df[col].astype(str))

    df["Dependents"] = pd.to_numeric(df["Dependents"], errors="coerce").fillna(0)

    feature_order = [
        "Gender", "Married", "Dependents", "Education", "Self_Employed",
        "ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term",
        "Credit_History", "Property_Area",
        "TotalIncome", "EMI", "IncomePerLoanAmount",
        "LogTotalIncome", "LogLoanAmount", "DebtToIncome",
    ]
    df = df[feature_order]
    return scaler.transform(df)


# ══════════════════════════════════════════════════════════════════════════════
# Helper
# ══════════════════════════════════════════════════════════════════════════════

def probability_bar(prob: float, label: str, color: str):
    pct = prob * 100
    st.markdown(f"""
    <div class="prob-container">
      <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
        <span style="font-size:0.9rem; color:#555;">{label}</span>
        <span style="font-weight:700; color:{color};">{pct:.1f}%</span>
      </div>
      <div class="prob-bar-bg">
        <div class="prob-bar-fill" style="width:{pct:.1f}%; background:{color};"></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

def factor_badge(text: str, positive: bool):
    cls = "factor-positive" if positive else "factor-negative"
    return f'<span class="{cls}">{"✔" if positive else "✖"} {text}</span>'


# ══════════════════════════════════════════════════════════════════════════════
# UI
# ══════════════════════════════════════════════════════════════════════════════

# Header
st.markdown("""
<div class="main-header">
  <h1>🏦 Loan Sanction Predictor</h1>
  <p>Deep Learning · TensorFlow / Keras · Binary Classification</p>
</div>
""", unsafe_allow_html=True)

if not MODEL_LOADED:
    st.error(f"❌ Could not load model artifacts from `{ARTIFACTS_DIR}/`")
    st.info("Run `python loan_deep_learning.py` first to train and save the model.")
    st.code(LOAD_ERROR)
    st.stop()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-title">📋 Applicant Details</div>',
                unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("**👤 Personal Info**")
    gender       = st.selectbox("Gender",        ["Male", "Female"])
    married      = st.selectbox("Married",       ["Yes", "No"])
    dependents   = st.selectbox("Dependents",    [0, 1, 2, 3])
    education    = st.selectbox("Education",     ["Graduate", "Not Graduate"])
    self_employed= st.selectbox("Self Employed", ["No", "Yes"])

    st.markdown("---")
    st.markdown("**💰 Financial Details**")
    applicant_income   = st.number_input("Applicant Income (₹/month)",
                                          min_value=0, max_value=100_000,
                                          value=5_000, step=500)
    coapplicant_income = st.number_input("Co-applicant Income (₹/month)",
                                          min_value=0, max_value=50_000,
                                          value=0, step=500)
    loan_amount        = st.number_input("Loan Amount (₹ thousands)",
                                          min_value=1, max_value=700,
                                          value=150, step=5)
    loan_term          = st.selectbox("Loan Term (months)",
                                       [12, 36, 60, 84, 120, 180, 240, 300, 360, 480])
    credit_history     = st.selectbox("Credit History",
                                       [1, 0],
                                       format_func=lambda x: "Good (1)" if x else "Bad (0)")
    property_area      = st.selectbox("Property Area",
                                       ["Urban", "Semiurban", "Rural"])

    st.markdown("---")
    predict_btn = st.button("🔍 Predict Loan Status", use_container_width=True,
                             type="primary")


# ── Main panel ────────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1.1, 1])

with col_left:
    st.subheader("📊 Applicant Summary")

    total_income = applicant_income + coapplicant_income
    emi          = loan_amount / max(loan_term, 1)
    dti          = loan_amount / (total_income + 1)

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Total Monthly Income</div>
          <div class="metric-value">₹ {total_income:,}</div>
        </div>""", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Estimated Monthly EMI</div>
          <div class="metric-value">₹ {emi:,.1f}K</div>
        </div>""", unsafe_allow_html=True)
    with r1c2:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Loan Amount</div>
          <div class="metric-value">₹ {loan_amount}K</div>
        </div>""", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Debt-to-Income Ratio</div>
          <div class="metric-value">{dti:.3f}</div>
        </div>""", unsafe_allow_html=True)

    # Risk factors
    st.markdown("**📌 Key Risk Factors**")
    factors_html = ""
    factors_html += factor_badge("Good Credit History",     credit_history == 1)
    factors_html += factor_badge("Graduate",                education == "Graduate")
    factors_html += factor_badge("Married Applicant",       married == "Yes")
    factors_html += factor_badge("Co-applicant Income",     coapplicant_income > 0)
    factors_html += factor_badge("Semiurban / Urban Area",  property_area in ["Semiurban", "Urban"])
    factors_html += factor_badge("Low Debt-to-Income",      dti < 0.5)
    st.markdown(factors_html, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="info-box">
      <b>ℹ️ Model Info</b><br>
      Architecture: DNN (128→64→32) with BatchNorm & Dropout<br>
      Framework: TensorFlow / Keras<br>
      Decision Threshold: {THRESHOLD:.4f}
    </div>
    """, unsafe_allow_html=True)


with col_right:
    st.subheader("🎯 Prediction Result")

    if predict_btn:
        input_data = {
            "Gender":            gender,
            "Married":           married,
            "Dependents":        dependents,
            "Education":         education,
            "Self_Employed":     self_employed,
            "ApplicantIncome":   applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount":        loan_amount,
            "Loan_Amount_Term":  loan_term,
            "Credit_History":    credit_history,
            "Property_Area":     property_area,
        }

        with st.spinner("Running DNN inference …"):
            try:
                X_input = preprocess_input(input_data, encoders, scaler)
                prob    = float(model.predict(X_input, verbose=0).flatten()[0])
                approved = prob >= THRESHOLD

                if approved:
                    st.markdown(f"""
                    <div class="result-approved">
                      ✅ LOAN APPROVED<br>
                      <span style="font-size:1rem; font-weight:400;">
                        Confidence: {prob*100:.1f}%
                      </span>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-rejected">
                      ❌ LOAN REJECTED<br>
                      <span style="font-size:1rem; font-weight:400;">
                        Approval Probability: {prob*100:.1f}%
                      </span>
                    </div>""", unsafe_allow_html=True)

                st.markdown("---")
                st.markdown("**Approval Probability Breakdown**")
                probability_bar(prob,       "Approval Probability", "#2e7d32")
                probability_bar(1 - prob,   "Rejection Probability", "#c62828")

                # Confidence tier
                st.markdown("**Confidence Level**")
                conf = max(prob, 1 - prob)
                if conf >= 0.85:
                    tier, tier_color = "Very High ⭐⭐⭐", "#1b5e20"
                elif conf >= 0.70:
                    tier, tier_color = "High ⭐⭐", "#388e3c"
                elif conf >= 0.55:
                    tier, tier_color = "Moderate ⭐", "#f57f17"
                else:
                    tier, tier_color = "Low ⚠️", "#b71c1c"

                st.markdown(f"""
                <div style="background:#f5f5f5; border-radius:10px;
                            padding:0.8rem 1rem; margin-top:0.5rem;">
                  <span style="color:{tier_color}; font-weight:700; font-size:1.1rem;">
                    {tier}
                  </span><br>
                  <span style="font-size:0.85rem; color:#666;">
                    Raw score: {prob:.6f}  |  Threshold: {THRESHOLD:.4f}
                  </span>
                </div>""", unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Prediction error: {e}")
    else:
        st.markdown("""
        <div style="text-align:center; padding:3rem 1rem; color:#888;">
          <div style="font-size:3rem;">🏦</div>
          <div style="font-size:1.1rem; margin-top:1rem;">
            Fill in the applicant details<br>in the sidebar and click<br>
            <b>Predict Loan Status</b>
          </div>
        </div>
        """, unsafe_allow_html=True)


# ── Batch Prediction ──────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("📂 Batch Prediction")

with st.expander("Upload a CSV for bulk predictions"):
    uploaded = st.file_uploader("Upload CSV (same columns as test set)", type=["csv"])
    if uploaded:
        try:
            batch_df = pd.read_csv(uploaded)
            loan_ids = batch_df.get("Loan_ID", pd.Series(range(len(batch_df))))
            batch_proc, _, _ = __import__("loan_deep_learning").preprocess(
                batch_df, is_train=False, encoders=encoders, scaler=scaler)
            X_batch  = batch_proc.values
            probs    = model.predict(X_batch, verbose=0).flatten()
            preds    = (probs >= THRESHOLD).astype(int)
            labels   = ["Approved" if p else "Rejected" for p in preds]

            results_df = pd.DataFrame({
                "Loan_ID":     loan_ids,
                "Prediction":  labels,
                "Probability": np.round(probs, 4),
            })
            st.dataframe(results_df, use_container_width=True)

            csv = results_df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Predictions CSV", csv,
                               "batch_predictions.csv", "text/csv")
        except Exception as e:
            st.error(f"Batch prediction error: {e}")


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#888; font-size:0.85rem; padding:1rem 0;">
  🏦 Loan Sanction Predictor &nbsp;|&nbsp;
  Deep Learning · TensorFlow / Keras &nbsp;|&nbsp;
  Built with ❤️ using Streamlit
</div>
""", unsafe_allow_html=True)
