"""
app.py
------
Streamlit dashboard for the Machine Learning-Based Fraud Detection
System. Loads the artifacts produced by train_model.py and lets a
user enter transaction details to get a live fraud prediction.

Run:
    streamlit run app.py
"""

import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_FILES = {
    "model": "fraud_model.pkl",
    "encoder": "encoder.pkl",
    "imputer": "imputer.pkl",
    "features": "features.pkl",
}

CATEGORICAL_COLUMNS = ["Transaction_Type", "Device_Used", "Location", "Payment_Method"]
NUMERIC_COLUMNS = [
    "User_ID",
    "Transaction_Amount",
    "Time_of_Transaction",
    "Previous_Fraudulent_Transactions",
    "Account_Age",
    "Number_of_Transactions_Last_24H",
]

TRANSACTION_TYPES = [
    "ATM Withdrawal",
    "Bill Payment",
    "POS Payment",
    "Bank Transfer",
    "Online Purchase",
]
DEVICES = ["Mobile", "Desktop", "Tablet", "Unknown Device"]
LOCATIONS = [
    "New York",
    "San Francisco",
    "Chicago",
    "Boston",
    "Houston",
    "Miami",
    "Los Angeles",
    "Seattle",
]
PAYMENT_METHODS = ["Debit Card", "Credit Card", "UPI", "Net Banking", "Invalid Method"]

# --------------------------------------------------------------------------
# Custom styling
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #6a11cb 0%, #2575fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .subtitle {
        font-size: 1.05rem;
        color: #8a8a8a;
        margin-top: 0;
        margin-bottom: 1.5rem;
    }
    .result-card-fraud {
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(90deg, rgba(255,75,75,0.15), rgba(255,75,75,0.05));
        border: 1px solid rgba(255,75,75,0.4);
    }
    .result-card-genuine {
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(90deg, rgba(46,204,113,0.15), rgba(46,204,113,0.05));
        border: 1px solid rgba(46,204,113,0.4);
    }
    section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(128,128,128,0.2);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Artifact loading (cached)
# --------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    missing = [name for name, path in MODEL_FILES.items() if not os.path.exists(path)]
    if missing:
        return None, missing

    model = joblib.load(MODEL_FILES["model"])
    encoders = joblib.load(MODEL_FILES["encoder"])
    imputer = joblib.load(MODEL_FILES["imputer"])
    features = joblib.load(MODEL_FILES["features"])
    return {"model": model, "encoders": encoders, "imputer": imputer, "features": features}, []


artifacts, missing_files = load_artifacts()

# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = pd.DataFrame(
        columns=[
            "Timestamp",
            "User_ID",
            "Transaction_Amount",
            "Transaction_Type",
            "Device_Used",
            "Location",
            "Payment_Method",
            "Prediction",
            "Fraud_Probability_%",
        ]
    )

# --------------------------------------------------------------------------
# Sidebar navigation
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 💳 FraudGuard AI")
    st.caption("Company logo placeholder")
    st.markdown("---")
    page = st.radio("Navigate", ["🔍 Predict", "📊 History", "ℹ️ About"])
    st.markdown("---")
    if artifacts is not None:
        st.success("Model artifacts loaded")
    else:
        st.error("Model artifacts missing")
    st.caption("Dark mode follows your Streamlit theme settings.")

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.markdown('<p class="main-title">💳 Fraud Detection System</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Machine Learning Based Fraud Prediction Using Random Forest</p>',
    unsafe_allow_html=True,
)

if artifacts is None:
    st.error(
        "Required model files are missing: "
        + ", ".join(missing_files)
        + ". Please run `python train_model.py` first to generate them."
    )
    st.stop()

model = artifacts["model"]
encoders = artifacts["encoders"]
imputer = artifacts["imputer"]
feature_order = artifacts["features"]

# --------------------------------------------------------------------------
# Helper functions
# --------------------------------------------------------------------------
def safe_label_encode(value: str, column: str) -> int:
    """Encode a categorical value, falling back gracefully for unseen values."""
    encoder = encoders[column]
    if value in encoder.classes_:
        return int(encoder.transform([value])[0])
    # Unseen category: fall back to the most frequent known class (index 0)
    st.warning(
        f"'{value}' was not seen during training for '{column}'. "
        "Using the closest known category instead."
    )
    return 0


def build_feature_row(inputs: dict) -> pd.DataFrame:
    """Build a single-row DataFrame arranged exactly as features.pkl expects."""
    row = {
        "User_ID": inputs["user_id"],
        "Transaction_Amount": inputs["amount"],
        "Transaction_Type": inputs["txn_type"],
        "Time_of_Transaction": inputs["time"],
        "Device_Used": inputs["device"],
        "Location": inputs["location"],
        "Previous_Fraudulent_Transactions": inputs["prev_fraud"],
        "Account_Age": inputs["account_age"],
        "Number_of_Transactions_Last_24H": inputs["txn_24h"],
        "Payment_Method": inputs["payment_method"],
    }
    df_row = pd.DataFrame([row])

    # Numeric imputation (in case of blank/NaN numeric inputs)
    df_row[NUMERIC_COLUMNS] = imputer.transform(df_row[NUMERIC_COLUMNS])

    # Categorical encoding
    for col in CATEGORICAL_COLUMNS:
        df_row[col] = safe_label_encode(str(df_row[col].iloc[0]), col)

    # Arrange columns exactly as during training
    df_row = df_row[feature_order]
    return df_row


# --------------------------------------------------------------------------
# Predict page
# --------------------------------------------------------------------------
if page == "🔍 Predict":
    col_left, col_right = st.columns([1.1, 1])

    with col_left:
        st.subheader("Transaction Details")

        with st.form("prediction_form"):
            c1, c2 = st.columns(2)
            with c1:
                user_id = st.number_input("User ID", min_value=0, step=1, value=1000)
                amount = st.number_input(
                    "Transaction Amount ($)", min_value=0.0, step=10.0, value=100.0
                )
                txn_type = st.selectbox("Transaction Type", TRANSACTION_TYPES)
                time_val = st.slider("Time of Transaction (hour, 0-23)", 0, 23, 12)
                device = st.selectbox("Device Used", DEVICES)
            with c2:
                location = st.selectbox("Location", LOCATIONS)
                prev_fraud = st.number_input(
                    "Previous Fraudulent Transactions", min_value=0, step=1, value=0
                )
                account_age = st.number_input(
                    "Account Age (days)", min_value=0, step=1, value=365
                )
                txn_24h = st.number_input(
                    "Number of Transactions in Last 24H", min_value=0, step=1, value=1
                )
                payment_method = st.selectbox("Payment Method", PAYMENT_METHODS)

            submitted = st.form_submit_button("🔎 Predict Fraud", use_container_width=True)

        if submitted:
            errors = []
            if amount <= 0:
                errors.append("Transaction Amount must be greater than 0.")
            if account_age < 0:
                errors.append("Account Age cannot be negative.")

            if errors:
                for e in errors:
                    st.error(e)
            else:
                inputs = {
                    "user_id": user_id,
                    "amount": amount,
                    "txn_type": txn_type,
                    "time": time_val,
                    "device": device,
                    "location": location,
                    "prev_fraud": prev_fraud,
                    "account_age": account_age,
                    "txn_24h": txn_24h,
                    "payment_method": payment_method,
                }

                try:
                    feature_row = build_feature_row(inputs)
                    prediction = model.predict(feature_row)[0]
                    probabilities = model.predict_proba(feature_row)[0]
                    fraud_prob = probabilities[1] * 100
                    genuine_prob = probabilities[0] * 100

                    with col_right:
                        st.subheader("Prediction Result")
                        if prediction == 1:
                            st.markdown(
                                f"""
                                <div class="result-card-fraud">
                                <h3>⚠ Fraudulent Transaction Detected</h3>
                                <p>Fraud Probability: <b>{fraud_prob:.2f}%</b></p>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            st.progress(min(int(fraud_prob), 100))
                        else:
                            st.markdown(
                                f"""
                                <div class="result-card-genuine">
                                <h3>✅ Genuine Transaction</h3>
                                <p>Confidence: <b>{genuine_prob:.2f}%</b></p>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            st.progress(min(int(genuine_prob), 100))

                        m1, m2, m3 = st.columns(3)
                        m1.metric("Fraud Probability", f"{fraud_prob:.1f}%")
                        m2.metric("Genuine Probability", f"{genuine_prob:.1f}%")
                        m3.metric(
                            "Risk Level",
                            "High" if fraud_prob > 60 else ("Medium" if fraud_prob > 30 else "Low"),
                        )

                    new_entry = pd.DataFrame(
                        [
                            {
                                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "User_ID": user_id,
                                "Transaction_Amount": amount,
                                "Transaction_Type": txn_type,
                                "Device_Used": device,
                                "Location": location,
                                "Payment_Method": payment_method,
                                "Prediction": "Fraudulent" if prediction == 1 else "Genuine",
                                "Fraud_Probability_%": round(fraud_prob, 2),
                            }
                        ]
                    )
                    st.session_state.history = pd.concat(
                        [new_entry, st.session_state.history], ignore_index=True
                    )

                except Exception as exc:  # noqa: BLE001
                    st.error(f"Something went wrong while predicting: {exc}")

# --------------------------------------------------------------------------
# History page
# --------------------------------------------------------------------------
elif page == "📊 History":
    st.subheader("Prediction History")

    if st.session_state.history.empty:
        st.info("No predictions yet. Go to the Predict page to get started.")
    else:
        h = st.session_state.history
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Predictions", len(h))
        c2.metric("Flagged Fraudulent", int((h["Prediction"] == "Fraudulent").sum()))
        c3.metric("Flagged Genuine", int((h["Prediction"] == "Genuine").sum()))

        st.dataframe(h, use_container_width=True)

        csv = h.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download History as CSV",
            data=csv,
            file_name="prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )

        if st.button("🗑️ Clear History"):
            st.session_state.history = st.session_state.history.iloc[0:0]
            st.rerun()

# --------------------------------------------------------------------------
# About page
# --------------------------------------------------------------------------
else:
    st.subheader("About This System")
    st.write(
        "This dashboard uses a Random Forest classifier trained on transaction "
        "features (amount, type, device, location, account age, prior fraud "
        "history, and recent transaction frequency) to flag potentially "
        "fraudulent transactions in real time."
    )
    st.markdown("**Technologies used:** Python, Streamlit, Scikit-learn, Pandas, NumPy, Joblib")
    st.info(
        "This model is trained on real transaction labels. As with any "
        "fraud model, monitor performance over time and retrain "
        "periodically as fraud patterns evolve."
    )
