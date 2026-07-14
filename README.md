# 💳 Fraud Detection System

A Machine Learning-based fraud detection system built with **Python**,
**Scikit-learn**, and **Streamlit**. It trains a Random Forest
classifier on transaction data and serves live predictions through an
interactive web dashboard.

> ⚠ **Performance note:** The bundled `fraud.csv` has real labels
> (4.9% fraud rate), and the model trains successfully end-to-end.
> However, on this data a stock Random Forest gets weak fraud-catching
> performance (Precision ≈ 7%, Recall ≈ 5%, F1 ≈ 0.06) — accuracy
> looks high (~92%) only because fraud is rare, not because the model
> is actually good at finding it. Treat this as a working pipeline to
> build on, not a production-ready detector. See "Future
> Enhancements" for ways to improve it (class rebalancing, feature
> engineering, threshold tuning, alternative models).

## Project Description

This project predicts whether a transaction is fraudulent based on:

- Transaction amount, type, and time
- Device used and location
- Payment method
- Account age
- Previous fraudulent transactions on the account
- Number of transactions in the last 24 hours

The model is a `RandomForestClassifier` (200 trees, max depth 10,
balanced class weights) trained with an 80/20 train-test split.

## Installation

```bash
# 1. Create and activate a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

## How to Train the Model

```bash
python train_model.py
```

This will:
1. Load `fraud.csv`
2. Drop `Transaction_ID`
3. Impute missing numeric values (median strategy)
4. Label-encode categorical columns
5. Train the Random Forest classifier
6. Print Accuracy, Precision, Recall, F1 score, and the confusion matrix
7. Save `fraud_model.pkl`, `encoder.pkl`, `imputer.pkl`, `features.pkl`

## How to Run the Application

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`)
in your browser.

## Using the Dashboard

1. Go to the **🔍 Predict** page.
2. Fill in the transaction details.
3. Click **Predict Fraud**.
4. View the result (Fraudulent / Genuine) with the probability.
5. Check the **📊 History** page to see all past predictions and
   download them as CSV.

## Example Screenshots

_Add screenshots of the Predict and History pages here after running
the app locally._

## Technologies Used

- Python 3.10+
- Pandas / NumPy
- Scikit-learn (RandomForestClassifier, LabelEncoder, SimpleImputer)
- Streamlit
- Joblib

## Future Enhancements

- Improve fraud recall/precision: try SMOTE/undersampling, gradient
  boosting models (XGBoost/LightGBM), engineered features (e.g.
  transaction velocity, amount z-score per user), and probability
  threshold tuning instead of the default 0.5 cutoff
- Add model versioning and periodic retraining
- Add SHAP-based explainability for individual predictions
- Support batch predictions via CSV upload
- Add authentication for the dashboard
- Deploy to Streamlit Community Cloud / Docker
