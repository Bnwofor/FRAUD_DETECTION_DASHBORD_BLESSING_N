import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import plotly.graph_objects as go

# Load model, scaler, dataset
model = joblib.load("fraud_detection_model.pkl")
scaler = joblib.load("scaler.pkl")
data = pd.read_csv("creditcard_sample.csv")

X = data.drop(columns="Class")
y = data["Class"]

# Page config
st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")

# =========================
# SIDEBAR (FILTERS)
# =========================
st.sidebar.title("🔍 Filter & Input")

# Amount input
amount = st.sidebar.slider("Transaction Amount", 0.0, float(data["Amount"].max()), 100.0)

# Filters
show_fraud_only = st.sidebar.checkbox("Show Fraud Only")
show_legit_only = st.sidebar.checkbox("Show Legit Only")

# Initialize filtered data
filtered_data = data.copy()

if show_fraud_only and show_legit_only:
    st.sidebar.warning("Select only one filter")
elif show_fraud_only:
    filtered_data = filtered_data[filtered_data["Class"] == 1]
elif show_legit_only:
    filtered_data = filtered_data[filtered_data["Class"] == 0]

# Prevent empty dataset crash
if len(filtered_data) == 0:
    st.warning("No data available for selected filter")
    st.stop()

# =========================
# MAIN DASHBOARD
# =========================
st.title("📊 Credit Card Fraud Detection Dashboard")

# Metrics
col1, col2, col3 = st.columns(3)

col1.metric("Total Transactions", len(filtered_data))
col2.metric("Fraud Cases", int(filtered_data["Class"].sum()))
col3.metric(
    "Fraud %",
    f"{(filtered_data['Class'].sum()/len(filtered_data))*100:.2f}%"
)

# =========================
# CHARTS
# =========================
col4, col5 = st.columns(2)

# Fraud distribution
with col4:
    st.subheader("Fraud vs Legit")
    fig1, ax1 = plt.subplots()
    filtered_data["Class"].value_counts().plot(kind="bar", ax=ax1)
    st.pyplot(fig1)

# Amount distribution
with col5:
    st.subheader("Amount Distribution")
    fig2, ax2 = plt.subplots()
    filtered_data["Amount"].hist(bins=50, ax=ax2)
    st.pyplot(fig2)

# =========================
# PREDICTION (AUTO)
# =========================
st.subheader("🎯 Fraud Prediction")

# Ensure filtered_data is valid
if "Class" in filtered_data.columns:
    sample_source = filtered_data.drop(columns="Class")
else:
    sample_source = X.copy()

# Extra safety (in case something goes wrong)
if len(sample_source) == 0:
    st.warning("No data available for prediction")
    st.stop()

# Generate realistic input
random_row = sample_source.sample(n=1).copy()
random_row["Amount"] = amount
input_scaled = scaler.transform(random_row)

# Scale input
input_scaled = scaler.transform(random_row)

# Predict
prediction = model.predict(input_scaled)[0]
probability = model.predict_proba(input_scaled)[0][1]

# =========================
# DUAL INDICATOR
# =========================
st.subheader("🎯 Risk Indicators")

max_amount = float(data["Amount"].max())

# Gauge: Amount Risk
fig = go.Figure(go.Indicator(
    mode="gauge+number",
    value=amount,
    title={'text': "Transaction Amount Risk Level"},
    gauge={
        'axis': {'range': [0, max_amount]},
        'bar': {'color': "black"},
        'steps': [
            {'range': [0, max_amount * 0.3], 'color': "green"},
            {'range': [max_amount * 0.3, max_amount * 0.7], 'color': "yellow"},
            {'range': [max_amount * 0.7, max_amount], 'color': "red"},
        ],
    }
))

st.plotly_chart(fig, width="stretch")

# Transactional Probability Bar
st.subheader("📊 Fraud Probability")
st.progress(float(probability))
st.write(f"Probability Score: {probability:.2f}")

# =========================
# SMART ALERT SYSTEM
# =========================
st.subheader("🚨 Transactional Risk Alert")

high_amount = amount > (max_amount * 0.7)
medium_amount = amount > (max_amount * 0.3)

high_prob = probability > 0.7
medium_prob = probability > 0.3

if high_amount and high_prob:
    st.error("🚨 CRITICAL RISK: High Amount of Fraud Detected")

elif high_amount and medium_prob:
    st.warning("⚠️ HIGH RISK: Large Transaction of Fraud Detected")

elif medium_amount and high_prob:
    st.warning("⚠️ SUSPICIOUS: Moderate Amount of high fraud Detected")

elif high_prob:
    st.warning("⚠️ Fraud Detected")

elif high_amount:
    st.info("ℹ️ Large Amount of Legit Transaction Detected")

else:
    st.success("✅ Legit Transaction Detected")