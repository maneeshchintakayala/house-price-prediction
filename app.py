import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pickle
import pandas as pd
import numpy as np
import plotly.express as px

from fpdf import FPDF

# ---------------- LOAD DATA ---------------- #

data = pd.read_csv("housing.csv")

# ---------------- LOAD MODELS ---------------- #

lr_model = pickle.load(open("model.pkl", "rb"))

rf_model = pickle.load(open("rf_model.pkl", "rb"))

xgb_model = pickle.load(open("xgb_model.pkl", "rb"))

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="AI House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# ---------------- DARK MODE ---------------- #

st.markdown("""
<style>

.stApp {
    background-color: #0E1117;
    color: white;
}

h1, h2, h3 {
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ---------------- #

st.title("🏠 AI House Price Prediction Dashboard")

st.markdown("---")

# ---------------- SIDEBAR ---------------- #

st.sidebar.header("Enter House Details")

location = st.sidebar.selectbox(
    "Location",
    ["Urban", "Semi-Urban", "Rural"]
)

area = st.sidebar.number_input(
    "Area",
    min_value=500,
    max_value=10000,
    value=2000
)

bedrooms = st.sidebar.slider(
    "Bedrooms",
    1,
    10,
    3
)

bathrooms = st.sidebar.slider(
    "Bathrooms",
    1,
    10,
    2
)

stories = st.sidebar.slider(
    "Stories",
    1,
    5,
    2
)

parking = st.sidebar.slider(
    "Parking",
    0,
    5,
    1
)

# ---------------- INPUT DATAFRAME ---------------- #

features = pd.DataFrame({
    'area': [area],
    'bedrooms': [bedrooms],
    'bathrooms': [bathrooms],
    'stories': [stories],
    'parking': [parking]
})

# ---------------- PREDICTIONS ---------------- #

lr_prediction = lr_model.predict(features)[0]

rf_prediction = rf_model.predict(features)[0]

xgb_prediction = xgb_model.predict(features)[0]

# ---------------- DISPLAY ---------------- #

col1, col2, col3 = st.columns(3)

with col1:

    st.subheader("Linear Regression")

    st.success(f"₹ {lr_prediction:,.2f}")

with col2:

    st.subheader("Random Forest")

    st.success(f"₹ {rf_prediction:,.2f}")

with col3:

    st.subheader("XGBoost")

    st.success(f"₹ {xgb_prediction:,.2f}")

# ---------------- MODEL COMPARISON ---------------- #

st.markdown("---")

st.subheader("📊 Model Comparison")

comparison_df = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Random Forest",
        "XGBoost"
    ],

    "Predicted Price": [
        lr_prediction,
        rf_prediction,
        xgb_prediction
    ]
})

fig_compare = px.bar(
    comparison_df,
    x="Model",
    y="Predicted Price",
    title="Model Prediction Comparison"
)

st.plotly_chart(fig_compare)

# ---------------- MULTIPLE CHARTS ---------------- #

st.markdown("---")

st.subheader("📈 Data Analytics")

chart1, chart2 = st.columns(2)

with chart1:

    fig1 = px.scatter(
        data,
        x="area",
        y="price",
        title="Area vs Price"
    )

    st.plotly_chart(fig1)

with chart2:

    fig2 = px.histogram(
        data,
        x="price",
        title="Price Distribution"
    )

    st.plotly_chart(fig2)

# ---------------- TREND ANALYSIS ---------------- #

st.markdown("---")

st.subheader("📉 Price Trend Analysis")

trend_fig = px.line(
    data.sort_values("area"),
    x="area",
    y="price",
    title="Price Trend by Area"
)

st.plotly_chart(trend_fig)

# ---------------- FEATURE IMPORTANCE ---------------- #

st.markdown("---")

st.subheader("⭐ Feature Importance")

importance_df = pd.DataFrame({
    "Feature": features.columns,
    "Importance": rf_model.feature_importances_
})

importance_fig = px.bar(
    importance_df,
    x="Feature",
    y="Importance",
    title="Random Forest Feature Importance"
)

st.plotly_chart(importance_fig)

# ---------------- AI CHATBOT ---------------- #

st.markdown("---")

st.subheader("🤖 AI Real Estate Assistant")

question = st.text_input(
    "Ask about investment, pricing, locations..."
)

if question:

    answer = f"""
    AI Assistant Response:

    Based on current predictions,
    houses with larger area and more
    bathrooms generally have higher prices.

    Urban properties often show better
    long-term appreciation.
    """

    st.info(answer)

# ---------------- PDF REPORT ---------------- #

st.markdown("---")

st.subheader("📄 Download Prediction Report")

if st.button("Generate Report"):

    pdf = FPDF()

    pdf.add_page()

    pdf.set_font("Arial", size=16)

    pdf.cell(
        200,
        10,
        txt="House Price Prediction Report",
        ln=True
    )

    pdf.ln(10)

    pdf.set_font("Arial", size=12)

    pdf.cell(200, 10, txt=f"Location: {location}", ln=True)
    pdf.cell(200, 10, txt=f"Area: {area}", ln=True)
    pdf.cell(200, 10, txt=f"Bedrooms: {bedrooms}", ln=True)
    pdf.cell(200, 10, txt=f"Bathrooms: {bathrooms}", ln=True)

    pdf.ln(10)

    pdf.cell(
        200,
        10,
        txt=f"Linear Regression: ₹ {lr_prediction:,.2f}",
        ln=True
    )

    pdf.cell(
        200,
        10,
        txt=f"Random Forest: ₹ {rf_prediction:,.2f}",
        ln=True
    )

    pdf.cell(
        200,
        10,
        txt=f"XGBoost: ₹ {xgb_prediction:,.2f}",
        ln=True
    )

    pdf.output("report.pdf")

    with open("report.pdf", "rb") as file:

        st.download_button(
            label="Download PDF",
            data=file,
            file_name="prediction_report.pdf",
            mime="application/pdf"
        )

# ---------------- DATASET ---------------- #

st.markdown("---")

st.subheader("📂 Dataset Preview")

st.dataframe(data.head())