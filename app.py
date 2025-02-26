import os
import numpy as np
import pandas as pd
import streamlit as st
import joblib

# ✅ Check if required files exist
if not os.path.exists("cleaned_final_dataset.csv"):
    st.error("❌ `cleaned_final_dataset.csv` NOT FOUND! Please upload it.")
    st.stop()

if not os.path.exists("market_entry_model.pkl"):
    st.error("❌ `market_entry_model.pkl` NOT FOUND! Please upload it.")
    st.stop()

# ✅ Load Dataset
df = pd.read_csv("cleaned_final_dataset.csv")

# ✅ Load Model
model = joblib.load("market_entry_model.pkl")


def safe_float(value):
    """ Convert string values to float safely. """
    try:
        return float(value)
    except ValueError:
        return 0.0


def generate_market_entry_report(country_name):
    """ Generates a structured market entry report. """

    if country_name not in df["Country"].values:
        return st.error(f"❌ Error: {country_name} not found in dataset.")

    country_data = df[df["Country"] == country_name].iloc[0]

    # ✅ Prepare Features for Prediction
    expected_features = model.feature_names_in_
    features = np.array([safe_float(country_data.get(f, 0)) for f in expected_features]).reshape(1, -1)

    market_entry_score = model.predict(features)[0]
    market_entry_forecast = round(market_entry_score * 1.05, 2)

    status = "✅ Favorable" if market_entry_score >= 75 else "⚠️ Moderate" if market_entry_score >= 50 else "❌ Challenging"

    # ✅ Cultural Dimensions
    cultural_dimensions = {
        "Power Distance": (
        safe_float(country_data.get("pdi", 0)), "Lower values indicate equality & decentralized decision-making."),
        "Individualism": (
        safe_float(country_data.get("idv", 0)), "Higher values indicate a preference for individual achievements."),
        "Masculinity": (
        safe_float(country_data.get("mas", 0)), "High values suggest a competitive and achievement-oriented society."),
        "Uncertainty Avoidance": (
        safe_float(country_data.get("uai", 0)), "Lower values show flexibility & openness to risk."),
        "Long Term Orientation": (
        safe_float(country_data.get("ltowvs", 0)), "Lower values indicate focus on tradition and short-term results."),
        "Indulgence": (
        safe_float(country_data.get("ivr", 0)), "Higher values mean society prioritizes leisure and enjoyment."),
    }

    # ✅ Risk Assessment
    risk_factors = {
        "Political Risk": (safe_float(country_data.get("government_integrity", 50)),
                           "Measures stability, corruption, and political stability."),
        "Economic Risk": (
        safe_float(country_data.get("fiscal_health", 50)), "Evaluates inflation, market volatility, and GDP growth."),
        "Operational Risk": (safe_float(country_data.get("business_freedom", 50)),
                             "Considers ease of doing business, legal environment, and regulations."),
        "Technical Risk": (safe_float(country_data.get("AI_Readiness_2024", 50)),
                           "Assesses technology adoption, cybersecurity, and AI readiness."),
    }

    total_risk_score = round(np.mean([v[0] for v in risk_factors.values()]), 2)
    risk_status = "🔴 High Risk" if total_risk_score > 75 else "🟠 Moderate Risk" if total_risk_score > 50 else "🟢 Low Risk"

    # ✅ Strengths & Weaknesses Analysis
    strengths = []
    weaknesses = []

    if safe_float(country_data.get("AI_Readiness_2024", 0)) > 75:
        strengths.append("🚀 High AI Readiness: Well-developed AI ecosystem and innovation hubs.")
    if safe_float(country_data.get("business_freedom", 0)) > 75:
        strengths.append("📈 Strong Business Environment: Easy to start and operate businesses.")
    if safe_float(country_data.get("fiscal_health", 0)) > 75:
        strengths.append("💰 Strong Fiscal Health: Sustainable economic policies and low debt.")

    if safe_float(country_data.get("government_integrity", 0)) < 40:
        weaknesses.append("⚠️ Political Corruption: Government integrity is relatively low.")
    if safe_float(country_data.get("investment_freedom", 0)) < 50:
        weaknesses.append("❌ Limited Investment Freedom: Restrictions on foreign investments.")
    if safe_float(country_data.get("trade_freedom", 0)) < 50:
        weaknesses.append("🚧 Trade Barriers: High tariffs and regulatory challenges for trade.")

    # ✅ Economic Metrics
    economic_metrics = {
        "GDP (Trillion USD)": f"${safe_float(country_data.get('2023_x', 0)) / 1_000:,.2f}T",
        "Internet Usage (% of Population)": f"{safe_float(country_data.get('2023_y', 0)):.2f}%",
        "FDI (Billion USD)": f"${safe_float(country_data.get('FDI Inflows (Millions of Dollars)', 0)) / 1_000:,.2f}B"
    }

    # ✅ Market Entry Recommendation
    if market_entry_score >= 85 and risk_status == "🟢 Low Risk":
        recommendation = "✔️ **Highly Recommended**: Strong AI market with minimal risks."
    elif 70 <= market_entry_score < 85 and risk_status in ["🟢 Low Risk", "🟠 Moderate Risk"]:
        recommendation = "⚠️ **Proceed with Caution**: Good market but some challenges exist."
    elif 55 <= market_entry_score < 70 or risk_status == "🟠 Moderate Risk":
        recommendation = "⚠️ **Limited Potential**: Proceed only if you have a strong risk mitigation plan."
    else:
        recommendation = "❌ **Not Recommended**: High risks and weak market conditions."

    # ✅ Display Report in Streamlit
    st.subheader(f"📊 Market Entry Report: {country_name}")

    st.write(f"**Market Entry Score (Current):** {market_entry_score:.2f}")
    st.write(f"**Market Entry Score (5-Year Forecast):** {market_entry_forecast:.2f}")
    st.write(f"**Status:** {status}")

    st.subheader("📌 Cultural Dimensions Analysis")
    for key, (score, explanation) in cultural_dimensions.items():
        st.write(f"**{key}:** {score:.2f} - {explanation}")

    st.subheader("🔍 Risk Assessment")
    st.write(f"**Overall Risk Rating:** {risk_status}")
    st.write(f"**Total Risk Score:** {total_risk_score}")

    for key, (score, explanation) in risk_factors.items():
        st.write(f"**{key}:** {score:.2f} - {explanation}")

    st.subheader("💪 Strengths")
    for s in strengths:
        st.write(f"✔️ {s}")

    st.subheader("⚠️ Weaknesses")
    for w in weaknesses:
        st.write(f"❌ {w}")

    st.subheader("💰 Economic Metrics")
    for key, value in economic_metrics.items():
        st.write(f"**{key}:** {value}")

    st.subheader("✅ Final Recommendation")
    st.write(recommendation)

# ✅ Streamlit App UI
st.title("🌍 AI Market Entry Predictor")

selected_country = st.selectbox("🌎 Select a Country", df["Country"].unique())
compare_country = st.selectbox("🔄 Compare with another Country (Optional)", ["None"] + list(df["Country"].unique()))

if st.button("Generate Market Report"):
    generate_market_entry_report(selected_country)
    if compare_country != "None":
        st.markdown("---")
        generate_market_entry_report(compare_country)
