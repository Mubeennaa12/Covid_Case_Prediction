import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from model import train_model, predict_future, evaluate_model

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="COVID Case Prediction", layout="centered")
st.title("🦠 COVID-19 Case Prediction App")

DATA_PATH = "data/covid_confirmed.csv"

# -----------------------------
# Load dataset (cached)
# -----------------------------
@st.cache_data
def load_data(path):
    return pd.read_csv(path)

df = load_data(DATA_PATH)

# -----------------------------
# Sidebar controls
# -----------------------------
countries = sorted(df["Country/Region"].unique())

st.sidebar.header("Settings")

selected_country = st.sidebar.selectbox(
    "Select Country",
    countries,
    index=countries.index("India") if "India" in countries else 0
)

future_days = st.sidebar.slider("Predict Future Days", 1, 30, 7)

# -----------------------------
# Train model (cached per country)
# -----------------------------
@st.cache_resource
def train_cached(country):
    return train_model(df, country)

model, X, y, cases_series = train_cached(selected_country)

# -----------------------------
# Predict future
# -----------------------------
future_preds = predict_future(model, len(y), future_days)

# -----------------------------
# Evaluate
# -----------------------------
metrics = evaluate_model(model, X, y)

# -----------------------------
# Display metrics
# -----------------------------
col1, col2 = st.columns(2)
col1.metric("MAE", round(metrics["MAE"], 2))
col2.metric("RMSE", round(metrics["RMSE"], 2))

# -----------------------------
# Historical chart
# -----------------------------
st.subheader(f"📈 Historical Cases – {selected_country}")
st.line_chart(cases_series)

# -----------------------------
# Predictions table
# -----------------------------
st.subheader("🔮 Future Predictions")

pred_df = pd.DataFrame({
    "Day": range(1, future_days + 1),
    "Predicted Cases": future_preds.astype(int)
})

st.dataframe(pred_df, use_container_width=True)

# -----------------------------
# Combined plot
# -----------------------------
st.subheader("📊 Actual vs Predicted")

plt.figure(figsize=(10, 5))
plt.plot(y, label="Actual")
plt.plot(range(len(y), len(y) + future_days), future_preds, label="Predicted")
plt.xlabel("Days")
plt.ylabel("Cases")
plt.legend()

st.pyplot(plt)

# -----------------------------
# Footer
# -----------------------------
st.success("Prediction completed successfully!")
st.caption("Built with ❤️ using Streamlit & Scikit-learn")
