import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AquaVision - Water Quality Index",
    layout="wide"
)

st.title("🌊 AquaVision – Water Quality Index Prediction")
st.write("Assessing and Predicting Water Quality using Data Science & Machine Learning")

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader(
    "📂 Upload Water Quality Dataset (CSV)",
    type=["csv"]
)

if uploaded_file is not None:

    # -------- LOAD DATA --------
    data = pd.read_csv(uploaded_file)

    st.subheader("📄 Dataset Preview")
    st.dataframe(data.head())

    # -------- DATA PREPROCESSING --------
    st.subheader("🧹 Data Preprocessing")
    data.fillna(data.mean(numeric_only=True), inplace=True)
    st.success("Missing values handled using mean")

    # -------- FEATURE SCALING --------
    scaler = MinMaxScaler()
    scaled_values = scaler.fit_transform(data)

    data_scaled = pd.DataFrame(
        scaled_values,
        columns=data.columns
    )

    # -------- WQI CALCULATION --------
    st.subheader("📊 Water Quality Index (WQI) Calculation")

    weights = {
        "pH": 0.11,
        "DO": 0.17,
        "Turbidity": 0.08,
        "BOD": 0.11,
        "Nitrate": 0.10
    }

    def calculate_wqi(row):
        wqi = 0
        for param, weight in weights.items():
            if param in row:
                wqi += row[param] * weight
        return wqi

    data_scaled["WQI"] = data_scaled.apply(calculate_wqi, axis=1)

    def water_quality_status(wqi):
        if wqi < 0.3:
            return "Excellent"
        elif wqi < 0.5:
            return "Good"
        elif wqi < 0.7:
            return "Poor"
        else:
            return "Very Poor"

    data_scaled["Quality Status"] = data_scaled["WQI"].apply(water_quality_status)

    st.dataframe(data_scaled.head())

    # -------- EDA --------
    st.subheader("📈 Exploratory Data Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.write("🔗 Correlation Heatmap")
        fig, ax = plt.subplots(figsize=(6,4))

        numeric_data = data_scaled.select_dtypes(include=[np.number])
        sns.heatmap(numeric_data.corr(), annot=True, cmap="coolwarm", ax=ax)

        st.pyplot(fig)

    with col2:
        st.write("📊 WQI Distribution")
        fig, ax = plt.subplots()
        ax.hist(data_scaled["WQI"], bins=20)
        ax.set_xlabel("WQI")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)

    # -------- MACHINE LEARNING --------
    st.subheader("🤖 Machine Learning Model – Random Forest")

    X = data_scaled.drop(["WQI", "Quality Status"], axis=1)
    y = data_scaled["WQI"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    st.write("### 📌 Model Performance")
    st.write(f"**Mean Squared Error:** {mse:.4f}")
    st.write(f"**R² Score:** {r2:.4f}")

    # -------- FEATURE IMPORTANCE --------
    st.subheader("⭐ Feature Importance")

    importance = pd.Series(
        model.feature_importances_,
        index=X.columns
    ).sort_values(ascending=False)

    fig, ax = plt.subplots()
    importance.plot(kind="bar", ax=ax)
    st.pyplot(fig)

    # -------- SAMPLE PREDICTION --------
    st.subheader("🔮 Sample Prediction")

    sample = X.iloc[[0]]
    predicted_wqi = model.predict(sample)[0]

    st.write(f"**Predicted WQI:** {predicted_wqi:.3f}")
    st.write(f"**Water Quality Status:** {water_quality_status(predicted_wqi)}")

else:
    st.info("👆 Upload a CSV file to start the analysis")
