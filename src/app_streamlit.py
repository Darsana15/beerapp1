import streamlit as st
import pandas as pd
import joblib
import os

# Base directory of current file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Image path
image_path = os.path.join(BASE_DIR, "..", "artifacts", "images", "avg_by_continent.png")

# Model path
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "best_model.pkl")

# Load model
model = joblib.load(MODEL_PATH)

# Title
st.title("🍺 Beer Consumption Prediction App")
st.write("Predict Total Litres of Pure Alcohol based on country data")

# Sidebar inputs
st.sidebar.header("Input Features")

country = st.sidebar.text_input("Country", "India")
beer = st.sidebar.number_input("Beer Servings", min_value=0, max_value=500, value=50)
spirit = st.sidebar.number_input("Spirit Servings", min_value=0, max_value=500, value=20)
wine = st.sidebar.number_input("Wine Servings", min_value=0, max_value=500, value=10)
continent = st.sidebar.selectbox("Continent", ["Asia", "Europe", "Africa", "Americas", "Oceania"])

# Continent encoding (must match training)
continent_encoding = {
    "Africa": 0,
    "Asia": 1,
    "Europe": 2,
    "Oceania": 3,
    "Americas": 4
}

# Predict button
if st.sidebar.button("Predict"):
    try:
        # Create input dataframe with required features
        model_input = pd.DataFrame([{
            "beer_servings": beer,
            "spirit_servings": spirit,
            "wine_servings": wine,
            "continent": continent_encoding[continent],

            # Fill remaining features if existed during training
            "feature5": 0,
            "feature6": 0,
            "feature7": 0,
            "feature8": 0,
            "feature9": 0,
            "feature10": 0
        }])

        prediction = model.predict(model_input)[0]
        st.success(f"Estimated Alcohol Consumption: **{prediction:.2f} litres** 🍺")

    except Exception as e:
        st.error(f"Error: {e}")

# Bulk Prediction
st.subheader("📁 Upload CSV for Bulk Prediction")

uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.write("📄 Uploaded Data (first 5 rows):")
    st.dataframe(data.head())

    predictions = model.predict(data)
    data["Predicted Alcohol Consumption"] = predictions

    st.write("✅ Predictions:")
    st.dataframe(data)

# Visualization section
# 📊 Data Visualization Section
# 📊 Data Visualization Section
st.header("📊 Data Visualization")

# Paths for visualization images
avg_continent_img = os.path.join(BASE_DIR, "..", "artifacts", "images", "avg_by_continent.png")
continent_target_img = os.path.join(BASE_DIR, "..", "artifacts", "images", "continent_vs_target.png")
correlation_img = os.path.join(BASE_DIR, "..", "artifacts", "images", "correlation_heatmap.png")

# Show charts only if they exist
if os.path.exists(avg_continent_img):
    st.image(avg_continent_img, caption="Average Alcohol Consumption by Continent", use_container_width=True)

if os.path.exists(continent_target_img):
    st.image(continent_target_img, caption="Continent vs Alcohol Consumption", use_container_width=True)

if os.path.exists(correlation_img):
    st.image(correlation_img, caption="Correlation Heatmap", use_container_width=True)

# If no charts found
if not (os.path.exists(avg_continent_img) or os.path.exists(continent_target_img) or os.path.exists(correlation_img)):
    st.info("📁 No visualization images found inside `artifacts/images/` folder")
