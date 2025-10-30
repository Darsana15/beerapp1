import joblib
import numpy as np
import os
import pandas as pd

# Load saved pipeline components
BASE_DIR = os.path.dirname(__file__)
ARTIFACTS = os.path.join(BASE_DIR, "..", "artifacts")
MODELS = os.path.join(BASE_DIR, "..", "models")

preprocessor = joblib.load(os.path.join(ARTIFACTS, "preprocessor.joblib"))
country_freq_map = joblib.load(os.path.join(ARTIFACTS, "country_freq_map.joblib"))
model = joblib.load(os.path.join(MODELS, "best_model.joblib"))

TARGET = "total_litres_of_pure_alcohol"

def predict(country, beer_servings, spirit_servings, wine_servings, continent):
    # Frequency encoding for country
    country_freq = country_freq_map.get(country, 0)

    data = pd.DataFrame([{
        "country": country,
        "beer_servings": beer_servings,
        "spirit_servings": spirit_servings,
        "wine_servings": wine_servings,
        "continent": continent,
        "country_freq": country_freq
    }])

    X = preprocessor.transform(data)
    pred = model.predict(X)[0]
    return round(pred, 2)


if __name__ == "__main__":
    result = predict("India", 150, 20, 10, "Asia")
    print("Predicted alcohol (L):", result)
