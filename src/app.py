from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Load model + preprocessor + freq map
BASE_DIR = os.path.dirname(__file__)
model = joblib.load(os.path.join(BASE_DIR, "..", "models", "best_model.joblib"))
preprocessor = joblib.load(os.path.join(BASE_DIR, "..", "artifacts", "preprocessor.joblib"))
country_freq_map = joblib.load(os.path.join(BASE_DIR, "..", "artifacts", "country_freq_map.joblib"))

TARGET = "total_litres_of_pure_alcohol"

def make_prediction(country, beer, spirit, wine, continent):
    cf = country_freq_map.get(country, 0)

    data = pd.DataFrame([{
        "country": country,
        "beer_servings": beer,
        "spirit_servings": spirit,
        "wine_servings": wine,
        "continent": continent,
        "country_freq": cf
    }])

    X = preprocessor.transform(data)
    pred = model.predict(X)[0]
    return round(pred, 3)


@app.route("/", methods=["GET", "POST"])
def index():
    data_file = os.path.join(BASE_DIR, "..", "data", "beer-servings.csv")
    df = pd.read_csv(data_file)
    countries = sorted(df["country"].unique())
    continents = sorted(df["continent"].unique())

    prediction = None

    if request.method == "POST":
        country = request.form["country"]
        beer = float(request.form["beer"])
        spirit = float(request.form["spirit"])
        wine = float(request.form["wine"])
        continent = request.form["continent"]

        prediction = make_prediction(country, beer, spirit, wine, continent)

    return render_template("index.html", result=prediction, countries=countries, continents=continents)


if __name__ == "__main__":
   app.run(debug=False)

