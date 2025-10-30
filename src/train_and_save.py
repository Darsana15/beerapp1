# src/train_and_save.py
import os
import pandas as pd
import numpy as np
import joblib
import xgboost

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_squared_error

RND = 42
DATA_PATH = r"C:\Users\EMIL MATHEW\OneDrive\Desktop\ict\dataset\HTML AND CSS\beer_app\data\beer-servings.csv"

  # if you run from src/
OUT_DIR = os.path.join("..", "artifacts")
MODELS_DIR = os.path.join("..", "models")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# 1. Load data
df = pd.read_csv(DATA_PATH)
print("Loaded data shape:", df.shape)
print(df.columns)
print(df.head())

# 2. Drop rows with missing target (if any)
TARGET = "total_litres_of_pure_alcohol"
df = df.dropna(subset=[TARGET]).reset_index(drop=True)

# 3. Feature list (as per your requirement)
FEATURES = ['country', 'beer_servings', 'spirit_servings', 'wine_servings', 'continent']
X = df[FEATURES].copy()
y = df[TARGET].copy()

# 4. Frequency encode country using train stats
def build_country_freq_map(series):
    return series.value_counts(normalize=True).to_dict()

X_train_full, X_test_full, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RND)
country_freq_map = build_country_freq_map(X_train_full['country'])
X_train_full['country_freq'] = X_train_full['country'].map(country_freq_map).fillna(0)
X_test_full['country_freq'] = X_test_full['country'].map(country_freq_map).fillna(0)

# 5. Preprocessing pipelines
num_features = ['beer_servings', 'spirit_servings', 'wine_servings', 'country_freq']
cat_features = ['continent']

num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
  ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))

])

preprocessor = ColumnTransformer([
    ('num', num_pipeline, num_features),
    ('cat', cat_pipeline, cat_features)
])

# Fit preprocessor
preprocessor.fit(X_train_full)
X_train = preprocessor.transform(X_train_full)
X_test = preprocessor.transform(X_test_full)

print("Processed shapes:", X_train.shape, X_test.shape)

# Save preprocessor and country map
joblib.dump(preprocessor, os.path.join(OUT_DIR, "preprocessor.joblib"))
joblib.dump(country_freq_map, os.path.join(OUT_DIR, "country_freq_map.joblib"))

# 6. Models and Randomized Search (optimize R2)
rf = RandomForestRegressor(random_state=RND, n_jobs=-1)
rf_param_dist = {
    'n_estimators': [100, 200, 400],
    'max_depth': [None, 6, 12, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}
rf_search = RandomizedSearchCV(rf, rf_param_dist, n_iter=10, scoring='r2', cv=5, n_jobs=-1, random_state=RND, verbose=1)
rf_search.fit(X_train, y_train)
print("RF best params:", rf_search.best_params_, "best CV r2:", rf_search.best_score_)

xgb = XGBRegressor(objective='reg:squarederror', random_state=RND, n_jobs=-1)
xgb_param_dist = {
    'n_estimators': [100, 200, 400],
    'max_depth': [3, 5, 8],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.7, 0.85, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0]
}
xgb_search = RandomizedSearchCV(xgb, xgb_param_dist, n_iter=10, scoring='r2', cv=5, n_jobs=-1, random_state=RND, verbose=1)
xgb_search.fit(X_train, y_train)
print("XGB best params:", xgb_search.best_params_, "best CV r2:", xgb_search.best_score_)

# 7. Evaluate on test set
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

def evaluate(search_obj, X_t, y_t):
    best_model = search_obj.best_estimator_
    preds = best_model.predict(X_t)
    r2 = r2_score(y_t, preds)
    rmse = np.sqrt(mean_squared_error(y_t, preds))   # compatible with all sklearn versions
    return r2, rmse, preds


rf_r2, rf_rmse, rf_preds = evaluate(rf_search, X_test, y_test)
xgb_r2, xgb_rmse, xgb_preds = evaluate(xgb_search, X_test, y_test)
print(f"RF Test R2: {rf_r2:.4f} RMSE: {rf_rmse:.4f}")
print(f"XGB Test R2: {xgb_r2:.4f} RMSE: {xgb_rmse:.4f}")

# 8. Choose best model by Test R2 and save
if xgb_r2 >= rf_r2:
    best_model = xgb_search.best_estimator_
    chosen = 'XGBoost'
    best_r2 = xgb_r2
else:
    best_model = rf_search.best_estimator_
    chosen = 'RandomForest'
    best_r2 = rf_r2

joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.joblib"))
print("Chosen model:", chosen, "Test R2:", best_r2)
print("Saved model to", MODELS_DIR)

# 9. Save infographics
os.makedirs(os.path.join(OUT_DIR, "images"), exist_ok=True)
plt.figure(figsize=(6,4))
sns.histplot(df[TARGET].dropna(), kde=True)
plt.title("Distribution of target")
plt.savefig(os.path.join(OUT_DIR, "images", "target_dist.png"))
plt.close()

plt.figure(figsize=(6,4))
sns.heatmap(df[['beer_servings','spirit_servings','wine_servings', TARGET]].corr(), annot=True, cmap='coolwarm')
plt.title("Feature correlation")
plt.savefig(os.path.join(OUT_DIR, "images", "corr.png"))
plt.close()

plt.figure(figsize=(6,4))
sns.barplot(data=df, x='continent', y=TARGET, ci=None)
plt.title("Average by continent")
plt.savefig(os.path.join(OUT_DIR, "images", "avg_by_continent.png"))
plt.close()

print("Saved infographic images in artifacts/images")
# -------------------------------------
# ✅ SAVE TRAINED MODEL AND RESULTS
# -------------------------------------
# Save results summary
import os
os.makedirs('../artifacts', exist_ok=True)

results_path = os.path.join('..', 'artifacts', 'results.txt')
with open(results_path, 'w') as f:
    f.write("Model Evaluation Summary\n")
    f.write("========================\n\n")
    f.write(f"Random Forest Test R²: {rf_r2:.4f}, RMSE: {rf_rmse:.4f}\n")
    f.write(f"XGBoost Test R²: {xgb_r2:.4f}, RMSE: {xgb_rmse:.4f}\n")
    f.write(f"\nChosen Model: {chosen}\n")
    f.write(f"Best R² score: {best_r2:.4f}\n")

print(f"✅ Results saved to {results_path}")
