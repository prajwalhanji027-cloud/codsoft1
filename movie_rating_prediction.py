import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================
# 1. LOAD DATASET
# ==========================================
# Note: This Kaggle CSV uses 'latin1' (ISO-8859-1) encoding rather than utf-8
file_path = "IMDb Movies India.csv"
df = pd.read_csv(file_path, encoding="latin1")

print("Initial Dataset Shape:", df.shape)
print(df.head())

# ==========================================
# 2. DATA CLEANING & PREPROCESSING
# ==========================================
# Drop rows where the target variable ('Rating') is missing
df.dropna(subset=["Rating"], inplace=True)

# Clean 'Year': remove parentheses e.g. "(2019)" -> 2019
df["Year"] = df["Year"].astype(str).str.extract(r"(\d{4})").astype(float)

# Clean 'Duration': remove " min" e.g. "109 min" -> 109
df["Duration"] = df["Duration"].astype(str).str.extract(r"(\d+)").astype(float)

# Clean 'Votes': remove commas e.g. "1,234" -> 1234
df["Votes"] = (
    df["Votes"]
    .astype(str)
    .str.replace(",", "", regex=False)
)
df["Votes"] = pd.to_numeric(df["Votes"], errors="coerce")

# Fill missing numeric values with median
df["Year"] = df["Year"].fillna(df["Year"].median())
df["Duration"] = df["Duration"].fillna(df["Duration"].median())
df["Votes"] = df["Votes"].fillna(df["Votes"].median())

# Fill missing categorical values with 'Unknown'
categorical_cols = ["Genre", "Director", "Actor 1", "Actor 2", "Actor 3"]
for col in categorical_cols:
    df[col] = df[col].fillna("Unknown")

# Drop 'Name' as movie titles don't generalize well for regression
df_model = df.drop(columns=["Name"])

# ==========================================
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
sns.histplot(df_model["Rating"], bins=20, kde=True, color="purple")
plt.title("Distribution of Movie Ratings")

plt.subplot(1, 2, 2)
sns.scatterplot(x=np.log1p(df_model["Votes"]), y=df_model["Rating"], alpha=0.4)
plt.title("Log(Votes) vs. Movie Rating")
plt.xlabel("Log(Votes + 1)")

plt.tight_layout()
plt.show()

# ==========================================
# 4. TRAIN-TEST SPLIT & FEATURE ENGINEERING
# ==========================================
X = df_model.drop(columns=["Rating"])
y = df_model["Rating"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Target Encoding for high-cardinality categorical columns (Genre, Director, Actors)
# Computed strictly on X_train to prevent data leakage
global_mean = y_train.mean()
smoothing = 10  # Smooths categories with very few movies toward the global mean

for col in categorical_cols:
    stats = y_train.groupby(X_train[col]).agg(["count", "mean"])
    smooth_encoding = (stats["count"] * stats["mean"] + smoothing * global_mean) / (
        stats["count"] + smoothing
    )
    X_train[col + "_Encoded"] = X_train[col].map(smooth_encoding).fillna(global_mean)
    X_test[col + "_Encoded"] = X_test[col].map(smooth_encoding).fillna(global_mean)

# Drop original text columns now that they are encoded
X_train_final = X_train.drop(columns=categorical_cols)
X_test_final = X_test.drop(columns=categorical_cols)

# ==========================================
# 5. MODEL TRAINING & EVALUATION
# ==========================================
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest Regressor": RandomForestRegressor(
        n_estimators=150, max_depth=12, random_state=42, n_jobs=-1
    ),
}

print("\n--- Model Evaluation Results ---")
for name, model in models.items():
    model.fit(X_train_final, y_train)
    predictions = model.predict(X_test_final)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print(f"\n{name}:")
    print(f"  MAE  (Mean Absolute Error): {mae:.4f}")
    print(f"  RMSE (Root Mean Sq Error):  {rmse:.4f}")
    print(f"  R² Score:                   {r2:.4f}")

# ==========================================
# 6. FEATURE IMPORTANCE (RANDOM FOREST)
# ==========================================
rf_model = models["Random Forest Regressor"]
importances = pd.Series(rf_model.feature_importances_, index=X_train_final.columns)
importances.sort_values().plot(kind="barh", color="teal", figsize=(8, 4))
plt.title("Feature Importance in Predicting Movie Ratings")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.show()
