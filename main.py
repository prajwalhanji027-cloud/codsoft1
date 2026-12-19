"""
IRIS FLOWER CLASSIFICATION
Classifies Iris flowers into Setosa, Versicolor, or Virginica.

Dataset CSV expected (optional): IRIS.csv
Required columns:
sepal_length, sepal_width, petal_length, petal_width, species
If IRIS.csv is not present, the script uses scikit-learn's built-in Iris dataset.
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "IRIS.csv"
MODEL_PATH = BASE_DIR / "iris_model.pkl"
SCALER_PATH = BASE_DIR / "iris_scaler.pkl"


def load_dataset():
    """Load IRIS.csv when available; otherwise use sklearn's Iris dataset."""
    if CSV_PATH.exists():
        data = pd.read_csv(CSV_PATH)
        data.columns = data.columns.str.strip().str.lower()

        # Support common alternative column names.
        rename_map = {
            "class": "species",
            "variety": "species",
            "sepal length": "sepal_length",
            "sepal width": "sepal_width",
            "petal length": "petal_length",
            "petal width": "petal_width",
        }
        data = data.rename(columns=rename_map)

        required = [
            "sepal_length", "sepal_width",
            "petal_length", "petal_width", "species"
        ]
        missing = [column for column in required if column not in data.columns]
        if missing:
            raise ValueError(
                "IRIS.csv is missing columns: " + ", ".join(missing)
                + "\nExpected: " + ", ".join(required)
            )

        data = data[required].dropna()
        X = data[required[:4]]
        y = data["species"].astype(str)
        print("Dataset loaded from IRIS.csv")
    else:
        iris = load_iris(as_frame=True)
        X = iris.data.copy()
        X.columns = [
            "sepal_length", "sepal_width",
            "petal_length", "petal_width"
        ]
        y = pd.Series(iris.target).map(
            {i: name for i, name in enumerate(iris.target_names)}
        )
        print("IRIS.csv not found. Using scikit-learn's built-in Iris dataset.")

    return X, y


def main():
    X, y = load_dataset()

    print("\nFirst five records:")
    print(pd.concat([X, y.rename("species")], axis=1).head())
    print(f"\nTotal records: {len(X)}")
    print("\nSpecies counts:")
    print(y.value_counts())

    # Split data so model performance is tested on unseen samples.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Scaling is important for distance-based algorithms such as KNN.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, predictions)

    print("\n========== MODEL RESULTS ==========")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

    # Confusion matrix visualization.
    labels = sorted(y.unique())
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=labels
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title("Iris Flower Classification - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "confusion_matrix.png", dpi=150)
    plt.show()

    # Save trained model and scaler for later use.
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"\nModel saved to: {MODEL_PATH.name}")
    print(f"Scaler saved to: {SCALER_PATH.name}")

    # Predict a sample flower.
    sample = [[5.1, 3.5, 1.4, 0.2]]
    sample_scaled = scaler.transform(sample)
    result = model.predict(sample_scaled)[0]
    print("\n========== SAMPLE PREDICTION ==========")
    print("Measurements: sepal length=5.1, sepal width=3.5, "
          "petal length=1.4, petal width=0.2 cm")
    print(f"Predicted species: {result}")

    # Optional interactive prediction.
    answer = input("\nWould you like to classify your own flower? (y/n): ").strip().lower()
    if answer == "y":
        try:
            values = [
                float(input("Sepal length (cm): ")),
                float(input("Sepal width (cm): ")),
                float(input("Petal length (cm): ")),
                float(input("Petal width (cm): "))
            ]
            custom_scaled = scaler.transform([values])
            custom_prediction = model.predict(custom_scaled)[0]
            print(f"\nPredicted Iris species: {custom_prediction}")
        except ValueError:
            print("Please enter valid numeric measurements.")


if __name__ == "__main__":
    main()
