from model_utils import train_model

if __name__ == "__main__":
    model, accuracy, report, data = train_model("Titanic-Dataset.csv")
    print(f"Dataset rows: {len(data)}")
    print(f"Test accuracy: {accuracy:.2%}")
    print("\nClassification report:")
    print(report)
    print("\nModel training completed successfully.")
    print("The Streamlit app trains the model when it starts.")
