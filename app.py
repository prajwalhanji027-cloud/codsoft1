import streamlit as st
import pandas as pd
from model_utils import train_model, FEATURE_COLUMNS

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")

@st.cache_resource
def get_model():
    return train_model("Titanic-Dataset.csv")

st.title("🚢 Titanic Survival Prediction")
st.write("Enter passenger details to predict the likelihood of survival.")

try:
    model, accuracy, report, data = get_model()
except FileNotFoundError:
    st.error("Titanic-Dataset.csv was not found. Place it in the same folder as app.py.")
    st.stop()
except Exception as exc:
    st.error(f"Could not train the model: {exc}")
    st.stop()

with st.sidebar:
    st.header("Model information")
    st.metric("Test accuracy", f"{accuracy:.2%}")
    st.caption("Accuracy is measured on a held-out test set. It is not a guarantee for an individual passenger.")

st.subheader("Passenger details")
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        pclass = st.selectbox("Passenger class", [1, 2, 3], index=2)
        sex = st.selectbox("Gender", ["male", "female"])
        age = st.number_input("Age", min_value=0.0, max_value=100.0, value=25.0, step=1.0)
        fare = st.number_input("Ticket fare", min_value=0.0, value=15.0, step=1.0)
    with col2:
        sibsp = st.number_input("Siblings / spouses aboard", min_value=0, max_value=10, value=0, step=1)
        parch = st.number_input("Parents / children aboard", min_value=0, max_value=10, value=0, step=1)
        embarked = st.selectbox("Port of embarkation", ["S", "C", "Q"], format_func=lambda x: {
            "S": "Southampton (S)", "C": "Cherbourg (C)", "Q": "Queenstown (Q)"
        }[x])
    submitted = st.form_submit_button("Predict survival")

if submitted:
    passenger = pd.DataFrame([{
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Embarked": embarked
    }], columns=FEATURE_COLUMNS)

    prediction = int(model.predict(passenger)[0])
    probability = float(model.predict_proba(passenger)[0][1])

    st.divider()
    if prediction == 1:
        st.success("Prediction: This passenger is likely to survive.")
    else:
        st.error("Prediction: This passenger is unlikely to survive.")
    st.metric("Estimated survival probability", f"{probability:.1%}")
    st.progress(probability)

with st.expander("View model evaluation"):
    st.text(report)
    st.caption(f"The dataset has {len(data)} passenger records.")
    st.write("Preview of the dataset:")
    st.dataframe(data.head(10), use_container_width=True)
