# Titanic Survival Prediction

A beginner-friendly Machine Learning project using the Titanic passenger dataset.

## Requirements
- Python 3.10 or newer
- Visual Studio Code
- Internet connection for the first package installation

## Project files
- `app.py` - Streamlit user interface
- `model_utils.py` - data preprocessing and model training
- `train_model.py` - command-line model training and evaluation
- `Titanic-Dataset.csv` - Titanic dataset
- `requirements.txt` - required Python packages

## Run in VS Code (Windows PowerShell)

1. Extract the ZIP file.
2. Open the extracted `Titanic_Survival_Prediction` folder in VS Code.
3. Open Terminal -> New Terminal.
4. Run these commands one by one:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_model.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

5. Streamlit will show a local URL, usually `http://localhost:8501`.
6. Open that URL in your browser.

If the `py` command is not available, use `python` instead to create the virtual environment. If your computer has multiple Python versions, use a supported Python version selected in VS Code.

## Dataset columns used
- `Pclass`: passenger class
- `Sex`: gender
- `Age`: age
- `SibSp`: siblings and spouses aboard
- `Parch`: parents and children aboard
- `Fare`: ticket fare
- `Embarked`: port of embarkation
- `Survived`: target (0 = did not survive, 1 = survived)

Missing numeric values are filled with the median; missing categorical values are filled with the most frequent value. Categorical values are one-hot encoded.

## Important
This is an educational prediction model. Its predictions are estimates based on patterns in the historical dataset, not certain outcomes.
