# News Headline Sarcasm Detector

A Streamlit app that predicts whether a news headline is sarcastic or not sarcastic.

## Features

- Enter a headline and get a prediction.
- View the model's confidence and probabilities for both classes.
- See words or phrases that influenced the prediction.

## Model

The app uses Logistic Regression with TF-IDF text features.

- `0` = Not Sarcastic
- `1` = Sarcastic

## Project files

- `app.py` — Streamlit application
- `sarcasm_model.joblib` — trained model and TF-IDF vectorizer
- `requirements.txt` — required Python packages

## Run the app locally

Install Python, then open a terminal in this project folder.

Optional: create and activate a virtual environment on Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
