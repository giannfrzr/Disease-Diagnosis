# Medical Diagnosis Assistant (Streamlit)

This repository contains a simple Streamlit app that:
- Loads `disease_diagnosis.csv`
- Trains a RandomForest classifier on the dataset
- Allows single manual input or batch CSV upload for predictions
- Shows feature importances and allows downloading predictions

## How to run locally

1. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # on Windows use `venv\Scripts\activate`
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Cloud
1. Push this repository to GitHub.
2. In Streamlit Cloud, create a new app and point it to your GitHub repo and the `app.py` file.
3. Make sure `requirements.txt` is present (it is), then deploy.

## Notes
- The app trains a model at startup from the CSV. For production, pre-train and save a model to avoid long start times.
- Ensure uploaded CSVs for batch predictions have the same feature column names as the training CSV.
