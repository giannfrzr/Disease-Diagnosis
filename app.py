import streamlit as st
import pandas as pd
import numpy as np
from io import StringIO
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

st.set_page_config(page_title="Medical Diagnosis Assistant", layout="wide")

st.title("🩺 Medical Diagnosis Assistant")
st.markdown(
    """
    A simple Streamlit app to train a diagnosis model from a symptoms dataset, 
    make predictions from manual inputs or batch CSV uploads, and visualize results.
    **Instructions**
    - If the dataset includes categorical symptoms, they will be encoded automatically.
    - Use the sidebar to choose between manual input and CSV upload for predictions.
    """
)

# Load dataset
@st.cache_data
def load_data(path="disease_diagnosis.csv"):
    df = pd.read_csv(path)
    return df

try:
    df = load_data()
    st.write("### Dataset preview", df.head())
except Exception as e:
    st.error(f"Could not load dataset: {e}")
    st.stop()

# Basic preprocessing and training
def preprocess_and_train(df, target_col=None):
    df = df.copy()
    # If target_col not provided, try to infer last column as target
    if target_col is None:
        target_col = df.columns[-1]
    X = df.drop(columns=[target_col])
    y = df[target_col]
    encoders = {}
    X_encoded = pd.DataFrame()
    for col in X.columns:
        if X[col].dtype == object:
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le
        else:
            X_encoded[col] = X[col]
    if y.dtype == object:
        le_y = LabelEncoder()
        y_encoded = le_y.fit_transform(y.astype(str))
    else:
        le_y = None
        y_encoded = y
    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y_encoded, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    return {
        "model": model,
        "encoders": encoders,
        "label_encoder_y": le_y,
        "feature_columns": list(X.columns),
        "accuracy": score
    }

with st.spinner("Training model..."):
    try:
        trained = preprocess_and_train(df)
        st.success(f"Model trained (accuracy on hold-out): {trained['accuracy']:.2f}")
    except Exception as e:
        st.error(f"Training failed: {e}")
        st.stop()

# Sidebar for prediction mode
st.sidebar.header("Prediction mode")
mode = st.sidebar.selectbox("Choose input mode", ["Manual input (single)", "Upload CSV (batch)"])

def prepare_input_from_manual(feature_columns, encoders):
    user_data = {}
    st.sidebar.write("### Manual input for symptoms/features")
    for feat in feature_columns:
        # default to text input; if numeric-looking values in original dataset, user should input numeric
        val = st.sidebar.text_input(feat, value="")
        user_data[feat] = val
    return pd.DataFrame([user_data])

# Prediction execution
if mode == "Manual input (single)":
    input_df = prepare_input_from_manual(trained["feature_columns"], trained["encoders"])
    if st.sidebar.button("Predict"):
        # encode input the same way
        X_in = input_df.copy()
        for col in X_in.columns:
            if col in trained["encoders"]:
                le = trained["encoders"][col]
                # handle unseen labels gracefully
                X_in[col] = X_in[col].astype(str).map(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
            else:
                # try convert to numeric if possible
                try:
                    X_in[col] = pd.to_numeric(X_in[col])
                except:
                    X_in[col] = X_in[col].astype(str)
        # Replace any -1 (unseen) with median of training set (simple handling)
        X_in = X_in.fillna(0)
        pred = trained["model"].predict(X_in)
        if trained["label_encoder_y"] is not None:
            pred_label = trained["label_encoder_y"].inverse_transform(pred)[0]
        else:
            pred_label = pred[0]
        st.write("### Prediction result")
        st.write(f"**Predicted diagnosis:** {pred_label}")

elif mode == "Upload CSV (batch)":
    uploaded = st.file_uploader("Upload CSV file with same feature columns", type=["csv"])
    if uploaded is not None:
        try:
            uploaded_df = pd.read_csv(uploaded)
            st.write("Uploaded preview:", uploaded_df.head())
            # encode similarly
            X_in = uploaded_df.copy()
            for col in X_in.columns:
                if col in trained["encoders"]:
                    le = trained["encoders"][col]
                    X_in[col] = X_in[col].astype(str).map(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
                else:
                    try:
                        X_in[col] = pd.to_numeric(X_in[col])
                    except:
                        X_in[col] = X_in[col].astype(str)
            X_in = X_in.fillna(0)
            preds = trained["model"].predict(X_in)
            if trained["label_encoder_y"] is not None:
                preds = trained["label_encoder_y"].inverse_transform(preds)
            results = uploaded_df.copy()
            results["prediction"] = preds
            st.write("### Predictions", results.head(50))
            st.download_button("Download predictions as CSV", results.to_csv(index=False), file_name="predictions.csv")
        except Exception as e:
            st.error(f"Failed to predict on uploaded file: {e}")

# Feature importance plot
st.write("### Feature importances")
try:
    importances = trained["model"].feature_importances_
    feats = trained["feature_columns"]
    fig, ax = plt.subplots(figsize=(8, max(4, len(feats)*0.4)))
    ax.barh(feats, importances)
    ax.set_xlabel("Importance")
    ax.set_title("Feature importances (RandomForest)")
    st.pyplot(fig)
except Exception as e:
    st.warning(f"Could not show feature importances: {e}")

st.write("---")
st.write("⚠️ Note: This demo trains a simple model on the provided dataset when the app starts. For production use, train and validate a robust model separately and store artifacts.")
