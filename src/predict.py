import joblib
import pandas as pd

import streamlit as st
import joblib

try:
    model = joblib.load("models/stack_model.pkl")
    st.write("Model loaded successfully")
except Exception as e:
    st.error(f"Model Error: {e}")

try:
    preprocessor = joblib.load("models/preprocessor.pkl")
    st.write("Preprocessor loaded successfully")
except Exception as e:
    st.error(f"Preprocessor Error: {e}")
model = joblib.load(
    "models/stack_model.pkl"
)

preprocessor = joblib.load(
    "models/preprocessor.pkl"
)


def predict_price(features):

    df = pd.DataFrame(
        [features]
    )

    df_scaled = preprocessor.transform(
        df
    )

    prediction = model.predict(
        df_scaled
    )

    return prediction[0]