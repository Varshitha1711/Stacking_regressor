import joblib
import pandas as pd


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