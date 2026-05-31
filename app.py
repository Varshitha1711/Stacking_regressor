import streamlit as st

from src.predict import predict_price


st.set_page_config(
    page_title="Stacking Regressor House Price Predictor",
    layout="wide"
)

st.title(
    "🏠 California House Price Prediction"
)

st.write(
    """
    This application uses a Stacking Regressor
    consisting of:
    
    - Random Forest Regressor
    - Ridge Regression
    - XGBoost Regressor
    
    Meta Learner:
    - Ridge Regression
    """
)

col1, col2 = st.columns(2)

with col1:

    medinc = st.number_input(
        "Median Income",
        value=3.5
    )

    houseage = st.number_input(
        "House Age",
        value=25.0
    )

    averooms = st.number_input(
        "Average Rooms",
        value=5.0
    )

    avebedrms = st.number_input(
        "Average Bedrooms",
        value=1.0
    )

with col2:

    population = st.number_input(
        "Population",
        value=1000.0
    )

    aveoccup = st.number_input(
        "Average Occupancy",
        value=3.0
    )

    latitude = st.number_input(
        "Latitude",
        value=34.0
    )

    longitude = st.number_input(
        "Longitude",
        value=-118.0
    )

if st.button(
    "Predict House Price"
):

    features = {
        "MedInc": medinc,
        "HouseAge": houseage,
        "AveRooms": averooms,
        "AveBedrms": avebedrms,
        "Population": population,
        "AveOccup": aveoccup,
        "Latitude": latitude,
        "Longitude": longitude
    }

    prediction = predict_price(
        features
    )

    st.success(
        f"Predicted House Price: ${prediction * 100000:,.2f}"
    )