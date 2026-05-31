# California House Price Prediction using Stacking Regressor

## Project Overview

This project predicts California house prices using a Stacking Regressor ensemble model.

### Base Models

- Random Forest Regressor
- Ridge Regression
- XGBoost Regressor

### Meta Model

- Ridge Regression

---

## Dataset

California Housing Dataset from Scikit-Learn

Features:

- MedInc
- HouseAge
- AveRooms
- AveBedrms
- Population
- AveOccup
- Latitude
- Longitude

Target:

- Median House Value

---

## Installation

pip install -r requirements.txt

---

## Training

cd src

python train.py

---

## Evaluation

cd src

python evaluate.py

---

## Run Streamlit App

streamlit run app.py

---

## Technologies Used

- Python
- Scikit-Learn
- XGBoost
- Streamlit
- Pandas
- NumPy

## Execution

pip install -r requirements.txt

cd src
python train.py

python evaluate.py

cd ..

streamlit run app.py