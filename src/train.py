import os
import joblib

from sklearn.model_selection import train_test_split

from sklearn.ensemble import (
    RandomForestRegressor,
    StackingRegressor
)

from sklearn.linear_model import Ridge

from xgboost import XGBRegressor

from data_loader import load_data
from preprocessing import get_preprocessor


X, y = load_data()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

preprocessor = get_preprocessor()

X_train_scaled = preprocessor.fit_transform(
    X_train
)

rf = RandomForestRegressor(
    n_estimators=70,
    random_state=42,
    n_jobs=1
)

ridge = Ridge()

xgb = XGBRegressor(
    n_estimators=70,
    learning_rate=0.05,
    max_depth=5,
    random_state=42
)

estimators = [
    ("rf", rf),
    ("ridge", ridge),
    ("xgb", xgb)
]

stack = StackingRegressor(
    estimators=estimators,
    final_estimator=Ridge(),
    cv=3,
    passthrough=True,
    n_jobs=1
)

stack.fit(
    X_train_scaled,
    y_train
)

os.makedirs(
    "../models",
    exist_ok=True
)

joblib.dump(
    stack,
    "../models/stack_model.pkl",
    compress=3
)

joblib.dump(
    preprocessor,
    "../models/preprocessor.pkl"
)

print("Model training completed.")
print("Model saved successfully.")