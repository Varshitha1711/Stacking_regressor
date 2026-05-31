from sklearn.datasets import fetch_california_housing
import pandas as pd


def load_data():

    housing = fetch_california_housing()

    X = pd.DataFrame(
        housing.data,
        columns=housing.feature_names
    )

    y = housing.target

    return X, y