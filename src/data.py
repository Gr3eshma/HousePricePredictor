from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

def load_data():
    """Return the California Housing dataset as a DataFrame."""
    housing = fetch_california_housing(as_frame=True)
    return housing.frame  # features + target 'MedHouseVal'

def split_data(df, test_size=0.2, random_state=42):
    X = df.drop(columns="MedHouseVal")
    y = df["MedHouseVal"]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)