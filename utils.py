import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data():
    df = pd.read_csv("data/heart.csv")

    # If column name is condition, rename it
    if "condition" in df.columns:
        df.rename(columns={"condition": "target"}, inplace=True)

    return df


def preprocess_data(df):
    X = df.drop("target", axis=1)
    y = df["target"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return train_test_split(X_scaled, y, test_size=0.2, random_state=42), scaler
