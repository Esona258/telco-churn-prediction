import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


def load_telco_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # Fix TotalCharges (it contains blanks like " ")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Drop ID column
    df = df.drop(columns=["customerID"])

    return df


def make_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
):
    X = df.drop(columns=["Churn"])
    y = df["Churn"].map({"Yes": 1, "No": 0})

    cat_cols = X.select_dtypes(include="object").columns
    num_cols = X.select_dtypes(exclude="object").columns

    encoder = OneHotEncoder(
        drop="first",
        sparse_output=False,
        handle_unknown="ignore"
    )

    X_cat = encoder.fit_transform(X[cat_cols])
    X_num = X[num_cols].values
    X_final = np.hstack([X_num, X_cat])

    X_train, X_test, y_train, y_test = train_test_split(
        X_final, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    feature_names = list(num_cols) + list(encoder.get_feature_names_out(cat_cols))

    return X_train, X_test, y_train, y_test, encoder, cat_cols, num_cols, feature_names
