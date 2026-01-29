import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from data_prep import load_telco_data, make_train_test


def main():
    csv_path = os.path.join("data", "telco-churn.csv")

    df = load_telco_data(csv_path)
    X_train, X_test, y_train, y_test, encoder, cat_cols, num_cols, feature_names = make_train_test(df)

    rf = RandomForestClassifier(
        n_estimators=300,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )
    rf.fit(X_train, y_train)

    y_proba = rf.predict_proba(X_test)[:, 1]
    print("ROC-AUC:", roc_auc_score(y_test, y_proba))

    os.makedirs("models", exist_ok=True)
    joblib.dump(rf, "models/random_forest_churn.pkl")
    print("Saved: models/random_forest_churn.pkl")


if __name__ == "__main__":
    main()
