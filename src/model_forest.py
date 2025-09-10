# model_rf.py
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


def train_model_forest(df: pd.DataFrame, features, target="Target"):
    """
    Train a Random Forest model for predicting price movement.

    Parameters:
    - df: DataFrame with features + target
    - features: list of column names to use as features
    - target: name of target column

    Returns:
    - model: trained RandomForestClassifier
    - X_test: test features
    - y_pred: predictions on X_test
    """
    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        random_state=42,
        class_weight="balanced"  # ajută la dezechilibrele targetului
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    return model, X_test, y_pred
