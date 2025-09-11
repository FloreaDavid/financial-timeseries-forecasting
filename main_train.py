import pandas as pd
from src.data_loader import get_data
from src.preprocess import make_features
from src.model_forest import train_model_forest
import joblib
import os

# Lista de tickere
tickers = ["AAPL", "MSFT"]
dfs = []

for t in tickers:
    # 1. Descarcă date
    data = get_data(t, start="2000-01-01", end="2023-01-01")
    data["Ticker"] = t

    # 2. Features per ticker
    df_features = make_features(data, threshold=0.005)
    df_features["Ticker"] = t
    dfs.append(df_features)

# 3. Concatenează toate datele pentru training
df_all = pd.concat(dfs, ignore_index=True)

# 4. Features + target
features = ["MA5", "MA10", "Volatility", "Momentum"]

# 5. Train Random Forest pe toate datele
model, X_test, y_pred = train_model_forest(df_all, features)

# 6. Salvează modelul
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/random_forest_multi_ticker.pkl")
print("Model multi-ticker antrenat și salvat!")
