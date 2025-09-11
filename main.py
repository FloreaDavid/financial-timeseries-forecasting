import os
import joblib
import pandas as pd
from src.data_loader import get_data
from src.preprocess import make_features
from src.backtest import backtest

def main(ticker="AAPL", start="2000-01-01", end="2023-01-01"):
    # 1. Path pentru CSV-ul local
    csv_folder = "data"
    os.makedirs(csv_folder, exist_ok=True)
    csv_path = os.path.join(csv_folder, f"{ticker}.csv")

    # 2. Descarcă date dacă nu există
    if not os.path.exists(csv_path):
        print(f"Downloading data for {ticker}...")
        data = get_data(ticker, start=start, end=end, save_path=csv_folder)
    else:
        print(f"Loading local CSV for {ticker}...")
        data = pd.read_csv(csv_path, parse_dates=["Date"])

    # 4. Features + target
    df = make_features(data, threshold=0.005)
    features = ["MA5", "MA10", "Volatility", "Momentum"]

    # 5. Load model
    model_path = "models/random_forest_model.pkl"
    if not os.path.exists(model_path):
        print("Model not found! Trebuie să îl antrenezi mai întâi.")
        return
    model = joblib.load(model_path)
    print("Model loaded!")

    # 6. Predicții pe ultimele 20%
    X_test = df[features]
    y_pred = model.predict(X_test)

    # 7. Backtest
    backtest(X_test, y_pred, df["Return"])

if __name__ == "__main__":
    # Exemplu: poți schimba ticker-ul aici eg AAPL, MSFT, GOOG
    main(ticker="MSFT", start="2000-01-01", end="2023-01-01")
