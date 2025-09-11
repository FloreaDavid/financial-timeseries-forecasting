# dataloader.py
import yfinance as yf
import pandas as pd

def get_data(ticker="AAPL", start="2000-01-01", end="2023-01-01", save_path=None):
    """
    Download stock data from Yahoo Finance and return a clean DataFrame.
    """
    data = yf.download(ticker, start=start, end=end)
    data = data[["Close", "Volume"]].copy()
    data.reset_index(inplace=True)  # Date becomes a column
    data["Close"] = data["Close"].astype(float)
    data["Volume"] = data["Volume"].astype(float)
    data.dropna(inplace=True)

    if save_path:
        if not save_path.endswith(".csv"):
            save_path = f"{save_path}/{ticker}.csv"
        data.to_csv(save_path, index=False)

    return data
