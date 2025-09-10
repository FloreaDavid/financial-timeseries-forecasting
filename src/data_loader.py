import yfinance as yf
import pandas as pd

def get_data(ticker="AAPL", start="2015-01-01", end="2023-01-01", save_path=None):
    data = yf.download(ticker, start=start, end=end)
    data = data[["Close", "Volume"]]
    if save_path:
        data.to_csv(save_path)
    return data
