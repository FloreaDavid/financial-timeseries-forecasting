# preprocess.py
import pandas as pd

def make_features(df: pd.DataFrame, threshold=0.005) -> pd.DataFrame:
    """
    Create features and target for buy/sell/hold.
    """
    df = df.copy()

    # Ensure numeric types
    df["Close"] = df["Close"].astype(float)
    df["Volume"] = df["Volume"].astype(float)

    # Compute returns
    df["Return"] = df["Close"].pct_change()
    df["Target"] = 0
    df.loc[df["Return"].shift(-1) > threshold, "Target"] = 1    # Buy
    df.loc[df["Return"].shift(-1) < -threshold, "Target"] = -1  # Sell

    # Features
    df["MA5"] = df["Close"].rolling(5).mean()
    df["MA10"] = df["Close"].rolling(10).mean()
    df["Volatility"] = df["Return"].rolling(10).std()
    df["Momentum"] = df["Close"] / df["Close"].shift(5) - 1

    df = df.dropna()
    return df
