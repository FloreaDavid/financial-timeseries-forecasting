import pandas as pd

def make_features(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()
    df["Return"] = df["Close"].pct_change()
    df["MA7"] = df["Close"].rolling(7).mean()
    df["MA30"] = df["Close"].rolling(30).mean()
    df["Volatility"] = df["Return"].rolling(7).std()
    threshold = df['Return'].rolling(7).std()
    df['Target'] = (df['Return'].shift(-1) > threshold).astype(int)
    df = df.dropna()

    return df
