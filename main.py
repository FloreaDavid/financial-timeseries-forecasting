from src.data_loader import get_data
from src.model_forest import train_model_forest
from src.preprocess import make_features
from src.backtest import backtest

# 1. Load data
data = get_data("AAPL")

# 2. Features
df = make_features(data)

# 3. Train model
features = ["Close", "Volume", "MA7", "MA30", "Volatility"]
model, X_test, y_pred = train_model_forest(df, features)

# 4. Backtest
backtest(X_test, y_pred, df["Return"])

