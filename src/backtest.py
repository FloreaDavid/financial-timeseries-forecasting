import matplotlib.pyplot as plt
import pandas as pd

def backtest(X_test: pd.DataFrame, y_pred, returns: pd.Series):
    """
    Backtest a trading strategy.

    Parameters:
    - X_test: DataFrame with test features
    - y_pred: model predictions (0/1)
    - returns: actual daily returns (aligned with X_test)
    """

    X_test = X_test.copy()
    X_test["Pred"] = y_pred

    X_test["Return"] = returns.reindex(X_test.index)

    # Long/short strategy: Pred=1 -> long, Pred=0 -> short
    X_test["Strategy"] = (X_test["Pred"] * 2 - 1) * X_test["Return"]

    # Cumulative returns
    cum_market = (1 + X_test["Return"]).cumprod()
    cum_strategy = (1 + X_test["Strategy"]).cumprod()

    # Plot
    plt.figure(figsize=(14,7))
    plt.plot(cum_market, label="Market", color='blue', linewidth=2)
    plt.plot(cum_strategy, label="Strategy", color='orange', linewidth=2)

    # Mark buy/sell points
    buy_signals = X_test[X_test["Pred"] == 1]
    sell_signals = X_test[X_test["Pred"] == 0]

    plt.scatter(buy_signals.index, cum_market.loc[buy_signals.index], marker='^', color='green', label='Buy', s=100)
    plt.scatter(sell_signals.index, cum_market.loc[sell_signals.index], marker='v', color='red', label='Sell', s=100)

    plt.title("Backtest Logistic Regression Strategy", fontsize=16)
    plt.xlabel("Date")
    plt.ylabel("Cumulative Returns")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Optional: print final returns
    print("Final Market Return: {:.2f}%".format((cum_market[-1] - 1) * 100))
    print("Final Strategy Return: {:.2f}%".format((cum_strategy[-1] - 1) * 100))

    return cum_market, cum_strategy
