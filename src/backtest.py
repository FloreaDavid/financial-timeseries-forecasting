# backtest.py
import matplotlib.pyplot as plt
import pandas as pd

def backtest(X_test: pd.DataFrame, y_pred, returns: pd.Series):
    """
    Backtest a strategy using predicted signals.
    """
    X_test = X_test.copy()
    X_test["Pred"] = y_pred
    X_test["Return"] = returns.reindex(X_test.index)

    # Strategy: Buy=1, Sell=-1, Hold=0
    X_test["Strategy"] = X_test["Pred"] * X_test["Return"]

    # Cumulative returns
    cum_market = (1 + X_test["Return"]).cumprod()
    cum_strategy = (1 + X_test["Strategy"]).cumprod()

    # Plot
    plt.figure(figsize=(14,7))
    plt.plot(cum_market, label="Market", color='blue', linewidth=2)
    plt.plot(cum_strategy, label="Strategy", color='orange', linewidth=2)

    # Mark buy/sell
    buy_signals = X_test[X_test["Pred"] == 1]
    sell_signals = X_test[X_test["Pred"] == -1]

    plt.scatter(buy_signals.index, cum_market.loc[buy_signals.index], marker='^', color='green', label='Buy', s=100)
    plt.scatter(sell_signals.index, cum_market.loc[sell_signals.index], marker='v', color='red', label='Sell', s=100)

    plt.title("Backtest Strategy", fontsize=16)
    plt.xlabel("Index")
    plt.ylabel("Cumulative Returns")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Final returns
    print("Final Market Return: {:.2f}%".format((cum_market.iloc[-1] - 1) * 100))
    print("Final Strategy Return: {:.2f}%".format((cum_strategy.iloc[-1] - 1) * 100))

    return cum_market, cum_strategy
