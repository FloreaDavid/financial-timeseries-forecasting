# Financial Time Series Forecasting

## 📌 Project Overview

This project explores **daily stock price movement prediction** and **backtesting a trading strategy** using Machine Learning.  
The goal is to demonstrate Python, financial data manipulation, and ML skills.

---


---

## 🧰 Technologies

- Python 3.10+
- Pandas, NumPy
- Matplotlib
- scikit-learn (RandomForestClassifier)
- joblib (saving/loading models)
- yfinance (stock data download)

---

## ⚙️ Features Implemented

1. **Download and save financial data** (`data_loader.py`).  
2. **Feature engineering** (`preprocess.py`):  
   - Daily returns (`Close.pct_change()`)  
   - Moving averages: `MA5`, `MA10`  
   - Volatility: rolling 7-day std  
   - Momentum: price difference over 5 days  
   - ML target: significant price movement (based on volatility)  
3. **ML models tried**:  
   - Logistic Regression (did not perform well)  
   - Random Forest (acceptable performance)  
   - Gradient Boosting (optional)  
4. **Backtesting** (`backtest.py`):  
   - Long/short strategy based on model predictions  
   - Market vs Strategy cumulative returns plot  
   - Buy/Sell signals plotted  
5. **Multi-stock support** (`main_predict_multi.py`):  
   - Backtest multiple tickers at once  
   - Uses a multi-stock trained model  

---

## 💡 Experiments & Challenges

- Logistic Regression predicted mostly buy → strategy overlaps with the market.  
- Random Forest improved performance, but shorter periods (e.g., 2020-2023) reduce efficiency.  
- CSV issues: `Date` column missing or string, `Close`/`Volume` had to be converted to float.  
- Short periods or single-ticker backtests can produce unstable results.  

---

## 📈 Final Results Example (example: AAPL + MSFT, 2000-2023)

- Final Market Return: 915.58%
- Final Strategy Return: 245.45%

