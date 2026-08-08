# 📈 Stock Price Movement Prediction using Machine Learning

A time-series binary classification pipeline that predicts daily stock price direction (Up vs. Down) using technical indicators, `XGBoost`, and temporal validation (`TimeSeriesSplit`) to prevent look-ahead bias.

---

## 📌 Project Overview

Predicting exact stock prices is notoriously prone to overfitting due to market noise. This project frames the market prediction task as a **binary directional classification problem**:

$$\text{Target}_{t} = \begin{cases} 1 & \text{if } \text{Close}_{t+1} > \text{Close}_{t} \\ 0 & \text{otherwise} \end{cases}$$

Using historical daily Open-High-Low-Close-Volume (OHLCV) data, technical momentum/trend indicators are extracted to train an ensemble model evaluated strictly on out-of-sample temporal data.

---

## 🛠 Tech Stack

- **Data Acquisition:** `yfinance`
- **Feature Engineering:** `pandas-ta`, `pandas`, `numpy`
- **Machine Learning:** `scikit-learn`, `xgboost`
- **Validation:** `TimeSeriesSplit` (Rolling cross-validation)

---

## 📊 Features Engineered

We extract technical indicators across momentum, volatility, and trend channels:

| Feature Category | Indicators Used |
| :--- | :--- |
| **Momentum** | Relative Strength Index (`RSI_14`), 1-Day & 5-Day Returns |
| **Trend / Distance** | Moving Averages (`SMA_20`, `SMA_50`), Normalized Price Distance |
| **Volatility** | Average True Range (`ATR_14`), Volume % Change |
| **Oscillators** | Moving Average Convergence Divergence (`MACD`, Signal Line) |

---

## 🛡 Rigorous Time-Series Validation

Standard random K-Fold cross-validation suffers from **data leakage** in time-series datasets because future information leaks into past folds. 

To eliminate look-ahead bias, this project employs an expanding-window **`TimeSeriesSplit` (5 Folds)**:
