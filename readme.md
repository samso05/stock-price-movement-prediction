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

---

## 📊 Empirical Results & Model Performance

The pipeline was evaluated across 5 chronological cross-validation folds (2019–2023) and a holdout backtest set.

### 1. Cross-Validation Performance (`TimeSeriesSplit`)

| Fold | Date Range | Precision | ROC-AUC |
| :--- | :--- | :--- | :--- |
| **Fold 1** | 2019-03-06 to 2020-02-20 | 0.5591 | 0.4773 |
| **Fold 2** | 2020-02-21 to 2021-02-05 | 0.5294 | 0.4774 |
| **Fold 3** | 2021-02-08 to 2022-01-24 | 0.5390 | 0.4933 |
| **Fold 4** | 2022-01-25 to 2023-01-11 | 0.4355 | 0.4974 |
| **Fold 5** | 2023-01-12 to 2023-12-29 | 0.6200 | 0.5544 |
| **Mean**   | **Overall Average** | **0.5366** | **0.5000** |

---

### 2. Holdout Backtest Results (Confidence Threshold = 0.55)

When applying a strict confidence filter ($P(\text{Up}) \ge 0.55$), the model traded selectively rather than taking daily positions:

- **Total Trading Days Evaluated:** 292 days
- **High-Confidence Signals Triggered:** 19 trades (~6.5% market exposure)
- **Cumulative Strategy Return:** **+7.88%**
- **Benchmark Market Return (Buy & Hold):** **+28.73%**

---

## 🔍 Model Performance Analysis & Insights

1. **Market Efficiency & Signal-to-Noise Ratio:**
   An overall mean ROC-AUC of **0.5000** demonstrates the Efficient Market Hypothesis in practice: daily stock price direction using solely technical indicators is heavily random and noisy.
2. **Selective Risk Reduction:**
   By filtering for predictions with $P \ge 0.55$, the model avoided long exposure during drawdowns, capturing a **+7.88%** gain while remaining in cash for 93.5% of the evaluation period.
3. **Benchmark Gap:**
   Due to low trade frequency (19 signals), the strategy missed out on the sustained bull run of the buy-and-hold benchmark (+28.73%).
