# Multi-Model Stock Prediction & Ensemble Trading System

## Overview

A quantitative stock prediction research project that combines eight different machine learning and rule-based trading strategies to generate stock market signals.

The system evaluates individual models using out-of-sample performance and combines their predictions through ensemble voting.

## Prediction Models

1. LSTM – Long Short-Term Memory
2. Pairs Trading – Statistical arbitrage
3. Time-Series Momentum
4. Volatility-Adjusted Momentum
5. Trade Flow – Chaikin Money Flow
6. Random Forest
7. XGBoost
8. Transformer – Attention-based time-series prediction

## Key Features

- Historical OHLCV data collection using Yahoo Finance
- Deep learning-based stock prediction
- Rule-based quantitative strategies
- Out-of-sample model evaluation
- BUY / SELL / HOLD signal generation
- Equal-weight voting
- Performance-based ensemble weighting
- Probability-based soft voting
- Hit rate, Sharpe ratio, Brier score and confidence interval analysis

## Tech Stack

- Python
- TensorFlow / Keras
- Scikit-learn
- XGBoost
- NumPy
- Pandas
- yfinance
- Matplotlib

## Workflow

1. Fetch historical stock market data.
2. Prepare OHLCV features.
3. Train individual prediction models.
4. Generate trading signals.
5. Evaluate out-of-sample performance.
6. Calculate ensemble weights.
7. Generate the final market signal.

## Example Output

| Model | Signal |
|---|---|
| LSTM | HOLD |
| Pairs Trading | HOLD |
| TS Momentum | BUY |
| Vol-Adj Momentum | BUY |
| Trade Flow | HOLD |
| Random Forest | HOLD |
| XGBoost | HOLD |
| Transformer | HOLD |

**Example ensemble result:** BUY

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/stock-prediction-ensemble.git

cd stock-prediction-ensemble

pip install -r requirements.txt
```

## Execution

```bash
python main.py
```

## Disclaimer

This project is intended for educational and research purposes only. Predictions are not financial advice. Backtested performance does not guarantee future results.
