"""
XGBoost (Gradient Boosting) Alpha Model Bot
==============================================

Predicts next-session buy/sell direction using gradient-boosted trees —
same directional goal as the Random Forest and LSTM bots, but a
structurally different training mechanic worth understanding:

  - Random Forest: many trees trained INDEPENDENTLY in parallel, then
    averaged (bagging). Adding more trees mostly just reduces variance.
  - XGBoost: trees trained SEQUENTIALLY, each new tree specifically
    correcting the errors the current ensemble is still making (boosting).
    This can capture more signal, but also means it can keep "trying
    harder" to fit noise in the training set if left unchecked — which is
    exactly why EARLY STOPPING matters here in a way it doesn't for Random
    Forest: you watch validation performance round by round and stop the
    moment it stops improving, rather than training a fixed tree count.

Everything else — cross-stock feature engineering, walk-forward CV honesty
check, train/predict-only workflow, feature importance — follows the same
pattern as the Random Forest bot, so the two are a fair apples-to-apples
comparison on the same data.

⚠️ DISCLAIMER: Educational tool, not financial advice. Backtested accuracy
does not guarantee future performance. No transaction costs or slippage
modeled. Never trade on this alone.

Requirements:
    pip install yfinance pandas numpy scikit-learn xgboost matplotlib joblib

Usage:
    python xgboost_alpha_bot.py --target AAPL --context MSFT GOOGL SPY
    python xgboost_alpha_bot.py --target AAPL --context MSFT GOOGL SPY --synthetic
    python xgboost_alpha_bot.py --predict-only --model-dir saved_xgb_model
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

MARKET_TZ = "America/New_York"


def market_today() -> pd.Timestamp:
    now_et = datetime.now(ZoneInfo(MARKET_TZ))
    return pd.Timestamp(now_et.date())


# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------

@dataclass
class Config:
    target: str = "AAPL"
    context: List[str] = field(default_factory=lambda: ["MSFT", "GOOGL", "SPY"])
    start: str = "2015-01-01"
    end: Optional[str] = None
    horizon: int = 1

    n_estimators: int = 500          # max boosting rounds (early stopping usually cuts this short)
    learning_rate: float = 0.03      # smaller = more conservative, needs more rounds
    max_depth: int = 3               # shallow trees are standard for boosting (unlike RF's deeper trees)
    subsample: float = 0.8           # row subsampling per round, fights overfitting
    colsample_bytree: float = 0.8    # feature subsampling per tree, fights overfitting
    reg_alpha: float = 0.1           # L1 regularization
    reg_lambda: float = 1.0          # L2 regularization
    early_stopping_rounds: int = 30
    n_cv_folds: int = 5

    buy_threshold: float = 0.55
    sell_threshold: float = 0.45
    test_frac: float = 0.2
    val_frac: float = 0.15           # carved out of the training portion, for early stopping

    model_dir: str = "saved_xgb_model"
    log_path: str = "xgb_signal_log.csv"
    seed: int = 42


# ----------------------------------------------------------------------
# 1. Data loading (identical pattern to the RF/LSTM bots)
# ----------------------------------------------------------------------

def load_real_data(cfg: Config) -> dict:
    import yfinance as yf

    tickers = [cfg.target] + cfg.context
    end = cfg.end
    if end is None:
        end = (market_today() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    data = {}
    for t in tickers:
        df = yf.download(t, start=cfg.start, end=end, progress=False, auto_adjust=True)
        if df.empty:
            raise ValueError(f"No data returned for {t}. Check the ticker symbol.")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        data[t] = df
        print(f"  {t}: fetched {cfg.start} to {end}, last close on {df.index[-1].date()}")
    return data


def load_synthetic_data(cfg: Config, n_days: int = 1500) -> dict:
    rng = np.random.default_rng(cfg.seed)
    tickers = [cfg.target] + cfg.context
    today = market_today()
    dates = pd.bdate_range(end=today, periods=n_days)
    n_days = len(dates)

    market_factor = rng.normal(0, 0.008, n_days).cumsum()
    data = {}
    for t in tickers:
        idio = rng.normal(0, 0.012, n_days).cumsum()
        beta = 0.5 + 0.5 * rng.random()
        log_price = 4.5 + beta * market_factor + idio
        close = np.exp(log_price)
        high = close * (1 + np.abs(rng.normal(0, 0.005, n_days)))
        low = close * (1 - np.abs(rng.normal(0, 0.005, n_days)))
        open_ = close * (1 + rng.normal(0, 0.003, n_days))
        volume = rng.integers(1_000_000, 10_000_000, n_days)
        data[t] = pd.DataFrame(
            {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=dates
        )
    return data


# ----------------------------------------------------------------------
# 2. Feature engineering (identical to the RF bot, for a fair comparison)
# ----------------------------------------------------------------------

def add_technical_features(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    close = df["Close"]

    out[f"{prefix}_ret1"] = close.pct_change(1, fill_method=None)
    out[f"{prefix}_ret5"] = close.pct_change(5, fill_method=None)
    out[f"{prefix}_ret10"] = close.pct_change(10, fill_method=None)
    out[f"{prefix}_ma10_ratio"] = close / close.rolling(10).mean() - 1
    out[f"{prefix}_ma30_ratio"] = close / close.rolling(30).mean() - 1
    out[f"{prefix}_vol10"] = out[f"{prefix}_ret1"].rolling(10).std()
    out[f"{prefix}_vol30"] = out[f"{prefix}_ret1"].rolling(30).std()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    out[f"{prefix}_rsi14"] = 100 - (100 / (1 + rs))

    out[f"{prefix}_vol_chg"] = df["Volume"].pct_change(1, fill_method=None)

    for lag in [1, 2, 3]:
        out[f"{prefix}_lag{lag}_ret"] = out[f"{prefix}_ret1"].shift(lag)

    return out


def build_feature_matrix(data: dict, cfg: Config) -> pd.DataFrame:
    frames = [add_technical_features(data[cfg.target], "tgt")]
    for t in cfg.context:
        frames.append(add_technical_features(data[t], t))
    feat = pd.concat(frames, axis=1)

    feat["day_of_week"] = feat.index.dayofweek
    feat["month"] = feat.index.month

    close = data[cfg.target]["Close"]
    future_ret = close.shift(-cfg.horizon) / close - 1
    feat["label"] = (future_ret > 0).astype(int)

    return feat.dropna()


def build_live_features(data: dict, cfg: Config) -> pd.DataFrame:
    frames = [add_technical_features(data[cfg.target], "tgt")]
    for t in cfg.context:
        frames.append(add_technical_features(data[t], t))
    feat = pd.concat(frames, axis=1)
    feat["day_of_week"] = feat.index.dayofweek
    feat["month"] = feat.index.month
    return feat.dropna()


# ----------------------------------------------------------------------
# 3. Train/val/test split (three-way — XGBoost needs a val set for early stopping)
# ----------------------------------------------------------------------

def chronological_split(feat: pd.DataFrame, cfg: Config):
    feature_cols = [c for c in feat.columns if c != "label"]
    n = len(feat)
    n_test = int(n * cfg.test_frac)
    n_val = int(n * cfg.val_frac)
    n_train = n - n_test - n_val

    X_train, y_train = feat[feature_cols].iloc[:n_train], feat["label"].iloc[:n_train]
    X_val, y_val = feat[feature_cols].iloc[n_train:n_train + n_val], feat["label"].iloc[n_train:n_train + n_val]
    X_test, y_test = feat[feature_cols].iloc[n_train + n_val:], feat["label"].iloc[n_train + n_val:]
    test_dates = feat.index[n_train + n_val:]

    return X_train, y_train, X_val, y_val, X_test, y_test, test_dates, feature_cols


def walk_forward_cv(feat: pd.DataFrame, feature_cols: list, cfg: Config) -> dict:
    """Same honesty check as the RF bot: TimeSeriesSplit walk-forward CV,
    a much harder bar than trusting a single train/test split. Each fold
    uses a small internal validation slice (last 15% of that fold's
    training data) purely for early stopping."""
    from sklearn.model_selection import TimeSeriesSplit
    from xgboost import XGBClassifier
    from sklearn.metrics import accuracy_score, roc_auc_score

    X, y = feat[feature_cols], feat["label"]
    tscv = TimeSeriesSplit(n_splits=cfg.n_cv_folds)

    accs, aucs, best_iters = [], [], []
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        n_inner_val = max(1, int(len(train_idx) * 0.15))
        inner_train_idx, inner_val_idx = train_idx[:-n_inner_val], train_idx[-n_inner_val:]

        model = XGBClassifier(
            n_estimators=cfg.n_estimators, learning_rate=cfg.learning_rate, max_depth=cfg.max_depth,
            subsample=cfg.subsample, colsample_bytree=cfg.colsample_bytree,
            reg_alpha=cfg.reg_alpha, reg_lambda=cfg.reg_lambda,
            eval_metric="logloss", early_stopping_rounds=cfg.early_stopping_rounds,
            random_state=cfg.seed, n_jobs=-1,
        )
        model.fit(X.iloc[inner_train_idx], y.iloc[inner_train_idx],
                  eval_set=[(X.iloc[inner_val_idx], y.iloc[inner_val_idx])], verbose=False)

        probs = model.predict_proba(X.iloc[test_idx])[:, 1]
        preds = (probs >= 0.5).astype(int)
        acc = accuracy_score(y.iloc[test_idx], preds)
        try:
            auc = roc_auc_score(y.iloc[test_idx], probs)
        except ValueError:
            auc = float("nan")
        accs.append(acc)
        aucs.append(auc)
        best_iters.append(model.best_iteration if model.best_iteration is not None else cfg.n_estimators)
        print(f"    fold {fold+1}/{cfg.n_cv_folds}: n_train={len(train_idx)} n_test={len(test_idx)} "
              f"acc={acc:.3f} auc={auc:.3f} best_iter={best_iters[-1]}")

    return {"mean_acc": float(np.mean(accs)), "std_acc": float(np.std(accs)),
            "mean_auc": float(np.nanmean(aucs)), "std_auc": float(np.nanstd(aucs)),
            "mean_best_iter": float(np.mean(best_iters))}


# ----------------------------------------------------------------------
# 4. Model, backtest, signals
# ----------------------------------------------------------------------

def train_model(X_train, y_train, X_val, y_val, cfg: Config):
    from xgboost import XGBClassifier
    model = XGBClassifier(
        n_estimators=cfg.n_estimators, learning_rate=cfg.learning_rate, max_depth=cfg.max_depth,
        subsample=cfg.subsample, colsample_bytree=cfg.colsample_bytree,
        reg_alpha=cfg.reg_alpha, reg_lambda=cfg.reg_lambda,
        eval_metric="logloss", early_stopping_rounds=cfg.early_stopping_rounds,
        random_state=cfg.seed, n_jobs=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_val, y_val)], verbose=False)
    return model


def probs_to_signals(probs: np.ndarray, cfg: Config) -> np.ndarray:
    signals = np.full(probs.shape, "HOLD", dtype=object)
    signals[probs >= cfg.buy_threshold] = "BUY"
    signals[probs <= cfg.sell_threshold] = "SELL"
    return signals


def backtest(test_dates, probs, y_test, close_prices: pd.Series, cfg: Config) -> pd.DataFrame:
    signals = probs_to_signals(probs, cfg)
    aligned_close = close_prices.reindex(test_dates)
    daily_ret = aligned_close.pct_change(fill_method=None).shift(-1).fillna(0)

    position = np.where(signals == "BUY", 1, 0)
    strategy_ret = position * daily_ret.values

    result = pd.DataFrame({
        "date": test_dates, "signal": signals, "prob_up": probs,
        "actual_up": y_test.values, "strategy_ret": strategy_ret, "buyhold_ret": daily_ret.values,
    })
    result["strategy_cum"] = (1 + result["strategy_ret"]).cumprod()
    result["buyhold_cum"] = (1 + result["buyhold_ret"]).cumprod()
    return result


def predict_next_day(model, feature_cols, data: dict, cfg: Config) -> dict:
    live_feat = build_live_features(data, cfg)
    live_feat = live_feat[feature_cols]

    latest_row = live_feat.iloc[[-1]]
    prob_up = float(model.predict_proba(latest_row)[0, 1])
    signal = "BUY" if prob_up >= cfg.buy_threshold else \
             "SELL" if prob_up <= cfg.sell_threshold else "HOLD"

    last_known_date = live_feat.index[-1]
    next_trading_day = last_known_date + pd.tseries.offsets.BDay(cfg.horizon)

    today_et = market_today()
    expected_next = last_known_date + pd.tseries.offsets.BDay(1)
    is_stale = expected_next.normalize() < today_et.normalize()

    return {
        "as_of_date": last_known_date, "predicted_for": next_trading_day,
        "prob_up": prob_up, "signal": signal,
        "today_market_date": today_et, "is_stale": is_stale,
    }


# ----------------------------------------------------------------------
# 5. Save / load / logging
# ----------------------------------------------------------------------

def save_artifacts(model, feature_cols: list, cfg: Config, cv_results: dict, test_metrics: dict):
    os.makedirs(cfg.model_dir, exist_ok=True)
    model.save_model(os.path.join(cfg.model_dir, "xgb_model.json"))
    with open(os.path.join(cfg.model_dir, "meta.json"), "w") as f:
        json.dump({
            "feature_cols": feature_cols, "target": cfg.target, "context": cfg.context,
            "horizon": cfg.horizon, "buy_threshold": cfg.buy_threshold, "sell_threshold": cfg.sell_threshold,
            "cv_results": cv_results, "test_metrics": test_metrics,
        }, f, indent=2)
    print(f"Saved model -> {cfg.model_dir}/ (xgb_model.json, meta.json)")


def load_artifacts(model_dir: str):
    from xgboost import XGBClassifier
    model_path = os.path.join(model_dir, "xgb_model.json")
    meta_path = os.path.join(model_dir, "meta.json")
    if not (os.path.exists(model_path) and os.path.exists(meta_path)):
        raise FileNotFoundError(
            f"No saved model in '{model_dir}/'. Run once WITHOUT --predict-only first to train and save."
        )
    model = XGBClassifier()
    model.load_model(model_path)
    with open(meta_path) as f:
        meta = json.load(f)
    cfg = Config(target=meta["target"], context=meta["context"], horizon=meta["horizon"],
                 buy_threshold=meta["buy_threshold"], sell_threshold=meta["sell_threshold"])
    return model, meta["feature_cols"], cfg


def log_signal(row: dict, log_path: str):
    df_row = pd.DataFrame([row])
    if os.path.exists(log_path):
        df_row.to_csv(log_path, mode="a", header=False, index=False)
    else:
        df_row.to_csv(log_path, mode="w", header=True, index=False)


def predict_only(model_dir: str = "saved_xgb_model", synthetic: bool = False, log_path: str = "xgb_signal_log.csv"):
    model, feature_cols, cfg = load_artifacts(model_dir)
    data = load_synthetic_data(cfg) if synthetic else load_real_data(cfg)
    live = predict_next_day(model, feature_cols, data, cfg)

    print(f"Target                  : {cfg.target}")
    print(f"Today (US market date)  : {live['today_market_date'].date()}")
    print(f"Data as of              : {live['as_of_date'].date()}")
    print(f"Signal for              : {live['predicted_for'].date()}  (next trading day)")
    print(f"Prob(up)                : {live['prob_up']:.3f}")
    print(f">>> SIGNAL: {live['signal']}  ({cfg.target}) <<<")

    if live["is_stale"]:
        print(f"\n⚠ WARNING: data may be behind the real US market date. If real data, this")
        print(f"  usually means yfinance hasn't updated for today's session yet, or markets")
        print(f"  are closed (weekend/holiday).")

    log_signal({
        "run_timestamp": datetime.now().isoformat(timespec="seconds"),
        "ticker": cfg.target,
        "as_of_date": live["as_of_date"].strftime("%Y-%m-%d"),
        "predicted_for": live["predicted_for"].strftime("%Y-%m-%d"),
        "prob_up": round(live["prob_up"], 4),
        "signal": live["signal"],
    }, log_path)

    return live


# ----------------------------------------------------------------------
# 6. Charts
# ----------------------------------------------------------------------

def plot_training_curve(model, save_path: str = "xgb_training_curve.png"):
    """The chart Random Forest structurally can't give you: how train vs
    validation error evolved round-by-round, and exactly where early
    stopping intervened. A widening gap between the two lines is the
    classic overfitting signature."""
    import matplotlib.pyplot as plt

    results = model.evals_result()
    train_loss = results["validation_0"]["logloss"]
    val_loss = results["validation_1"]["logloss"]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(train_loss, label="train logloss", color="#2563eb")
    ax.plot(val_loss, label="validation logloss", color="#e74c3c")
    if model.best_iteration is not None:
        ax.axvline(model.best_iteration, color="#111827", linestyle="--", linewidth=1,
                   label=f"early stop @ round {model.best_iteration}")
    ax.set_xlabel("boosting round")
    ax.set_ylabel("log loss")
    ax.set_title("Training curve — where early stopping kicked in")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved -> {save_path}")
    return save_path


def plot_feature_importance(model, feature_cols: list, top_n: int = 15,
                              save_path: str = "xgb_feature_importance.png"):
    import matplotlib.pyplot as plt

    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=True)
    top = importances.tail(top_n)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.index, top.values, color="#2563eb")
    ax.set_title(f"XGBoost feature importance (top {top_n})")
    ax.set_xlabel("importance (gain)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved -> {save_path}")
    return save_path


def plot_backtest(bt: pd.DataFrame, cfg: Config, save_path: str = "xgb_backtest_chart.png"):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(bt["date"], bt["strategy_cum"], color="#2563eb", label="XGBoost strategy", linewidth=1.5)
    ax.plot(bt["date"], bt["buyhold_cum"], color="#9ca3af", label="Buy & hold", linewidth=1.3)
    ax.axhline(1.0, color="#e5e7eb", linewidth=0.8)
    ax.set_title(f"{cfg.target} — XGBoost strategy vs buy & hold (test period)")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved -> {save_path}")
    return save_path


# ----------------------------------------------------------------------
# 7. Main pipeline
# ----------------------------------------------------------------------

def run(cfg: Config, synthetic: bool = False, plot: bool = True):
    print(f"[1/6] Loading data (synthetic={synthetic}) ...")
    data = load_synthetic_data(cfg) if synthetic else load_real_data(cfg)

    print("[2/6] Engineering features (target + cross-stock context) ...")
    feat = build_feature_matrix(data, cfg)
    feature_cols = [c for c in feat.columns if c != "label"]
    print(f"      -> {feat.shape[0]} rows, {len(feature_cols)} features")

    print(f"\n[3/6] Walk-forward cross-validation ({cfg.n_cv_folds} folds) — the honest check ...")
    cv_results = walk_forward_cv(feat, feature_cols, cfg)
    print(f"      -> CV mean accuracy = {cv_results['mean_acc']:.3f} (±{cv_results['std_acc']:.3f})")
    print(f"      -> CV mean AUC      = {cv_results['mean_auc']:.3f} (±{cv_results['std_auc']:.3f})")
    print(f"      -> mean early-stopping round = {cv_results['mean_best_iter']:.0f} "
          f"(of max {cfg.n_estimators})")
    print(f"      (compare to ~0.50 baseline; consistently near 0.50 across folds means")
    print(f"       little to no real, generalizable edge — regardless of any single split's result)")

    print("\n[4/6] Training final model on chronological train/val/test split ...")
    X_train, y_train, X_val, y_val, X_test, y_test, test_dates, _ = chronological_split(feat, cfg)
    model = train_model(X_train, y_train, X_val, y_val, cfg)
    print(f"      -> stopped at boosting round {model.best_iteration} (of max {cfg.n_estimators})")

    from sklearn.metrics import accuracy_score, roc_auc_score
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    test_acc = accuracy_score(y_test, preds)
    try:
        test_auc = roc_auc_score(y_test, probs)
    except ValueError:
        test_auc = float("nan")
    print(f"      -> held-out test accuracy = {test_acc:.3f}, AUC = {test_auc:.3f}")

    print("\n[5/6] Backtesting on test period (long-only, no fees/slippage modeled) ...")
    close_prices = data[cfg.target]["Close"]
    bt = backtest(test_dates, probs, y_test, close_prices, cfg)
    strat_total = bt["strategy_cum"].iloc[-1] - 1
    bh_total = bt["buyhold_cum"].iloc[-1] - 1
    print(f"      -> Strategy total return : {strat_total:+.2%}")
    print(f"      -> Buy & Hold total return: {bh_total:+.2%}")

    print("\n[6/6] Predicting next trading day + saving model ...")
    live = predict_next_day(model, feature_cols, data, cfg)
    print(f"  Today (US market date) : {live['today_market_date'].date()}")
    print(f"  Data as of              : {live['as_of_date'].date()}")
    print(f"  Signal for              : {live['predicted_for'].date()}")
    print(f"  Prob(up)                : {live['prob_up']:.3f}")
    print(f"  >>> SIGNAL: {live['signal']}  ({cfg.target}) <<<")
    if live["is_stale"]:
        print(f"  ⚠ Data may be behind today's US market date (see predict-only for details).")

    log_signal({
        "run_timestamp": datetime.now().isoformat(timespec="seconds"),
        "ticker": cfg.target,
        "as_of_date": live["as_of_date"].strftime("%Y-%m-%d"),
        "predicted_for": live["predicted_for"].strftime("%Y-%m-%d"),
        "prob_up": round(live["prob_up"], 4),
        "signal": live["signal"],
    }, cfg.log_path)

    test_metrics = {"test_accuracy": test_acc, "test_auc": test_auc,
                     "backtest_strategy_return": float(strat_total), "backtest_buyhold_return": float(bh_total),
                     "best_iteration": int(model.best_iteration)}
    save_artifacts(model, feature_cols, cfg, cv_results, test_metrics)

    if plot:
        plot_training_curve(model)
        plot_feature_importance(model, feature_cols)
        plot_backtest(bt, cfg)

    print(f"\nNext time, get tomorrow's signal instantly with:")
    print(f"  python {os.path.basename(sys.argv[0])} --predict-only --model-dir {cfg.model_dir}")

    return model, feature_cols, bt, live, cv_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="XGBoost gradient boosting alpha model for stock buy/sell signals")
    parser.add_argument("--target", default="AAPL")
    parser.add_argument("--context", nargs="+", default=["MSFT", "GOOGL", "SPY"])
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.8)
    parser.add_argument("--reg-alpha", type=float, default=0.1)
    parser.add_argument("--reg-lambda", type=float, default=1.0)
    parser.add_argument("--early-stopping-rounds", type=int, default=30)
    parser.add_argument("--n-cv-folds", type=int, default=5)
    parser.add_argument("--buy-threshold", type=float, default=0.55)
    parser.add_argument("--sell-threshold", type=float, default=0.45)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--plot", action="store_true", default=True)
    parser.add_argument("--no-plot", dest="plot", action="store_false")
    parser.add_argument("--model-dir", default="saved_xgb_model")
    parser.add_argument("--log-path", default="xgb_signal_log.csv")
    parser.add_argument("--predict-only", action="store_true")
    args, unknown = parser.parse_known_args()

    if args.predict_only:
        predict_only(model_dir=args.model_dir, synthetic=args.synthetic, log_path=args.log_path)
    else:
        cfg = Config(
            target=args.target, context=args.context, start=args.start, end=args.end,
            horizon=args.horizon, n_estimators=args.n_estimators, learning_rate=args.learning_rate,
            max_depth=args.max_depth, subsample=args.subsample, colsample_bytree=args.colsample_bytree,
            reg_alpha=args.reg_alpha, reg_lambda=args.reg_lambda,
            early_stopping_rounds=args.early_stopping_rounds, n_cv_folds=args.n_cv_folds,
            buy_threshold=args.buy_threshold, sell_threshold=args.sell_threshold,
            model_dir=args.model_dir, log_path=args.log_path,
        )
        run(cfg, synthetic=args.synthetic, plot=args.plot)
