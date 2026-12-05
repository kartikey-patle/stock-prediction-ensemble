"""
Random Forest Alpha Model Bot
================================

Predicts next-session buy/sell direction for a target stock using a Random
Forest classifier trained on technical + cross-stock features — the same
directional-prediction goal as the LSTM bot, but a structurally different
model:

  - No sequence windows: each day is one feature row, not a 30-day tensor.
  - No feature scaling needed: tree splits are scale-invariant.
  - Trains in seconds, not minutes.
  - INTERPRETABLE: feature_importances_ tells you exactly which inputs the
    model actually relied on — the LSTM bot can't give you that.

Because tree ensembles are prone to overfitting on noisy financial data
(especially with many trees/deep trees), this bot checks itself two ways
before trusting the model: a standard chronological train/test split (like
the LSTM bot), AND a walk-forward time-series cross-validation across
multiple folds — a single lucky train/test split can look good by chance;
walk-forward CV is a much harder, more honest bar.

⚠️ DISCLAIMER: Educational tool, not financial advice. Backtested accuracy
does not guarantee future performance. No transaction costs or slippage
modeled. Never trade on this alone.

Requirements:
    pip install yfinance pandas numpy scikit-learn matplotlib joblib

Usage:
    python rf_alpha_bot.py --target AAPL --context MSFT GOOGL SPY
    python rf_alpha_bot.py --target AAPL --context MSFT GOOGL SPY --synthetic
    python rf_alpha_bot.py --predict-only --save-dir saved_rf_model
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
    horizon: int = 1                 # predict N sessions ahead

    n_estimators: int = 300
    max_depth: Optional[int] = 6
    min_samples_leaf: int = 20       # kept high-ish: guards against overfitting to noise
    n_cv_folds: int = 5

    buy_threshold: float = 0.55
    sell_threshold: float = 0.45
    test_frac: float = 0.2

    model_dir: str = "saved_rf_model"
    log_path: str = "rf_signal_log.csv"
    seed: int = 42


# ----------------------------------------------------------------------
# 1. Data loading (same cross-stock pattern as the LSTM bot)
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
# 2. Feature engineering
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

    # Random forests benefit from extra lag features — trees can pick up
    # non-linear interactions between them that a simpler model would miss.
    for lag in [1, 2, 3]:
        out[f"{prefix}_lag{lag}_ret"] = out[f"{prefix}_ret1"].shift(lag)

    return out


def build_feature_matrix(data: dict, cfg: Config) -> pd.DataFrame:
    frames = [add_technical_features(data[cfg.target], "tgt")]
    for t in cfg.context:
        frames.append(add_technical_features(data[t], t))
    feat = pd.concat(frames, axis=1)

    # Calendar features — cheap to add, trees can exploit day-of-week /
    # month effects if any genuinely exist (usually weak, but essentially free).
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
# 3. Train/test split + walk-forward CV
# ----------------------------------------------------------------------

def chronological_split(feat: pd.DataFrame, cfg: Config):
    feature_cols = [c for c in feat.columns if c != "label"]
    n = len(feat)
    n_test = int(n * cfg.test_frac)
    n_train = n - n_test

    X_train, y_train = feat[feature_cols].iloc[:n_train], feat["label"].iloc[:n_train]
    X_test, y_test = feat[feature_cols].iloc[n_train:], feat["label"].iloc[n_train:]
    test_dates = feat.index[n_train:]

    return X_train, y_train, X_test, y_test, test_dates, feature_cols


def walk_forward_cv(feat: pd.DataFrame, feature_cols: list, cfg: Config) -> dict:
    """TimeSeriesSplit: each fold trains on an expanding history and tests
    on the next chunk forward — never trains on the future to predict the
    past. A much harder, more honest check than one lucky train/test split."""
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, roc_auc_score

    X, y = feat[feature_cols], feat["label"]
    tscv = TimeSeriesSplit(n_splits=cfg.n_cv_folds)

    accs, aucs = [], []
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        model = RandomForestClassifier(
            n_estimators=cfg.n_estimators, max_depth=cfg.max_depth,
            min_samples_leaf=cfg.min_samples_leaf, random_state=cfg.seed, n_jobs=-1,
        )
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        probs = model.predict_proba(X.iloc[test_idx])[:, 1]
        preds = (probs >= 0.5).astype(int)
        acc = accuracy_score(y.iloc[test_idx], preds)
        try:
            auc = roc_auc_score(y.iloc[test_idx], probs)
        except ValueError:
            auc = float("nan")
        accs.append(acc)
        aucs.append(auc)
        print(f"    fold {fold+1}/{cfg.n_cv_folds}: n_train={len(train_idx)} n_test={len(test_idx)} "
              f"acc={acc:.3f} auc={auc:.3f}")

    return {"mean_acc": float(np.mean(accs)), "std_acc": float(np.std(accs)),
            "mean_auc": float(np.nanmean(aucs)), "std_auc": float(np.nanstd(aucs))}


# ----------------------------------------------------------------------
# 4. Model, backtest, signals
# ----------------------------------------------------------------------

def train_model(X_train, y_train, cfg: Config):
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(
        n_estimators=cfg.n_estimators, max_depth=cfg.max_depth,
        min_samples_leaf=cfg.min_samples_leaf, random_state=cfg.seed, n_jobs=-1,
    )
    model.fit(X_train, y_train)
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
# 5. Save / load
# ----------------------------------------------------------------------

def save_artifacts(model, feature_cols: list, cfg: Config, cv_results: dict, test_metrics: dict):
    import joblib
    os.makedirs(cfg.model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(cfg.model_dir, "rf_model.joblib"))
    with open(os.path.join(cfg.model_dir, "meta.json"), "w") as f:
        json.dump({
            "feature_cols": feature_cols, "target": cfg.target, "context": cfg.context,
            "horizon": cfg.horizon, "buy_threshold": cfg.buy_threshold, "sell_threshold": cfg.sell_threshold,
            "cv_results": cv_results, "test_metrics": test_metrics,
        }, f, indent=2)
    print(f"Saved model -> {cfg.model_dir}/ (rf_model.joblib, meta.json)")


def load_artifacts(model_dir: str):
    import joblib
    model_path = os.path.join(model_dir, "rf_model.joblib")
    meta_path = os.path.join(model_dir, "meta.json")
    if not (os.path.exists(model_path) and os.path.exists(meta_path)):
        raise FileNotFoundError(
            f"No saved model in '{model_dir}/'. Run once WITHOUT --predict-only first to train and save."
        )
    model = joblib.load(model_path)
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


def predict_only(model_dir: str = "saved_rf_model", synthetic: bool = False, log_path: str = "rf_signal_log.csv"):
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

def plot_feature_importance(model, feature_cols: list, top_n: int = 15,
                              save_path: str = "rf_feature_importance.png"):
    import matplotlib.pyplot as plt

    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=True)
    top = importances.tail(top_n)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.index, top.values, color="#2563eb")
    ax.set_title(f"Random Forest feature importance (top {top_n})")
    ax.set_xlabel("Gini importance")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved -> {save_path}")
    return save_path


def plot_backtest(bt: pd.DataFrame, cfg: Config, save_path: str = "rf_backtest_chart.png"):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(bt["date"], bt["strategy_cum"], color="#2563eb", label="RF strategy", linewidth=1.5)
    ax.plot(bt["date"], bt["buyhold_cum"], color="#9ca3af", label="Buy & hold", linewidth=1.3)
    ax.axhline(1.0, color="#e5e7eb", linewidth=0.8)
    ax.set_title(f"{cfg.target} — Random Forest strategy vs buy & hold (test period)")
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
    print(f"      (compare to ~0.50 baseline; consistently near 0.50 across folds means")
    print(f"       little to no real, generalizable edge — regardless of any single split's result)")

    print("\n[4/6] Training final model on chronological train/test split ...")
    X_train, y_train, X_test, y_test, test_dates, _ = chronological_split(feat, cfg)
    model = train_model(X_train, y_train, cfg)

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
                     "backtest_strategy_return": float(strat_total), "backtest_buyhold_return": float(bh_total)}
    save_artifacts(model, feature_cols, cfg, cv_results, test_metrics)

    if plot:
        plot_feature_importance(model, feature_cols)
        plot_backtest(bt, cfg)

    print(f"\nNext time, get tomorrow's signal instantly with:")
    print(f"  python {os.path.basename(sys.argv[0])} --predict-only --save-dir {cfg.model_dir}")

    return model, feature_cols, bt, live, cv_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Random Forest alpha model for stock buy/sell signals")
    parser.add_argument("--target", default="AAPL")
    parser.add_argument("--context", nargs="+", default=["MSFT", "GOOGL", "SPY"])
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--min-samples-leaf", type=int, default=20)
    parser.add_argument("--n-cv-folds", type=int, default=5)
    parser.add_argument("--buy-threshold", type=float, default=0.55)
    parser.add_argument("--sell-threshold", type=float, default=0.45)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--plot", action="store_true", default=True)
    parser.add_argument("--no-plot", dest="plot", action="store_false")
    parser.add_argument("--model-dir", default="saved_rf_model")
    parser.add_argument("--log-path", default="rf_signal_log.csv")
    parser.add_argument("--predict-only", action="store_true")
    args, unknown = parser.parse_known_args()

    if args.predict_only:
        predict_only(model_dir=args.model_dir, synthetic=args.synthetic, log_path=args.log_path)
    else:
        cfg = Config(
            target=args.target, context=args.context, start=args.start, end=args.end,
            horizon=args.horizon, n_estimators=args.n_estimators, max_depth=args.max_depth,
            min_samples_leaf=args.min_samples_leaf, n_cv_folds=args.n_cv_folds,
            buy_threshold=args.buy_threshold, sell_threshold=args.sell_threshold,
            model_dir=args.model_dir, log_path=args.log_path,
        )
        run(cfg, synthetic=args.synthetic, plot=args.plot)
