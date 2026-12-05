"""
Transformer Time-Series Alpha Model Bot
==========================================

Predicts next-session buy/sell direction using a Transformer encoder
(self-attention), applied to a 30-day window of price/volume features —
the fifth and structurally most different architecture in this set:

  - vs. LSTM: the LSTM processes the 30-day window step by step through a
    hidden state, so information from day 1 has to survive 29 sequential
    updates to influence day 30's prediction (it decays). A Transformer
    has no recurrence at all — via SELF-ATTENTION, every day in the window
    can directly relate to every other day in one step, with no decay by
    distance. The trade-off: without recurrence, the model has no innate
    sense of order, so POSITIONAL ENCODING is added explicitly to inject
    "this is day 3 of 30" information the attention mechanism can use.
  - vs. Random Forest / XGBoost / the MLP bot: those all see one day's
    flat feature snapshot at a time. This bot, like the LSTM, sees the
    whole 30-day sequence as its input — closer to how a person would
    actually look at a chart.

Interpretability angle: instead of feature importance, this bot extracts
and visualizes ATTENTION WEIGHTS — literally which days in the lookback
window the model focused on most when making its most recent prediction.
That's a genuinely Transformer-specific diagnostic, not available from any
of the other architectures in this set.

Uses the SAME feature set and sequence-windowing approach as the LSTM bot
(not the flat-feature set used by the tree/MLP bots), since both are
sequence models operating on the same kind of input — a fair, direct
comparison to the LSTM specifically.

⚠️ DISCLAIMER: Educational tool, not financial advice. Backtested accuracy
does not guarantee future performance. No transaction costs or slippage
modeled. Never trade on this alone. Transformers are data-hungry and can
overfit small datasets (like single-stock daily data) more easily than
their reputation from large-scale NLP might suggest — watch the
train/validation gap closely.

Requirements:
    pip install yfinance pandas numpy scikit-learn tensorflow matplotlib joblib

Usage:
    python transformer_alpha_bot.py --target AAPL --context MSFT GOOGL SPY
    python transformer_alpha_bot.py --target AAPL --context MSFT GOOGL SPY --synthetic
    python transformer_alpha_bot.py --predict-only --model-dir saved_transformer_model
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
    lookback: int = 30               # sequence window length, same as the LSTM bot

    d_model: int = 32                # embedding dimension after the input projection
    num_heads: int = 4
    ff_dim: int = 64                 # feed-forward layer width inside each encoder block
    num_blocks: int = 2              # stacked transformer encoder blocks
    dropout: float = 0.2
    learning_rate: float = 1e-3
    epochs: int = 150
    batch_size: int = 32
    patience: int = 15
    n_cv_folds: int = 3              # fewer than the other bots — Transformer training is heavier

    buy_threshold: float = 0.55
    sell_threshold: float = 0.45
    test_frac: float = 0.15
    val_frac: float = 0.15

    model_dir: str = "saved_transformer_model"
    log_path: str = "transformer_signal_log.csv"
    seed: int = 42


# ----------------------------------------------------------------------
# 1. Data loading (same cross-stock pattern as every other bot)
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
# 2. Feature engineering (same feature set as the LSTM bot — a fair,
#    direct comparison since both are sequence models on the same input)
# ----------------------------------------------------------------------

def add_technical_features(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    close = df["Close"]

    out[f"{prefix}_ret1"] = close.pct_change(1, fill_method=None)
    out[f"{prefix}_ret5"] = close.pct_change(5, fill_method=None)
    out[f"{prefix}_ma10_ratio"] = close / close.rolling(10).mean() - 1
    out[f"{prefix}_ma30_ratio"] = close / close.rolling(30).mean() - 1
    out[f"{prefix}_vol10"] = out[f"{prefix}_ret1"].rolling(10).std()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    out[f"{prefix}_rsi14"] = 100 - (100 / (1 + rs))

    out[f"{prefix}_vol_chg"] = df["Volume"].pct_change(1, fill_method=None)

    return out


def build_feature_matrix(data: dict, cfg: Config) -> pd.DataFrame:
    frames = [add_technical_features(data[cfg.target], "tgt")]
    for t in cfg.context:
        frames.append(add_technical_features(data[t], t))
    feat = pd.concat(frames, axis=1)

    close = data[cfg.target]["Close"]
    future_ret = close.shift(-cfg.horizon) / close - 1
    feat["label"] = (future_ret > 0).astype(int)

    return feat.dropna()


def build_live_features(data: dict, cfg: Config) -> pd.DataFrame:
    frames = [add_technical_features(data[cfg.target], "tgt")]
    for t in cfg.context:
        frames.append(add_technical_features(data[t], t))
    return pd.concat(frames, axis=1).dropna()


# ----------------------------------------------------------------------
# 3. Sequence building + scaling (identical approach to the LSTM bot)
# ----------------------------------------------------------------------

def make_sequences(feat: pd.DataFrame, cfg: Config):
    from sklearn.preprocessing import StandardScaler

    feature_cols = [c for c in feat.columns if c != "label"]
    X_raw = feat[feature_cols].values
    y_raw = feat["label"].values
    dates = feat.index

    n = len(feat)
    n_test = int(n * cfg.test_frac)
    n_val = int(n * cfg.val_frac)
    n_train = n - n_val - n_test

    scaler = StandardScaler()
    scaler.fit(X_raw[:n_train])
    X_scaled = scaler.transform(X_raw)

    def to_sequences(X, y, start, end):
        xs, ys, idx = [], [], []
        for i in range(max(start, cfg.lookback), end):
            xs.append(X[i - cfg.lookback:i])
            ys.append(y[i])
            idx.append(i)
        return np.array(xs), np.array(ys), idx

    X_train, y_train, _ = to_sequences(X_scaled, y_raw, 0, n_train)
    X_val, y_val, _ = to_sequences(X_scaled, y_raw, n_train, n_train + n_val)
    X_test, y_test, test_idx = to_sequences(X_scaled, y_raw, n_train + n_val, n)

    test_dates = dates[test_idx]
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), test_dates, feature_cols, scaler


# ----------------------------------------------------------------------
# 4. Transformer model
# ----------------------------------------------------------------------

def positional_encoding(length: int, depth: int) -> np.ndarray:
    """Standard sinusoidal positional encoding ('Attention Is All You
    Need'). Without this, self-attention has no notion of day order at
    all — it would treat the window as an unordered SET of 30 days, not a
    sequence. This is what lets the model know 'this is 3 days ago' vs
    '20 days ago'."""
    positions = np.arange(length)[:, np.newaxis]
    depths = np.arange(depth)[np.newaxis, :] / depth
    angle_rates = 1 / (10000 ** (2 * (depths // 2) * 2 / depth))
    angle_rads = positions * angle_rates
    pos_encoding = np.zeros((length, depth))
    pos_encoding[:, 0::2] = np.sin(angle_rads[:, 0::2])
    pos_encoding[:, 1::2] = np.cos(angle_rads[:, 1::2])
    return pos_encoding.astype("float32")


def build_model(lookback: int, n_features: int, cfg: Config):
    from tensorflow import keras
    from tensorflow.keras import layers
    import tensorflow as tf

    keras.utils.set_random_seed(cfg.seed)

    inputs = layers.Input(shape=(lookback, n_features))
    x = layers.Dense(cfg.d_model)(inputs)

    pos_enc = tf.constant(positional_encoding(lookback, cfg.d_model))
    x = x + pos_enc

    last_attn_scores = None
    for _ in range(cfg.num_blocks):
        attn_out, attn_scores = layers.MultiHeadAttention(
            num_heads=cfg.num_heads, key_dim=cfg.d_model // cfg.num_heads, dropout=cfg.dropout
        )(x, x, return_attention_scores=True)
        x = layers.LayerNormalization(epsilon=1e-6)(x + attn_out)

        ff = layers.Dense(cfg.ff_dim, activation="relu")(x)
        ff = layers.Dense(cfg.d_model)(ff)
        ff = layers.Dropout(cfg.dropout)(ff)
        x = layers.LayerNormalization(epsilon=1e-6)(x + ff)

        last_attn_scores = attn_scores  # keep the final block's attention for visualization

    pooled = layers.GlobalAveragePooling1D()(x)
    pooled = layers.Dropout(cfg.dropout)(pooled)
    outputs = layers.Dense(1, activation="sigmoid")(pooled)

    model = keras.Model(inputs, outputs, name="transformer_alpha")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )

    # Side model sharing the SAME trained weights/layers, just exposing the
    # attention scores instead of the final prediction — used purely for
    # visualization after training, never for training itself.
    attention_model = keras.Model(inputs, last_attn_scores, name="attention_extractor")

    return model, attention_model


def train_model(X_train, y_train, X_val, y_val, cfg: Config):
    from tensorflow import keras

    model, attention_model = build_model(X_train.shape[1], X_train.shape[2], cfg)
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_auc", mode="max", patience=cfg.patience, restore_best_weights=True
    )
    history = model.fit(
        X_train, y_train, validation_data=(X_val, y_val),
        epochs=cfg.epochs, batch_size=cfg.batch_size, callbacks=[early_stop], verbose=0,
    )
    return model, attention_model, history


# ----------------------------------------------------------------------
# 5. Walk-forward CV
# ----------------------------------------------------------------------

def walk_forward_cv(feat: pd.DataFrame, cfg: Config) -> dict:
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler

    feature_cols = [c for c in feat.columns if c != "label"]
    X_raw = feat[feature_cols].values
    y_raw = feat["label"].values
    n = len(feat)

    tscv = TimeSeriesSplit(n_splits=cfg.n_cv_folds)
    accs, aucs = [], []

    # TimeSeriesSplit works on row indices; we then window each fold's
    # train/test slice separately so no window ever crosses the fold boundary.
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X_raw)):
        scaler = StandardScaler()
        scaler.fit(X_raw[train_idx])
        X_train_scaled = scaler.transform(X_raw[train_idx])
        X_test_scaled = scaler.transform(X_raw[test_idx])

        def window(X, y, lookback):
            xs, ys = [], []
            for i in range(lookback, len(X)):
                xs.append(X[i - lookback:i])
                ys.append(y[i])
            return np.array(xs), np.array(ys)

        X_tr, y_tr = window(X_train_scaled, y_raw[train_idx], cfg.lookback)
        X_te, y_te = window(X_test_scaled, y_raw[test_idx], cfg.lookback)

        if len(X_tr) < 50 or len(X_te) < 10:
            print(f"    fold {fold+1}/{cfg.n_cv_folds}: skipped (not enough data after windowing)")
            continue

        n_inner_val = max(10, int(len(X_tr) * 0.15))
        X_inner_train, X_inner_val = X_tr[:-n_inner_val], X_tr[-n_inner_val:]
        y_inner_train, y_inner_val = y_tr[:-n_inner_val], y_tr[-n_inner_val:]

        model, _, history = train_model(X_inner_train, y_inner_train, X_inner_val, y_inner_val, cfg)
        probs = model.predict(X_te, verbose=0).flatten()
        preds = (probs >= 0.5).astype(int)
        acc = accuracy_score(y_te, preds)
        try:
            auc = roc_auc_score(y_te, probs)
        except ValueError:
            auc = float("nan")
        accs.append(acc)
        aucs.append(auc)
        print(f"    fold {fold+1}/{cfg.n_cv_folds}: n_train={len(X_tr)} n_test={len(X_te)} "
              f"acc={acc:.3f} auc={auc:.3f} epochs_run={len(history.history['loss'])}")

    if not accs:
        return {"mean_acc": float("nan"), "std_acc": float("nan"),
                "mean_auc": float("nan"), "std_auc": float("nan")}
    return {"mean_acc": float(np.mean(accs)), "std_acc": float(np.std(accs)),
            "mean_auc": float(np.nanmean(aucs)), "std_auc": float(np.nanstd(aucs))}


# ----------------------------------------------------------------------
# 6. Backtest, prediction, attention extraction
# ----------------------------------------------------------------------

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
        "actual_up": y_test, "strategy_ret": strategy_ret, "buyhold_ret": daily_ret.values,
    })
    result["strategy_cum"] = (1 + result["strategy_ret"]).cumprod()
    result["buyhold_cum"] = (1 + result["buyhold_ret"]).cumprod()
    return result


def predict_next_day(model, attention_model, scaler, feature_cols, data: dict, cfg: Config) -> dict:
    live_feat = build_live_features(data, cfg)
    live_feat = live_feat[feature_cols]

    window = live_feat.iloc[-cfg.lookback:].values
    window_scaled = scaler.transform(window)
    X_live = window_scaled.reshape(1, cfg.lookback, window_scaled.shape[1])

    prob_up = float(model.predict(X_live, verbose=0).flatten()[0])
    signal = "BUY" if prob_up >= cfg.buy_threshold else \
             "SELL" if prob_up <= cfg.sell_threshold else "HOLD"

    attn_scores = attention_model.predict(X_live, verbose=0)  # shape: (1, num_heads, lookback, lookback)
    # Average over heads and over "query" positions -> how much attention
    # each day in the window RECEIVED overall, a simple one-number-per-day summary.
    attn_received = attn_scores[0].mean(axis=(0, 1))  # shape: (lookback,)

    last_known_date = live_feat.index[-1]
    next_trading_day = last_known_date + pd.tseries.offsets.BDay(cfg.horizon)

    today_et = market_today()
    expected_next = last_known_date + pd.tseries.offsets.BDay(1)
    is_stale = expected_next.normalize() < today_et.normalize()

    window_dates = live_feat.index[-cfg.lookback:]

    return {
        "as_of_date": last_known_date, "predicted_for": next_trading_day,
        "prob_up": prob_up, "signal": signal,
        "today_market_date": today_et, "is_stale": is_stale,
        "attn_received": attn_received, "window_dates": window_dates,
    }


# ----------------------------------------------------------------------
# 7. Save / load / logging
# ----------------------------------------------------------------------

def save_artifacts(model, scaler, feature_cols: list, cfg: Config, cv_results: dict, test_metrics: dict):
    import joblib
    os.makedirs(cfg.model_dir, exist_ok=True)
    model.save(os.path.join(cfg.model_dir, "transformer_model.keras"))
    # Also save raw weights separately: this is what lets predict_only()
    # rebuild the (model, attention_model) pair from build_model() with
    # identical architecture and load matching weights into BOTH at once
    # (they share the same underlying layers when built together), without
    # the fragile get_weights()/set_weights() list-matching that a full
    # model reload can't support once the attention-extraction sub-model's
    # layer set differs from the full model's.
    model.save_weights(os.path.join(cfg.model_dir, "model.weights.h5"))
    joblib.dump(scaler, os.path.join(cfg.model_dir, "scaler.joblib"))
    with open(os.path.join(cfg.model_dir, "meta.json"), "w") as f:
        json.dump({
            "feature_cols": feature_cols, "target": cfg.target, "context": cfg.context,
            "horizon": cfg.horizon, "lookback": cfg.lookback,
            "buy_threshold": cfg.buy_threshold, "sell_threshold": cfg.sell_threshold,
            "d_model": cfg.d_model, "num_heads": cfg.num_heads, "ff_dim": cfg.ff_dim,
            "num_blocks": cfg.num_blocks, "dropout": cfg.dropout,
            "cv_results": cv_results, "test_metrics": test_metrics,
        }, f, indent=2)
    print(f"Saved model -> {cfg.model_dir}/ (transformer_model.keras, model.weights.h5, scaler.joblib, meta.json)")


def load_artifacts(model_dir: str):
    import joblib
    from tensorflow import keras
    model_path = os.path.join(model_dir, "transformer_model.keras")
    scaler_path = os.path.join(model_dir, "scaler.joblib")
    meta_path = os.path.join(model_dir, "meta.json")
    if not (os.path.exists(model_path) and os.path.exists(scaler_path) and os.path.exists(meta_path)):
        raise FileNotFoundError(
            f"No saved model in '{model_dir}/'. Run once WITHOUT --predict-only first to train and save."
        )
    model = keras.models.load_model(model_path)
    with open(meta_path) as f:
        meta = json.load(f)

    cfg = Config(target=meta["target"], context=meta["context"], horizon=meta["horizon"],
                 lookback=meta["lookback"], buy_threshold=meta["buy_threshold"],
                 sell_threshold=meta["sell_threshold"], d_model=meta["d_model"],
                 num_heads=meta["num_heads"], ff_dim=meta["ff_dim"], num_blocks=meta["num_blocks"],
                 dropout=meta["dropout"])

    scaler = joblib.load(scaler_path)
    return model, scaler, meta["feature_cols"], cfg


def log_signal(row: dict, log_path: str):
    df_row = pd.DataFrame([row])
    if os.path.exists(log_path):
        df_row.to_csv(log_path, mode="a", header=False, index=False)
    else:
        df_row.to_csv(log_path, mode="w", header=True, index=False)


def predict_only(model_dir: str = "saved_transformer_model", synthetic: bool = False,
                  log_path: str = "transformer_signal_log.csv"):
    model, scaler, feature_cols, cfg = load_artifacts(model_dir)
    data = load_synthetic_data(cfg) if synthetic else load_real_data(cfg)

    # Rebuild (model, attention_model) TOGETHER from build_model() so they
    # share the same underlying layers, then load the saved weights into
    # this fresh pair — this correctly populates attention_model too, since
    # shared layers means shared weight tensors. Using the freshly-rebuilt
    # `weighted_model` (not the plain loaded `model` above) for prediction
    # keeps both outputs perfectly consistent with each other.
    weighted_model, attention_model = build_model(cfg.lookback, len(feature_cols), cfg)
    weighted_model.load_weights(os.path.join(model_dir, "model.weights.h5"))

    live = predict_next_day(weighted_model, attention_model, scaler, feature_cols, data, cfg)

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
# 8. Charts
# ----------------------------------------------------------------------

def plot_training_curve(history, save_path: str = "transformer_training_curve.png"):
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(history.history["loss"], label="train loss", color="#2563eb")
    ax1.plot(history.history["val_loss"], label="validation loss", color="#e74c3c")
    ax1.set_title("Loss over training")
    ax1.set_xlabel("epoch")
    ax1.legend()

    ax2.plot(history.history["auc"], label="train AUC", color="#2563eb")
    ax2.plot(history.history["val_auc"], label="validation AUC", color="#e74c3c")
    ax2.axhline(0.5, color="#9ca3af", linewidth=0.8, linestyle="--")
    ax2.set_title("AUC over training")
    ax2.set_xlabel("epoch")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved -> {save_path}")
    return save_path


def plot_attention(attn_received: np.ndarray, window_dates, target: str,
                    save_path: str = "transformer_attention.png"):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.5))
    labels = [d.strftime("%m-%d") for d in window_dates]
    colors = plt.cm.Blues(0.3 + 0.7 * (attn_received - attn_received.min()) /
                           (attn_received.max() - attn_received.min() + 1e-9))
    ax.bar(range(len(attn_received)), attn_received, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_title(f"{target} — attention received by each day in the 30-day window\n"
                 f"(which past days most influenced today's prediction)")
    ax.set_ylabel("mean attention weight")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved -> {save_path}")
    return save_path


def plot_backtest(bt: pd.DataFrame, cfg: Config, save_path: str = "transformer_backtest_chart.png"):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(bt["date"], bt["strategy_cum"], color="#2563eb", label="Transformer strategy", linewidth=1.5)
    ax.plot(bt["date"], bt["buyhold_cum"], color="#9ca3af", label="Buy & hold", linewidth=1.3)
    ax.axhline(1.0, color="#e5e7eb", linewidth=0.8)
    ax.set_title(f"{cfg.target} — Transformer strategy vs buy & hold (test period)")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved -> {save_path}")
    return save_path


# ----------------------------------------------------------------------
# 9. Main pipeline
# ----------------------------------------------------------------------

def run(cfg: Config, synthetic: bool = False, plot: bool = True):
    print(f"[1/7] Loading data (synthetic={synthetic}) ...")
    data = load_synthetic_data(cfg) if synthetic else load_real_data(cfg)

    print("[2/7] Engineering features (target + cross-stock context) ...")
    feat = build_feature_matrix(data, cfg)
    feature_cols = [c for c in feat.columns if c != "label"]
    print(f"      -> {feat.shape[0]} rows, {len(feature_cols)} features")

    print(f"\n[3/7] Walk-forward cross-validation ({cfg.n_cv_folds} folds — fewer than other bots, "
          f"Transformer training is heavier) ...")
    cv_results = walk_forward_cv(feat, cfg)
    print(f"      -> CV mean accuracy = {cv_results['mean_acc']:.3f} (±{cv_results['std_acc']:.3f})")
    print(f"      -> CV mean AUC      = {cv_results['mean_auc']:.3f} (±{cv_results['std_auc']:.3f})")
    print(f"      (compare to ~0.50 baseline; consistently near 0.50 across folds means")
    print(f"       little to no real, generalizable edge — regardless of any single split's result)")

    print("\n[4/7] Building sequences & scaling (train-only fit, no lookahead) ...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test), test_dates, _, scaler = make_sequences(feat, cfg)
    print(f"      -> train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    print("\n[5/7] Training final Transformer model ...")
    model, attention_model, history = train_model(X_train, y_train, X_val, y_val, cfg)
    print(f"      -> stopped after {len(history.history['loss'])} epochs (max {cfg.epochs})")

    from sklearn.metrics import accuracy_score, roc_auc_score
    probs = model.predict(X_test, verbose=0).flatten()
    preds = (probs >= 0.5).astype(int)
    test_acc = accuracy_score(y_test, preds)
    try:
        test_auc = roc_auc_score(y_test, probs)
    except ValueError:
        test_auc = float("nan")
    print(f"      -> held-out test accuracy = {test_acc:.3f}, AUC = {test_auc:.3f}")

    print("\n[6/7] Backtesting on test period (long-only, no fees/slippage modeled) ...")
    close_prices = data[cfg.target]["Close"]
    bt = backtest(test_dates, probs, y_test, close_prices, cfg)
    strat_total = bt["strategy_cum"].iloc[-1] - 1
    bh_total = bt["buyhold_cum"].iloc[-1] - 1
    print(f"      -> Strategy total return : {strat_total:+.2%}")
    print(f"      -> Buy & Hold total return: {bh_total:+.2%}")

    print("\n[7/7] Predicting next trading day + saving model ...")
    live = predict_next_day(model, attention_model, scaler, feature_cols, data, cfg)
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

    test_metrics = {"test_accuracy": float(test_acc), "test_auc": float(test_auc),
                     "backtest_strategy_return": float(strat_total), "backtest_buyhold_return": float(bh_total),
                     "epochs_run": len(history.history["loss"])}
    save_artifacts(model, scaler, feature_cols, cfg, cv_results, test_metrics)

    if plot:
        plot_training_curve(history)
        plot_attention(live["attn_received"], live["window_dates"], cfg.target)
        plot_backtest(bt, cfg)

    print(f"\nNext time, get tomorrow's signal instantly with:")
    print(f"  python {os.path.basename(sys.argv[0])} --predict-only --model-dir {cfg.model_dir}")

    return model, scaler, feature_cols, bt, live, cv_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transformer time-series alpha model for stock buy/sell signals")
    parser.add_argument("--target", default="AAPL")
    parser.add_argument("--context", nargs="+", default=["MSFT", "GOOGL", "SPY"])
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--ff-dim", type=int, default=64)
    parser.add_argument("--num-blocks", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--n-cv-folds", type=int, default=3)
    parser.add_argument("--buy-threshold", type=float, default=0.55)
    parser.add_argument("--sell-threshold", type=float, default=0.45)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--plot", action="store_true", default=True)
    parser.add_argument("--no-plot", dest="plot", action="store_false")
    parser.add_argument("--model-dir", default="saved_transformer_model")
    parser.add_argument("--log-path", default="transformer_signal_log.csv")
    parser.add_argument("--predict-only", action="store_true")
    args, unknown = parser.parse_known_args()

    if args.predict_only:
        predict_only(model_dir=args.model_dir, synthetic=args.synthetic, log_path=args.log_path)
    else:
        cfg = Config(
            target=args.target, context=args.context, start=args.start, end=args.end,
            horizon=args.horizon, lookback=args.lookback, d_model=args.d_model,
            num_heads=args.num_heads, ff_dim=args.ff_dim, num_blocks=args.num_blocks,
            dropout=args.dropout, learning_rate=args.learning_rate, epochs=args.epochs,
            batch_size=args.batch_size, patience=args.patience, n_cv_folds=args.n_cv_folds,
            buy_threshold=args.buy_threshold, sell_threshold=args.sell_threshold,
            model_dir=args.model_dir, log_path=args.log_path,
        )
        run(cfg, synthetic=args.synthetic, plot=args.plot)
