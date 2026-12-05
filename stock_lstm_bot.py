import argparse
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Tuple
from datetime import datetime
from zoneinfo import ZoneInfo
import sys # Import sys

import matplotlib
matplotlib.use("Agg")  # headless-safe backend; candlestick charts are saved to file, not popped up

# These are US-listed stocks, so "today" and "next trading day" must be
# computed against the US market calendar (America/New_York), not whatever
# timezone the script happens to run in. Running this from India (or any
# non-US timezone) with local-clock dates can silently shift the predicted
# date by a full day depending on the hour.
MARKET_TZ = "America/New_York"


def market_today() -> pd.Timestamp:
    """Today's calendar date in the US market's timezone, as a tz-naive
    pandas Timestamp (so it compares cleanly against yfinance's date index)."""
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
    end: str = None                 # None = today
    lookback: int = 30              # days of history fed into the LSTM per sample
    horizon: int = 1                # predict N days ahead
    buy_threshold: float = 0.55     # prob above this => BUY
    sell_threshold: float = 0.45    # prob below this => SELL
    test_frac: float = 0.15
    val_frac: float = 0.15
    epochs: int = 40
    batch_size: int = 32
    lstm_units: Tuple[int, int] = (64, 32)
    dropout: float = 0.3
    seed: int = 42


# ----------------------------------------------------------------------
# 1. Data loading
# ----------------------------------------------------------------------

def load_real_data(cfg: Config) -> dict:
    """Download OHLCV data for target + context tickers via yfinance."""
    import yfinance as yf
    tickers = [cfg.target] + cfg.context

    # yfinance's `end` parameter is EXCLUSIVE — it fetches UP TO but NOT
    # INCLUDING the end date. If cfg.end is left as None, don't just pass
    # None through: explicitly set it to one day past today's US MARKET
    # date. This guards against yfinance silently cutting off the most
    # recent session(s) when its internal "today" default is resolved
    # against the server's local/UTC clock instead of the market's.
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
    """Generate correlated synthetic price series so the pipeline can be
    tested without network access. NOT real market data."""
    rng = np.random.default_rng(cfg.seed)
    tickers = [cfg.target] + cfg.context
    # Anchor to "today" in the US MARKET's timezone (not the machine's local
    # timezone) so synthetic runs still produce a genuinely current
    # next-trading-day prediction instead of a date shifted by timezone.
    today = market_today()
    dates = pd.bdate_range(end=today, periods=n_days)
    n_days = len(dates)  # bdate_range can return periods-1 in some edge cases; stay consistent

    # shared market factor so context stocks are correlated with the target
    market_factor = rng.normal(0, 0.008, n_days).cumsum()

    data = {}
    for i, t in enumerate(tickers):
        idio = rng.normal(0, 0.012, n_days).cumsum()
        beta = 0.5 + 0.5 * rng.random()  # exposure to shared factor
        log_price = 4.5 + beta * market_factor + idio
        close = np.exp(log_price)
        high = close * (1 + np.abs(rng.normal(0, 0.005, n_days)))
        low = close * (1 - np.abs(rng.normal(0, 0.005, n_days)))
        open_ = close * (1 + rng.normal(0, 0.003, n_days))
        volume = rng.integers(1_000_000, 10_000_000, n_days)
        df = pd.DataFrame(
            {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
            index=dates,
        )
        data[t] = df
    return data


# ----------------------------------------------------------------------
# 2. Feature engineering
# ----------------------------------------------------------------------

def add_technical_features(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Compute per-stock technical features: returns, moving averages, RSI, volatility."""
    out = pd.DataFrame(index=df.index)
    close = df["Close"]

    out[f"{prefix}_ret1"] = close.pct_change(1, fill_method=None)
    out[f"{prefix}_ret5"] = close.pct_change(5, fill_method=None)
    out[f"{prefix}_ma10_ratio"] = close / close.rolling(10).mean() - 1
    out[f"{prefix}_ma30_ratio"] = close / close.rolling(30).mean() - 1
    out[f"{prefix}_vol10"] = out[f"{prefix}_ret1"].rolling(10).std()

    # RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    out[f"{prefix}_rsi14"] = 100 - (100 / (1 + rs))

    # volume change
    out[f"{prefix}_vol_chg"] = df["Volume"].pct_change(1, fill_method=None)

    return out


def build_feature_matrix(data: dict, cfg: Config) -> pd.DataFrame:
    """Combine target + context features into one aligned matrix.
    This is where 'cross-stock prediction' happens: the model sees
    context stocks' behavior as extra columns, not just the target's."""
    frames = [add_technical_features(data[cfg.target], "tgt")]
    for t in cfg.context:
        frames.append(add_technical_features(data[t], t))
    feat = pd.concat(frames, axis=1)

    # label: did the TARGET close higher `horizon` days later?
    close = data[cfg.target]["Close"]
    future_ret = close.shift(-cfg.horizon) / close - 1
    feat["label"] = (future_ret > 0).astype(int)

    feat = feat.dropna()
    return feat


# ----------------------------------------------------------------------
# 3. Sequence building + scaling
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

    # fit scaler on TRAIN ONLY to avoid lookahead bias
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
# 4. Model
# ----------------------------------------------------------------------

def build_model(n_timesteps: int, n_features: int, cfg: Config):
    from tensorflow import keras
    from tensorflow.keras import layers

    keras.utils.set_random_seed(cfg.seed)

    model = keras.Sequential([
        layers.Input(shape=(n_timesteps, n_features)),
        layers.LSTM(cfg.lstm_units[0], return_sequences=True),
        layers.Dropout(cfg.dropout),
        layers.LSTM(cfg.lstm_units[1]),
        layers.Dropout(cfg.dropout),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return model


# ----------------------------------------------------------------------
# 5. Signal generation + backtest
# ----------------------------------------------------------------------

def probs_to_signals(probs: np.ndarray, cfg: Config) -> np.ndarray:
    signals = np.full(probs.shape, "HOLD", dtype=object)
    signals[probs >= cfg.buy_threshold] = "BUY"
    signals[probs <= cfg.sell_threshold] = "SELL"
    return signals


def backtest(test_dates, probs, y_test, close_prices: pd.Series, cfg: Config) -> pd.DataFrame:
    """Very simple long/flat backtest: go long when signal=BUY, flat otherwise.
    Compares strategy return to buy-and-hold over the same test window."""
    signals = probs_to_signals(probs, cfg)
    aligned_close = close_prices.reindex(test_dates)
    daily_ret = aligned_close.pct_change(fill_method=None).shift(-1).fillna(0)  # next-day return

    position = np.where(signals == "BUY", 1, 0).flatten()  # Ensure position is 1D
    daily_ret_flat = daily_ret.values.flatten()  # Ensure daily_ret values are 1D

    strategy_ret = position * daily_ret_flat

    result = pd.DataFrame({
        "date": pd.Series(test_dates),
        "signal": pd.Series(signals),
        "prob_up": pd.Series(probs),
        "actual_up": pd.Series(y_test),
        "strategy_ret": pd.Series(strategy_ret),
        "buyhold_ret": pd.Series(daily_ret_flat),
    })
    result["strategy_cum"] = (1 + result["strategy_ret"]).cumprod()
    result["buyhold_cum"] = (1 + result["buyhold_ret"]).cumprod()
    return result


# ----------------------------------------------------------------------
# 6. Live "predict tomorrow" inference
# ----------------------------------------------------------------------

def build_live_features(data: dict, cfg: Config) -> pd.DataFrame:
    """Same feature engineering as build_feature_matrix, but WITHOUT the
    label column (which needs future data that doesn't exist yet for the
    most recent rows). Used to score the current, live window."""
    frames = [add_technical_features(data[cfg.target], "tgt")]
    for t in cfg.context:
        frames.append(add_technical_features(data[t], t))
    feat = pd.concat(frames, axis=1)
    feat = feat.dropna()
    return feat


def predict_next_day(model, scaler, feature_cols, data: dict, cfg: Config) -> dict:
    """Use the most recent `lookback` days of data to predict tomorrow's
    (next trading day's) direction for the target stock."""
    live_feat = build_live_features(data, cfg)
    live_feat = live_feat[feature_cols]  # enforce same column order as training

    if len(live_feat) < cfg.lookback:
        raise ValueError(
            f"Not enough recent data ({len(live_feat)} rows) for a "
            f"{cfg.lookback}-day lookback window."
        )

    window = live_feat.iloc[-cfg.lookback:].values
    window_scaled = scaler.transform(window)
    X_live = window_scaled.reshape(1, cfg.lookback, window_scaled.shape[1])

    prob_up = float(model.predict(X_live, verbose=0).flatten()[0])
    signal = "BUY" if prob_up >= cfg.buy_threshold else \
             "SELL" if prob_up <= cfg.sell_threshold else "HOLD"

    last_known_date = live_feat.index[-1]
    next_trading_day = last_known_date + pd.tseries.offsets.BDay(cfg.horizon)

    # Freshness check: this predicts the FIRST session after the last data
    # point the model actually has. If your data source hasn't caught up to
    # a real future session yet (e.g. you're running mid-session and the
    # feed still ends at yesterday's close), "next trading day" can land on
    # a date that's already today or even in the past relative to the real
    # US market calendar. Flag that clearly instead of silently mislabeling it.
    today_et = market_today()
    is_stale = next_trading_day.normalize() <= today_et
    staleness_days = (today_et - last_known_date.normalize()).days

    return {
        "as_of_date": last_known_date,
        "predicted_for": next_trading_day,
        "prob_up": prob_up,
        "signal": signal,
        "today_market_date": today_et,
        "is_stale": is_stale,
        "staleness_days": staleness_days,
    }


# ----------------------------------------------------------------------
# 7. Candlestick chart
# ----------------------------------------------------------------------

def plot_candlestick(data: dict, cfg: Config, bt: pd.DataFrame = None,
                      n_days: int = 120, save_path: str = "candlestick.png") -> str:
    """Plot an OHLC candlestick chart of the target stock's recent sessions,
    with 10/30-day moving averages and volume beneath it. If a backtest
    DataFrame is supplied, BUY/SELL signals that fall within the plotted
    window are overlaid as up/down markers.

    Requires: pip install mplfinance
    """
    try:
        import mplfinance as mpf
    except ImportError:
        print("mplfinance is not installed. Run `pip install mplfinance` to enable "
              "candlestick charts. Skipping plot.")
        return None

    df = data[cfg.target][["Open", "High", "Low", "Close", "Volume"]].tail(n_days).copy()
    df.index.name = "Date"

    add_plots = []

    # Overlay BUY/SELL markers from the backtest, if any fall in this window
    if bt is not None and len(bt) > 0:
        bt_indexed = bt.set_index("date")
        buy_markers = pd.Series(np.nan, index=df.index)
        sell_markers = pd.Series(np.nan, index=df.index)
        common_idx = df.index.intersection(bt_indexed.index)
        for d in common_idx:
            sig = bt_indexed.loc[d, "signal"]
            if sig == "BUY":
                buy_markers.loc[d] = df.loc[d, "Low"] * 0.985
            elif sig == "SELL":
                sell_markers.loc[d] = df.loc[d, "High"] * 1.015

        if buy_markers.notna().any():
            add_plots.append(mpf.make_addplot(
                buy_markers, type="scatter", markersize=90, marker="^", color="#2ecc71"
            ))
        if sell_markers.notna().any():
            add_plots.append(mpf.make_addplot(
                sell_markers, type="scatter", markersize=90, marker="v", color="#e74c3c"
            ))

    mpf.plot(
        df,
        type="candle",
        style="charles",
        mav=(10, 30),
        volume=True,
        addplot=add_plots if add_plots else None,
        title=f"\n{cfg.target} — last {n_days} sessions",
        savefig=dict(fname=save_path, dpi=150, bbox_inches="tight"),
    )
    print(f"Candlestick chart saved -> {save_path}")
    return save_path


# ----------------------------------------------------------------------
# 8. Save / load trained artifacts (so you don't retrain every day)
# ----------------------------------------------------------------------

def save_artifacts(model, scaler, feature_cols: list, cfg: Config, save_dir: str = "saved_model"):
    import os, json, joblib

    os.makedirs(save_dir, exist_ok=True)
    model.save(os.path.join(save_dir, "lstm_model.keras"))
    joblib.dump(scaler, os.path.join(save_dir, "scaler.joblib"))
    with open(os.path.join(save_dir, "meta.json"), "w") as f:
        json.dump({
            "feature_cols": feature_cols,
            "target": cfg.target,
            "context": cfg.context,
            "lookback": cfg.lookback,
            "horizon": cfg.horizon,
            "buy_threshold": cfg.buy_threshold,
            "sell_threshold": cfg.sell_threshold,
        }, f, indent=2)
    print(f"Saved model -> {save_dir}/ (lstm_model.keras, scaler.joblib, meta.json)")


def load_artifacts(save_dir: str = "saved_model"):
    import os, json, joblib
    from tensorflow import keras

    model_path = os.path.join(save_dir, "lstm_model.keras")
    scaler_path = os.path.join(save_dir, "scaler.joblib")
    meta_path = os.path.join(save_dir, "meta.json")
    if not (os.path.exists(model_path) and os.path.exists(scaler_path) and os.path.exists(meta_path)):
        raise FileNotFoundError(
            f"No saved model found in '{save_dir}/'. Run once WITHOUT --predict-only first "
            f"to train and save a model."
        )

    model = keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)
    with open(meta_path) as f:
        meta = json.load(f)
    cfg = Config(target=meta["target"], context=meta["context"], lookback=meta["lookback"],
                 horizon=meta["horizon"], buy_threshold=meta["buy_threshold"],
                 sell_threshold=meta["sell_threshold"])
    return model, scaler, meta["feature_cols"], cfg


def predict_only(save_dir: str = "saved_model", synthetic: bool = False):
    """Fast path for daily use: load an already-trained model and just
    print tomorrow's signal, without retraining anything."""
    model, scaler, feature_cols, cfg = load_artifacts(save_dir)
    data = load_synthetic_data(cfg) if synthetic else load_real_data(cfg)
    live = predict_next_day(model, scaler, feature_cols, data, cfg)

    print(f"Target                  : {cfg.target}")
    print(f"Today (US market date)  : {live['today_market_date'].date()}")
    print(f"Data as of              : {live['as_of_date'].date()}")
    print(f"Signal for              : {live['predicted_for'].date()}  (next trading day)")
    print(f"Prob(up)                : {live['prob_up']:.3f}")
    print(f">>> SIGNAL: {live['signal']} <<<")

    if live["is_stale"]:
        print(f"\n⚠ WARNING: data is {live['staleness_days']} day(s) behind the real US market date.")
        if synthetic:
            print("  You're in --synthetic mode — expected, this is fake demo data.")
        else:
            print("  With real data this usually means yfinance hasn't updated for today's")
            print("  session yet, or markets are closed (weekend/holiday).")

    return live




def run(cfg: Config, synthetic: bool = False, plot: bool = False,
        plot_days: int = 120, plot_out: str = "candlestick.png",
        save_dir: str = "saved_model"):
    print(f"[1/7] Loading data (synthetic={synthetic}) ...")
    data = load_synthetic_data(cfg) if synthetic else load_real_data(cfg)

    print("[2/7] Engineering features (target + cross-stock context) ...")
    feat = build_feature_matrix(data, cfg)
    print(f"      -> {feat.shape[0]} rows, {feat.shape[1]-1} features "
          f"(target + {len(cfg.context)} context stocks)")

    print("[3/7] Building sequences & scaling (train-only fit, no lookahead) ...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test), test_dates, feature_cols, scaler = \
        make_sequences(feat, cfg)
    print(f"      -> train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    print("[4/7] Building & training LSTM ...")
    model = build_model(X_train.shape[1], X_train.shape[2], cfg)
    from tensorflow import keras
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_auc", mode="max", patience=6, restore_best_weights=True
    )
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        callbacks=[early_stop],
        verbose=0,
    )

    print("[5/7] Evaluating on held-out test set ...")
    test_loss, test_acc, test_auc = model.evaluate(X_test, y_test, verbose=0)
    print(f"      -> test accuracy={test_acc:.3f}  AUC={test_auc:.3f}")
    print("      (compare test accuracy to ~0.50 baseline; anything close to 0.50")
    print("       means the model has little to no real edge)")

    probs = model.predict(X_test, verbose=0).flatten()
    close_prices = data[cfg.target]["Close"]
    bt = backtest(test_dates, probs, y_test, close_prices, cfg)

    strat_total = bt["strategy_cum"].iloc[-1] - 1
    bh_total = bt["buyhold_cum"].iloc[-1] - 1
    print("[6/7] Backtest (test period, long-only, no fees/slippage modeled):")
    print(f"      -> Strategy total return : {strat_total:+.2%}")
    print(f"      -> Buy & Hold total return: {bh_total:+.2%}")

    latest_signal = bt.iloc[-1]
    print("\nMost recent signal in the historical TEST set (for evaluation only):")
    print(f"  Date: {latest_signal['date'].date()}  "
          f"Prob(up)={latest_signal['prob_up']:.3f}  Signal={latest_signal['signal']}")

    print("\n[7/7] Predicting TOMORROW's signal from the latest available data ...")
    live = predict_next_day(model, scaler, feature_cols, data, cfg)
    print(f"  Today (US market date) : {live['today_market_date'].date()}")
    print(f"  Data as of              : {live['as_of_date'].date()}")
    print(f"  Signal for              : {live['predicted_for'].date()}  (next trading day)")
    print(f"  Prob(up)                : {live['prob_up']:.3f}")
    print(f"  >>> SIGNAL: {live['signal']} <<<")

    if live["is_stale"]:
        print(f"\n  ⚠ WARNING: your data is {live['staleness_days']} day(s) behind the real US market date.")
        print(f"    This signal is technically for {live['predicted_for'].date()}, which is not")
        print(f"    strictly in the future relative to today's US market date "
              f"({live['today_market_date'].date()}).")
        if synthetic:
            print("    You're in --synthetic mode, so this is just fake demo data — expected.")
        else:
            print("    With real data this usually means your source (yfinance) hasn't updated")
            print("    yet for today's session, or markets are closed (weekend/holiday). Try")
            print("    re-running after US market close (~4:30pm ET) for a genuinely forward signal.")

    if plot:
        print(f"\nRendering candlestick chart (last {plot_days} sessions) ...")
        plot_candlestick(data, cfg, bt=bt, n_days=plot_days, save_path=plot_out)

    save_artifacts(model, scaler, feature_cols, cfg, save_dir=save_dir)
    print(f"\nNext time, get tomorrow's signal instantly with:")
    print(f"  python {sys.argv[0]} --predict-only --save-dir {save_dir}"
          f"{' --synthetic' if synthetic else ''}")

    return model, scaler, feature_cols, bt, live, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-stock LSTM buy/sell signal bot")
    parser.add_argument("--target", default=None,
                         help="Stock ticker to predict. If omitted, you'll be asked for it interactively.")
    parser.add_argument("--context", nargs="+", default=None,
                         help="Related tickers used as cross-stock context. If omitted, you'll be asked "
                              "interactively (or press Enter to accept the default MSFT GOOGL SPY).")
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--synthetic", action="store_true",
                         help="Use synthetic correlated data instead of yfinance (no internet needed)")
    parser.add_argument("--plot", action="store_true",
                         help="Save a candlestick chart (requires: pip install mplfinance)")
    parser.add_argument("--plot-days", type=int, default=120,
                         help="How many recent sessions to show in the candlestick chart")
    parser.add_argument("--plot-out", default="candlestick.png",
                         help="Output path for the candlestick chart image")
    parser.add_argument("--save-dir", default="saved_model",
                         help="Directory to save/load the trained model artifacts")
    parser.add_argument("--predict-only", action="store_true",
                         help="Skip training entirely — load a previously saved model "
                              "(from --save-dir) and just print tomorrow's signal. "
                              "Run once without this flag first to train and save a model.")
    args, unknown = parser.parse_known_args()

    if args.predict_only:
        # predict-only reuses whatever ticker the saved model was originally
        # trained on (stored in meta.json) — no need to ask again here.
        predict_only(save_dir=args.save_dir, synthetic=args.synthetic)
    else:
        # Ask interactively for anything not already given on the command
        # line, so running the script with no arguments at all (e.g. in a
        # Colab cell) just prompts you rather than silently defaulting.
        target = args.target
        if target is None:
            target = input("Which stock do you want to predict? (e.g. AAPL): ").strip().upper()
            while not target:
                target = input("Please enter a ticker symbol (e.g. AAPL): ").strip().upper()

        context = args.context
        if context is None:
            default_context = ["MSFT", "GOOGL", "SPY"]
            raw = input(f"Context stocks for cross-stock prediction "
                        f"[press Enter for default: {' '.join(default_context)}]: ").strip()
            context = raw.upper().split() if raw else default_context
            # Guard against accidentally including the target itself as context
            context = [c for c in context if c != target]
            if not context:
                context = default_context

        print(f"\nTarget stock  : {target}")
        print(f"Context stocks: {', '.join(context)}\n")

        cfg = Config(
            target=target,
            context=context,
            start=args.start,
            end=args.end,
            lookback=args.lookback,
            epochs=args.epochs,
        )
        run(cfg, synthetic=args.synthetic, plot=args.plot,
            plot_days=args.plot_days, plot_out=args.plot_out, save_dir=args.save_dir)
