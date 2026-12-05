"""
Trade Flow Prediction Bot
============================

Predicts short-term price direction from estimated buy/sell VOLUME
IMBALANCE, rather than price trend, cross-sectional ranking, or
cointegration (i.e. genuinely different signal source from every other
bot in this set).

The honest limitation up front: real order-flow prediction (as done by
actual market makers/HFT firms) uses tick-by-tick trade data with a true
buy/sell tag on every print — the "Lee-Ready" tick rule or exchange-provided
aggressor flags. That data isn't available through yfinance or any retail
feed. What IS available and genuinely usable is a BULK VOLUME
CLASSIFICATION proxy: estimate, from each bar's OHLC, roughly what fraction
of that bar's volume was buyer-driven vs seller-driven, using WHERE the
close landed within the bar's high-low range. This is the same idea behind
the well-established Chaikin Money Flow / Accumulation-Distribution
indicators — not a new invention, but a real, retail-computable proxy for
order flow imbalance:

    money_flow_multiplier = ((close - low) - (high - close)) / (high - low)

Close near the high -> multiplier near +1 (bar looked buyer-driven).
Close near the low  -> multiplier near -1 (bar looked seller-driven).
Multiply by volume, sum over a rolling window, normalize -> Chaikin Money
Flow (CMF), bounded [-1, +1].

Because this bot claims to PREDICT flow/direction, not just backtest a
rule, it explicitly tests whether the signal has any real forward
predictive power (correlation with next-bar returns, hit rate) BEFORE
generating trade signals — and reports that honestly, including when it
finds little to nothing on real data.

⚠️ DISCLAIMER: Educational tool, not financial advice. This proxy is a
coarse approximation of true order flow, not the real thing — treat it
accordingly. No transaction costs or slippage modeled in the backtest.

Requirements:
    pip install yfinance pandas numpy matplotlib

Usage:
    python trade_flow_bot.py --tickers AAPL MSFT GOOGL
    python trade_flow_bot.py --tickers AAPL MSFT --synthetic
    python trade_flow_bot.py --predict-only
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
    tickers: List[str] = field(default_factory=lambda: ["AAPL", "MSFT", "GOOGL"])
    start: str = "2018-01-01"
    end: Optional[str] = None
    interval: str = "1d"             # "1d" (robust, long history) or intraday e.g. "60m", "30m", "15m"
    period: str = "59d"              # used instead of start/end for intraday intervals (yfinance limit)

    cmf_window: int = 20             # rolling window for Chaikin Money Flow
    entry_threshold: float = 0.15    # |CMF| needed to open a position
    exit_threshold: float = 0.05     # |CMF| below this closes an open position (hysteresis)
    toxicity_window: int = 20        # window for the flow-dispersion ("toxicity") indicator
    predict_horizon: int = 1         # bars ahead used for the predictive validation check

    allow_short: bool = True
    test_frac: float = 0.3

    state_path: str = "flow_state.json"
    log_path: str = "flow_signal_log.csv"
    seed: int = 42


# ----------------------------------------------------------------------
# 1. Data loading
# ----------------------------------------------------------------------

def load_real_ohlcv(tickers: List[str], cfg: Config) -> dict:
    import yfinance as yf

    data = {}
    for t in tickers:
        if cfg.interval == "1d":
            end = cfg.end or (market_today() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            df = yf.download(t, start=cfg.start, end=end, interval="1d", progress=False, auto_adjust=True)
        else:
            # yfinance restricts intraday history to a recent rolling window
            # (e.g. ~60 days for hourly bars) — use `period`, not start/end.
            df = yf.download(t, period=cfg.period, interval=cfg.interval, progress=False, auto_adjust=True)

        if df.empty:
            raise ValueError(f"No data returned for {t}. Check the ticker symbol or interval/period combo.")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        data[t] = df
        print(f"  {t}: fetched {len(df)} bars ({cfg.interval}), last bar {df.index[-1]}")

    return data


def load_synthetic_ohlcv(tickers: List[str], seed: int, n_bars: int = 1500) -> dict:
    """Synthetic OHLCV where a LATENT order-flow-imbalance process genuinely
    drives both (a) where the close lands within each bar's range, and (b)
    the next bar's return. This creates a real, known predictive
    relationship in the synthetic case — which lets the predictive
    validation step in this bot prove the *mechanism* works correctly,
    something you can't verify by looking at real data alone (since real
    predictive power, if any, is unknown ahead of time). NOT real market
    data — for offline pipeline testing only."""
    rng = np.random.default_rng(seed)
    today = market_today()
    dates = pd.bdate_range(end=today, periods=n_bars)
    n_bars = len(dates)

    data = {}
    for i, t in enumerate(tickers):
        base_price = 50 + i * 20

        # Latent order flow imbalance: slow-moving, mean-reverting, in [-1, 1]
        imbalance = np.zeros(n_bars)
        for j in range(1, n_bars):
            imbalance[j] = np.clip(0.9 * imbalance[j - 1] + rng.normal(0, 0.08), -1, 1)

        close = np.zeros(n_bars)
        close[0] = base_price
        for j in range(1, n_bars):
            # Next bar's return is genuinely nudged by yesterday's imbalance
            # (a real, if modest, predictive edge) plus noise.
            edge = 0.0015 * imbalance[j - 1]
            close[j] = close[j - 1] * np.exp(edge + rng.normal(0, 0.012))

        # Build High/Low/Open so the close's LOCATION within the bar's range
        # reflects that same day's imbalance (imbalance>0 -> close near high).
        bar_range = np.abs(close) * rng.uniform(0.008, 0.02, n_bars)
        mfm_target = imbalance  # what we want the money-flow-multiplier to reflect
        high = close + bar_range * (1 - mfm_target) / 2 + bar_range * 0.05
        low = close - bar_range * (1 + mfm_target) / 2 - bar_range * 0.05
        high = np.maximum(high, close)
        low = np.minimum(low, close)
        open_ = low + (high - low) * rng.uniform(0.3, 0.7, n_bars)
        volume = rng.integers(1_000_000, 8_000_000, n_bars).astype(float)

        data[t] = pd.DataFrame({
            "Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume,
        }, index=dates)

    return data


# ----------------------------------------------------------------------
# 2. Money flow multiplier, Chaikin Money Flow, toxicity
# ----------------------------------------------------------------------

def money_flow_multiplier(df: pd.DataFrame) -> pd.Series:
    """Where the close landed within the bar's high-low range, rescaled to
    [-1, +1]. This is the core bulk-volume-classification proxy: it's our
    best guess, from OHLC alone, of whether a bar's volume was more
    buyer-driven (close near high) or seller-driven (close near low)."""
    rng_ = (df["High"] - df["Low"]).replace(0, np.nan)
    mfm = ((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / rng_
    return mfm.fillna(0.0)


def chaikin_money_flow(df: pd.DataFrame, window: int) -> pd.Series:
    mfm = money_flow_multiplier(df)
    mfv = mfm * df["Volume"]
    return mfv.rolling(window).sum() / df["Volume"].rolling(window).sum()


def flow_toxicity(df: pd.DataFrame, window: int) -> pd.Series:
    """Rolling dispersion of the money flow multiplier — a rough proxy for
    how 'one-sided vs. contested' recent trading has been. High dispersion
    (bars swinging between strongly buyer- and strongly seller-driven) can
    indicate elevated uncertainty/informed-trading risk, echoing the spirit
    of the VPIN 'flow toxicity' concept without needing true tick data."""
    return money_flow_multiplier(df).rolling(window).std()


# ----------------------------------------------------------------------
# 3. Predictive validation — does this signal actually predict anything?
# ----------------------------------------------------------------------

def validate_predictive_power(df: pd.DataFrame, cmf: pd.Series, horizon: int) -> dict:
    """The core honesty check for a 'prediction' bot: correlate today's flow
    signal with the return `horizon` bars later, and compute the hit rate
    (how often the sign of the signal matches the sign of the future
    return). A real predictive signal should show correlation clearly away
    from zero and a hit rate clearly away from 50%."""
    fwd_return = df["Close"].shift(-horizon) / df["Close"] - 1
    valid = pd.DataFrame({"cmf": cmf, "fwd_return": fwd_return}).dropna()
    if len(valid) < 30:
        return {"correlation": float("nan"), "hit_rate": float("nan"), "n_obs": len(valid)}

    correlation = valid["cmf"].corr(valid["fwd_return"])
    hit_rate = (np.sign(valid["cmf"]) == np.sign(valid["fwd_return"])).mean()
    return {"correlation": correlation, "hit_rate": hit_rate, "n_obs": len(valid)}


# ----------------------------------------------------------------------
# 4. Signal generation (hysteresis, same pattern as the other bots)
# ----------------------------------------------------------------------

def stateful_direction(cmf: pd.Series, cfg: Config) -> pd.Series:
    direction = pd.Series(0.0, index=cmf.index)
    position = 0
    for date, val in cmf.items():
        if pd.isna(val):
            direction[date] = position
            continue
        if position == 0:
            if val >= cfg.entry_threshold:
                position = 1
            elif val <= -cfg.entry_threshold and cfg.allow_short:
                position = -1
        else:
            if position == 1 and val <= cfg.exit_threshold:
                position = 0 if val > -cfg.entry_threshold else (-1 if cfg.allow_short else 0)
            elif position == -1 and val >= -cfg.exit_threshold:
                position = 0 if val < cfg.entry_threshold else 1
        direction[date] = position
    return direction


def direction_to_signal(direction: float, prev_direction: Optional[float]) -> str:
    if direction > 0:
        return "BUY" if prev_direction != 1 else "HOLD_LONG"
    if direction < 0:
        return "SELL" if prev_direction != -1 else "HOLD_SHORT"
    if prev_direction in (1, -1):
        return "EXIT"
    return "FLAT"


# ----------------------------------------------------------------------
# 5. Backtest
# ----------------------------------------------------------------------

def build_ticker_frame(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    cmf = chaikin_money_flow(df, cfg.cmf_window)
    toxicity = flow_toxicity(df, cfg.toxicity_window)
    direction = stateful_direction(cmf, cfg)
    daily_ret = df["Close"].pct_change(fill_method=None).fillna(0)
    strategy_ret = direction.shift(1).fillna(0) * daily_ret

    out = pd.DataFrame({
        "close": df["Close"], "cmf": cmf, "toxicity": toxicity, "direction": direction,
        "daily_ret": daily_ret, "strategy_ret": strategy_ret,
    })
    out["strategy_cum"] = (1 + out["strategy_ret"]).cumprod()
    out["buyhold_cum"] = (1 + out["daily_ret"]).cumprod()
    return out


def backtest_portfolio(data: dict, cfg: Config) -> dict:
    per_ticker = {t: build_ticker_frame(data[t], cfg) for t in data}
    strat_rets = pd.DataFrame({t: per_ticker[t]["strategy_ret"] for t in data})
    bh_rets = pd.DataFrame({t: per_ticker[t]["daily_ret"] for t in data})

    portfolio = pd.DataFrame({
        "strategy_ret": strat_rets.mean(axis=1),
        "buyhold_ret": bh_rets.mean(axis=1),
    })
    portfolio["strategy_cum"] = (1 + portfolio["strategy_ret"]).cumprod()
    portfolio["buyhold_cum"] = (1 + portfolio["buyhold_ret"]).cumprod()

    return {"per_ticker": per_ticker, "portfolio": portfolio}


# ----------------------------------------------------------------------
# 6. State persistence
# ----------------------------------------------------------------------

def save_state(cfg: Config, positions: dict):
    state = {
        "tickers": cfg.tickers, "start": cfg.start, "interval": cfg.interval, "period": cfg.period,
        "cmf_window": cfg.cmf_window, "entry_threshold": cfg.entry_threshold,
        "exit_threshold": cfg.exit_threshold, "toxicity_window": cfg.toxicity_window,
        "predict_horizon": cfg.predict_horizon, "allow_short": cfg.allow_short,
        "positions": positions,
    }
    with open(cfg.state_path, "w") as f:
        json.dump(state, f, indent=2)
    print(f"Saved state -> {cfg.state_path}")


def load_state(state_path: str) -> dict:
    if not os.path.exists(state_path):
        raise FileNotFoundError(
            f"No saved state at '{state_path}'. Run once WITHOUT --predict-only "
            f"first to validate the signal and save state."
        )
    with open(state_path) as f:
        return json.load(f)


def log_signals(rows: list, log_path: str):
    df_new = pd.DataFrame(rows)
    if os.path.exists(log_path):
        df_new.to_csv(log_path, mode="a", header=False, index=False)
    else:
        df_new.to_csv(log_path, mode="w", header=True, index=False)


# ----------------------------------------------------------------------
# 7. Chart
# ----------------------------------------------------------------------

def plot_ticker(t: str, df: pd.DataFrame, val: dict, cfg: Config, n_bars: int = 250,
                 save_path: Optional[str] = None):
    import matplotlib.pyplot as plt

    save_path = save_path or f"flow_chart_{t}.png"
    recent = df.tail(n_bars)

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True,
                              gridspec_kw={"height_ratios": [2, 1.3, 1]})

    axes[0].plot(recent.index, recent["close"], color="#111827", linewidth=1.1)
    axes[0].set_title(f"{t} — price ({n_bars} bars)")

    axes[1].plot(recent.index, recent["cmf"], color="#2563eb", linewidth=1.1, label="Chaikin Money Flow")
    axes[1].axhline(cfg.entry_threshold, color="#2ecc71", linestyle="--", linewidth=0.8, label="entry")
    axes[1].axhline(-cfg.entry_threshold, color="#e74c3c", linestyle="--", linewidth=0.8)
    axes[1].axhline(0, color="#111827", linewidth=0.6)
    axes[1].set_ylim(-1, 1)
    axes[1].set_title("Chaikin Money Flow (order-flow-imbalance proxy)")
    axes[1].legend(fontsize=8)

    axes[2].plot(recent.index, recent["toxicity"], color="#f59e0b", linewidth=1)
    axes[2].set_title("Flow dispersion ('toxicity' proxy) — higher = more contested flow")

    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved -> {save_path}")
    return save_path


def plot_predictive_scatter(all_val: dict, save_path: str = "flow_predictive_validation.png"):
    import matplotlib.pyplot as plt

    n = len(all_val)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4), squeeze=False)
    for i, (t, v) in enumerate(all_val.items()):
        ax = axes[0][i]
        ax.scatter(v["cmf_vals"], v["fwd_returns"], s=8, alpha=0.4, color="#2563eb")
        ax.axhline(0, color="#111827", linewidth=0.6)
        ax.axvline(0, color="#111827", linewidth=0.6)
        ax.set_title(f"{t}\ncorr={v['correlation']:.3f}, hit_rate={v['hit_rate']:.1%}")
        ax.set_xlabel("CMF (today)")
        ax.set_ylabel("forward return")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Predictive validation chart saved -> {save_path}")
    return save_path


# ----------------------------------------------------------------------
# 8. Main pipeline
# ----------------------------------------------------------------------

def run(cfg: Config, synthetic: bool = False, plot: bool = True, plot_bars: int = 250):
    print(f"[1/5] Loading OHLCV for {cfg.tickers} (synthetic={synthetic}, interval={cfg.interval}) ...")
    data = load_synthetic_ohlcv(cfg.tickers, cfg.seed) if synthetic else load_real_ohlcv(cfg.tickers, cfg)

    print(f"\n[2/5] Computing Chaikin Money Flow (window={cfg.cmf_window}) and validating "
          f"predictive power ({cfg.predict_horizon}-bar forward returns) ...")
    validation = {}
    for t in cfg.tickers:
        cmf = chaikin_money_flow(data[t], cfg.cmf_window)
        val = validate_predictive_power(data[t], cmf, cfg.predict_horizon)
        fwd_return = data[t]["Close"].shift(-cfg.predict_horizon) / data[t]["Close"] - 1
        joined = pd.DataFrame({"cmf": cmf, "fwd_return": fwd_return}).dropna()
        val["cmf_vals"] = joined["cmf"].values
        val["fwd_returns"] = joined["fwd_return"].values
        validation[t] = val
        verdict = "some real signal" if abs(val["correlation"]) > 0.05 and val["n_obs"] > 100 else \
                  "little to no detectable signal"
        print(f"  {t:6s}  correlation(CMF, fwd_ret)={val['correlation']:+.4f}  "
              f"hit_rate={val['hit_rate']:.1%}  n={val['n_obs']}  -> {verdict}")

    print("\n  Read this honestly: correlation near 0 and hit_rate near 50% means the flow proxy")
    print("  is NOT meaningfully predictive on this data — that's a legitimate, important result,")
    print("  not a bug. Trading a signal with no validated edge just adds cost for no benefit.")

    print("\n[3/5] Backtesting ...")
    bt = backtest_portfolio(data, cfg)
    portfolio, per_ticker = bt["portfolio"], bt["per_ticker"]
    n_test = int(len(portfolio) * cfg.test_frac)
    test = portfolio.tail(n_test)
    strat_total = test["strategy_cum"].iloc[-1] / test["strategy_cum"].iloc[0] - 1
    bh_total = test["buyhold_cum"].iloc[-1] / test["buyhold_cum"].iloc[0] - 1
    print(f"      -> Backtest window: last {n_test} bars ({cfg.test_frac:.0%} of history)")
    print(f"      -> Strategy return over that window : {strat_total:+.2%}")
    print(f"      -> Equal-weight buy&hold return      : {bh_total:+.2%}")

    print("\n[4/5] Current signal per ticker:")
    today_et = market_today()
    positions_state = {}
    log_rows = []
    for t in cfg.tickers:
        df = per_ticker[t]
        latest = df.iloc[-1]
        direction = latest["direction"]
        signal = direction_to_signal(direction, None)
        positions_state[t] = float(direction)

        last_ts = df.index[-1]
        if cfg.interval == "1d":
            expected_next = last_ts + pd.tseries.offsets.BDay(1)
            is_stale = expected_next.normalize() < today_et.normalize()
        else:
            is_stale = False  # staleness check less meaningful for intraday bars here
        stale_flag = "  ⚠ STALE" if is_stale else ""

        print(f"  {t:6s}  CMF={latest['cmf']:+.3f}  toxicity={latest['toxicity']:.3f}  "
              f"signal={signal}{stale_flag}")
        log_rows.append({
            "run_timestamp": datetime.now().isoformat(timespec="seconds"),
            "ticker": t, "as_of": str(last_ts),
            "cmf": round(float(latest["cmf"]), 4), "toxicity": round(float(latest["toxicity"]), 4),
            "signal": signal,
            "predictive_correlation": round(float(validation[t]["correlation"]), 4),
            "predictive_hit_rate": round(float(validation[t]["hit_rate"]), 4),
        })

    save_state(cfg, positions_state)
    log_signals(log_rows, cfg.log_path)

    print("\n[5/5] Done.")
    if plot:
        for t in cfg.tickers:
            plot_ticker(t, per_ticker[t], validation[t], cfg, n_bars=plot_bars)
        plot_predictive_scatter(validation)

    print(f"\nNext time, get today's signals instantly with:")
    print(f"  python {os.path.basename(sys.argv[0])} --predict-only")

    return bt, validation


def predict_only(state_path: str = "flow_state.json", log_path: str = "flow_signal_log.csv",
                  synthetic: bool = False, plot: bool = False):
    state = load_state(state_path)
    cfg = Config(
        tickers=state["tickers"], start=state["start"], interval=state["interval"], period=state["period"],
        cmf_window=state["cmf_window"], entry_threshold=state["entry_threshold"],
        exit_threshold=state["exit_threshold"], toxicity_window=state["toxicity_window"],
        predict_horizon=state["predict_horizon"], allow_short=state["allow_short"],
        state_path=state_path, log_path=log_path,
    )
    prev_positions = state.get("positions", {})

    print(f"Loaded saved universe: {cfg.tickers}")
    data = load_synthetic_ohlcv(cfg.tickers, cfg.seed) if synthetic else load_real_ohlcv(cfg.tickers, cfg)

    new_positions = {}
    log_rows = []
    per_ticker = {}
    for t in cfg.tickers:
        df = build_ticker_frame(data[t], cfg)
        per_ticker[t] = df
        latest = df.iloc[-1]
        direction = float(latest["direction"])
        prev_direction = prev_positions.get(t)
        signal = direction_to_signal(direction, prev_direction)
        new_positions[t] = direction

        print(f"  {t:6s}  CMF={latest['cmf']:+.3f}  toxicity={latest['toxicity']:.3f}  signal={signal}")
        log_rows.append({
            "run_timestamp": datetime.now().isoformat(timespec="seconds"),
            "ticker": t, "as_of": str(df.index[-1]),
            "cmf": round(float(latest["cmf"]), 4), "toxicity": round(float(latest["toxicity"]), 4),
            "signal": signal, "predictive_correlation": None, "predictive_hit_rate": None,
        })

    save_state(cfg, new_positions)
    log_signals(log_rows, log_path)

    if plot:
        for t in cfg.tickers:
            plot_ticker(t, per_ticker[t], {}, cfg)

    return new_positions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trade flow prediction bot (Chaikin Money Flow proxy)")
    parser.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT", "GOOGL"])
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--interval", default="1d", help="'1d' or intraday e.g. '60m','30m','15m'")
    parser.add_argument("--period", default="59d", help="Used instead of start/end for intraday intervals")
    parser.add_argument("--cmf-window", type=int, default=20)
    parser.add_argument("--entry-threshold", type=float, default=0.15)
    parser.add_argument("--exit-threshold", type=float, default=0.05)
    parser.add_argument("--toxicity-window", type=int, default=20)
    parser.add_argument("--predict-horizon", type=int, default=1)
    parser.add_argument("--no-short", dest="allow_short", action="store_false")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--plot", action="store_true", default=True)
    parser.add_argument("--no-plot", dest="plot", action="store_false")
    parser.add_argument("--plot-bars", type=int, default=250)
    parser.add_argument("--state-path", default="flow_state.json")
    parser.add_argument("--log-path", default="flow_signal_log.csv")
    parser.add_argument("--predict-only", action="store_true")
    args, unknown = parser.parse_known_args()

    if args.predict_only:
        predict_only(state_path=args.state_path, log_path=args.log_path,
                     synthetic=args.synthetic, plot=args.plot)
    else:
        cfg = Config(
            tickers=args.tickers, start=args.start, end=args.end, interval=args.interval, period=args.period,
            cmf_window=args.cmf_window, entry_threshold=args.entry_threshold, exit_threshold=args.exit_threshold,
            toxicity_window=args.toxicity_window, predict_horizon=args.predict_horizon,
            allow_short=args.allow_short, state_path=args.state_path, log_path=args.log_path,
        )
        run(cfg, synthetic=args.synthetic, plot=args.plot, plot_bars=args.plot_bars)
