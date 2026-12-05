"""
Pairs Trading Bot
=================

Market-neutral statistical arbitrage: finds pairs of stocks whose prices
move together over the long run (cointegrated), tracks the "spread"
between them, and trades the bet that the spread reverts to its historical
mean when it stretches too far — short the leg that's relatively expensive,
long the leg that's relatively cheap, profit from convergence.

Unlike the directional LSTM bot, this doesn't predict up/down for a single
stock — it predicts the RELATIONSHIP between two stocks reverting, which is
a different (and structurally more market-neutral) bet.

⚠️ DISCLAIMER: Educational tool, not financial advice. Cointegration
relationships can and do break down (regime changes, M&A, sector shocks),
which is exactly when this strategy loses money. No transaction costs,
borrow fees for shorting, or slippage are modeled in the backtest. Never
trade on this alone — use proper risk management.

Requirements:
    pip install yfinance pandas numpy statsmodels matplotlib

Usage:
    # Scan a universe of tickers for the best cointegrated pair, backtest it
    python pairs_trading_bot.py --universe KO PEP XOM CVX MSFT GOOGL AAPL META

    # Trade a specific pair directly, skip scanning
    python pairs_trading_bot.py --pair KO PEP

    # Test offline with synthetic (fake but genuinely cointegrated) data
    python pairs_trading_bot.py --pair KO PEP --synthetic

    # Fast daily check using a previously saved pair + position state
    python pairs_trading_bot.py --predict-only
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from itertools import combinations
from typing import List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless-safe; charts are saved to file, not popped up

MARKET_TZ = "America/New_York"


def market_today() -> pd.Timestamp:
    """Today's calendar date in the US market's timezone (tz-naive), so it
    compares cleanly against yfinance's date index regardless of where this
    script is actually run from."""
    now_et = datetime.now(ZoneInfo(MARKET_TZ))
    return pd.Timestamp(now_et.date())


# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------

@dataclass
class Config:
    universe: List[str] = field(default_factory=lambda: [
        "KO", "PEP", "XOM", "CVX", "MSFT", "GOOGL", "AAPL", "META"
    ])
    pair: Optional[Tuple[str, str]] = None   # if set, skip scanning and use this pair directly
    start: str = "2018-01-01"
    end: Optional[str] = None

    coint_pvalue_max: float = 0.05   # Engle-Granger p-value threshold to call a pair "cointegrated"
    hedge_lookback: int = 252        # trading days used to estimate the hedge ratio (beta)
    zscore_window: int = 20          # rolling window for the spread's z-score

    entry_z: float = 2.0             # open a position when |z| crosses this
    exit_z: float = 0.5              # close a position when |z| falls back below this
    stop_z: float = 3.5              # hard stop-loss: close if |z| blows past this (relationship may be broken)

    test_frac: float = 0.3           # fraction of history held out for backtesting

    state_path: str = "pairs_state.json"
    log_path: str = "pairs_signal_log.csv"
    seed: int = 42


# ----------------------------------------------------------------------
# 1. Data loading
# ----------------------------------------------------------------------

def load_real_prices(tickers: List[str], start: str, end: Optional[str]) -> pd.DataFrame:
    """Download adjusted close prices for a list of tickers, aligned into one DataFrame."""
    import yfinance as yf

    if end is None:
        end = (market_today() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    closes = {}
    for t in tickers:
        df = yf.download(t, start=start, end=end, progress=False, auto_adjust=True)
        if df.empty:
            raise ValueError(f"No data returned for {t}. Check the ticker symbol.")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        closes[t] = df["Close"]
        print(f"  {t}: fetched {start} to {end}, last close on {df.index[-1].date()}")

    prices = pd.DataFrame(closes).dropna()
    return prices


def load_synthetic_prices(tickers: List[str], seed: int, n_days: int = 1500) -> pd.DataFrame:
    """Generate synthetic price series where every pair is genuinely
    cointegrated (shared random-walk component + independent mean-reverting
    noise per ticker) — so the pipeline can be tested end-to-end offline,
    with the coint test actually finding valid pairs. NOT real market data."""
    rng = np.random.default_rng(seed)
    today = market_today()
    dates = pd.bdate_range(end=today, periods=n_days)
    n_days = len(dates)

    # One shared random walk = the "common trend" every ticker rides
    common_trend = rng.normal(0, 0.01, n_days).cumsum()

    closes = {}
    for i, t in enumerate(tickers):
        base_price = 30 + i * 15
        # Idiosyncratic noise is MEAN-REVERTING (Ornstein-Uhlenbeck-ish), not
        # a random walk itself — this is what makes ticker vs. ticker
        # cointegrated: they share the trend, diverge briefly, snap back.
        idio = np.zeros(n_days)
        for j in range(1, n_days):
            idio[j] = 0.95 * idio[j - 1] + rng.normal(0, 0.015)
        log_price = np.log(base_price) + common_trend + idio
        closes[t] = np.exp(log_price)

    prices = pd.DataFrame(closes, index=dates)
    return prices


# ----------------------------------------------------------------------
# 2. Cointegration scanning + hedge ratio
# ----------------------------------------------------------------------

def scan_cointegrated_pairs(prices: pd.DataFrame, pvalue_max: float = 0.05) -> pd.DataFrame:
    """Engle-Granger cointegration test on every pair in the universe.
    Returns a DataFrame of candidate pairs sorted by p-value (lower = stronger
    evidence of cointegration)."""
    from statsmodels.tsa.stattools import coint

    results = []
    for a, b in combinations(prices.columns, 2):
        try:
            score, pvalue, _ = coint(prices[a], prices[b])
            results.append({"stock_a": a, "stock_b": b, "pvalue": pvalue, "score": score})
        except Exception as e:
            print(f"  [skip] {a}/{b}: {e}")

    df = pd.DataFrame(results).sort_values("pvalue")
    df["cointegrated"] = df["pvalue"] <= pvalue_max
    return df


def compute_hedge_ratio(prices: pd.DataFrame, a: str, b: str, lookback: int) -> float:
    """OLS hedge ratio: price_a = alpha + beta * price_b + residual.
    beta tells you how many shares of B to trade per share of A so the
    combined position (long A, short beta*B) is priced consistently.
    Estimated on the most recent `lookback` days only, not the full
    history, so it adapts to a relationship that may drift over time."""
    import statsmodels.api as sm

    window = prices.tail(lookback)
    X = sm.add_constant(window[b])
    model = sm.OLS(window[a], X).fit()
    beta = model.params[b]
    return float(beta)


# ----------------------------------------------------------------------
# 3. Spread, z-score, signals
# ----------------------------------------------------------------------

def compute_spread(prices: pd.DataFrame, a: str, b: str, beta: float) -> pd.Series:
    return prices[a] - beta * prices[b]


def compute_zscore(spread: pd.Series, window: int) -> pd.Series:
    roll_mean = spread.rolling(window).mean()
    roll_std = spread.rolling(window).std()
    return (spread - roll_mean) / roll_std


def generate_signals(zscore: pd.Series, cfg: Config) -> pd.Series:
    """Stateful signal generation: walks the z-score series day by day,
    tracking whether a position is open, and emits one of:
    LONG_SPREAD, SHORT_SPREAD, EXIT, STOP, HOLD (no action / staying flat)."""
    signals = pd.Series("HOLD", index=zscore.index, dtype=object)
    position = None  # None, "LONG_SPREAD", or "SHORT_SPREAD"

    for date, z in zscore.items():
        if pd.isna(z):
            continue
        if position is None:
            if z >= cfg.entry_z:
                signals[date] = "SHORT_SPREAD"   # spread too high -> short A, long B
                position = "SHORT_SPREAD"
            elif z <= -cfg.entry_z:
                signals[date] = "LONG_SPREAD"    # spread too low -> long A, short B
                position = "LONG_SPREAD"
        else:
            if abs(z) >= cfg.stop_z:
                signals[date] = "STOP"
                position = None
            elif abs(z) <= cfg.exit_z:
                signals[date] = "EXIT"
                position = None
            else:
                signals[date] = f"HOLDING_{position}"

    return signals


# ----------------------------------------------------------------------
# 4. Backtest
# ----------------------------------------------------------------------

def backtest_pairs(prices: pd.DataFrame, a: str, b: str, beta: float,
                    zscore: pd.Series, signals: pd.Series) -> pd.DataFrame:
    """Simple dollar-neutral backtest: 1 unit long/short leg A, beta units
    of the opposite side on leg B. No transaction costs, borrow fees, or
    slippage modeled — treat this as a sanity check, not realistic P&L."""
    ret_a = prices[a].pct_change().fillna(0)
    ret_b = prices[b].pct_change().fillna(0)

    position = 0        # +1 = long spread (long A, short B), -1 = short spread, 0 = flat
    positions = []
    for sig in signals:
        if sig == "LONG_SPREAD":
            position = 1
        elif sig == "SHORT_SPREAD":
            position = -1
        elif sig in ("EXIT", "STOP"):
            position = 0
        positions.append(position)

    pos_series = pd.Series(positions, index=signals.index)
    # spread daily return ~ leg A return - beta-weighted leg B return
    spread_ret = ret_a - beta * ret_b
    strategy_ret = pos_series.shift(1).fillna(0) * spread_ret

    result = pd.DataFrame({
        "date": prices.index,
        "spread": compute_spread(prices, a, b, beta),
        "zscore": zscore,
        "signal": signals,
        "position": pos_series,
        "strategy_ret": strategy_ret,
    })
    result["strategy_cum"] = (1 + result["strategy_ret"]).cumprod()
    return result


# ----------------------------------------------------------------------
# 5. State persistence (so a daily run remembers if you're already in a trade)
# ----------------------------------------------------------------------

def save_state(cfg: Config, a: str, b: str, beta: float, position: Optional[str],
               entry_date: Optional[str] = None, entry_zscore: Optional[float] = None):
    state = {
        "stock_a": a,
        "stock_b": b,
        "beta": beta,
        "position": position,
        "entry_date": entry_date,
        "entry_zscore": entry_zscore,
        "zscore_window": cfg.zscore_window,
        "hedge_lookback": cfg.hedge_lookback,
        "entry_z": cfg.entry_z,
        "exit_z": cfg.exit_z,
        "stop_z": cfg.stop_z,
        "start": cfg.start,
    }
    with open(cfg.state_path, "w") as f:
        json.dump(state, f, indent=2)
    print(f"Saved pair state -> {cfg.state_path}")


def load_state(state_path: str) -> dict:
    if not os.path.exists(state_path):
        raise FileNotFoundError(
            f"No saved pair state at '{state_path}'. Run once WITHOUT --predict-only "
            f"first to scan/select a pair and save it."
        )
    with open(state_path) as f:
        return json.load(f)


def log_signal(row: dict, log_path: str):
    df_row = pd.DataFrame([row])
    if os.path.exists(log_path):
        df_row.to_csv(log_path, mode="a", header=False, index=False)
    else:
        df_row.to_csv(log_path, mode="w", header=True, index=False)


# ----------------------------------------------------------------------
# 6. Chart
# ----------------------------------------------------------------------

def plot_pair(prices: pd.DataFrame, bt: pd.DataFrame, a: str, b: str, cfg: Config,
              n_days: int = 180, save_path: str = "pairs_chart.png"):
    import matplotlib.pyplot as plt

    recent = bt.tail(n_days).set_index("date")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                    gridspec_kw={"height_ratios": [1, 1]})

    ax1.plot(recent.index, prices[a].reindex(recent.index), label=a, color="#2563eb")
    ax1_r = ax1.twinx()
    ax1_r.plot(recent.index, prices[b].reindex(recent.index), label=b, color="#f59e0b")
    ax1.set_title(f"{a} vs {b} — price ({n_days} sessions)")
    ax1.legend(loc="upper left")
    ax1_r.legend(loc="upper right")

    ax2.plot(recent.index, recent["zscore"], color="#111827", linewidth=1.2, label="z-score")
    ax2.axhline(cfg.entry_z, color="#e74c3c", linestyle="--", linewidth=1, label="entry")
    ax2.axhline(-cfg.entry_z, color="#e74c3c", linestyle="--", linewidth=1)
    ax2.axhline(cfg.exit_z, color="#2ecc71", linestyle=":", linewidth=1, label="exit")
    ax2.axhline(-cfg.exit_z, color="#2ecc71", linestyle=":", linewidth=1)
    ax2.axhline(0, color="#9ca3af", linewidth=0.8)

    entries = recent[recent["signal"].isin(["LONG_SPREAD", "SHORT_SPREAD"])]
    exits = recent[recent["signal"].isin(["EXIT", "STOP"])]
    ax2.scatter(entries.index, entries["zscore"], color="#2563eb", marker="^", s=70, zorder=5, label="entry signal")
    ax2.scatter(exits.index, exits["zscore"], color="#6b7280", marker="v", s=70, zorder=5, label="exit signal")

    ax2.set_title("Spread z-score")
    ax2.legend(loc="upper left", fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved -> {save_path}")
    return save_path


# ----------------------------------------------------------------------
# 7. Main pipeline
# ----------------------------------------------------------------------

def run(cfg: Config, synthetic: bool = False, plot: bool = True, plot_days: int = 180):
    load_tickers = list(cfg.pair) if cfg.pair else cfg.universe
    print(f"[1/6] Loading prices for {'pair' if cfg.pair else 'universe'}: {load_tickers} (synthetic={synthetic}) ...")
    prices = load_synthetic_prices(load_tickers, cfg.seed) if synthetic \
        else load_real_prices(load_tickers, cfg.start, cfg.end)
    print(f"      -> {len(prices)} aligned trading days")

    if cfg.pair:
        a, b = cfg.pair
        print(f"[2/6] Using specified pair: {a} / {b} (skipping scan)")
    else:
        print("[2/6] Scanning all pairs for cointegration (Engle-Granger test) ...")
        scan = scan_cointegrated_pairs(prices, pvalue_max=cfg.coint_pvalue_max)
        print(scan.to_string(index=False))
        candidates = scan[scan["cointegrated"]]
        if candidates.empty:
            print(f"\n  No pairs found with p-value <= {cfg.coint_pvalue_max}.")
            print("  Try a larger/different universe, a longer history, or relax --coint-pvalue-max.")
            return None
        best = candidates.iloc[0]
        a, b = best["stock_a"], best["stock_b"]
        print(f"\n  -> Best pair: {a} / {b}  (p-value={best['pvalue']:.4f})")

    print(f"[3/6] Estimating hedge ratio (last {cfg.hedge_lookback} sessions) ...")
    beta = compute_hedge_ratio(prices, a, b, cfg.hedge_lookback)
    print(f"      -> beta = {beta:.4f}  (spread = {a} - {beta:.4f} * {b})")

    print(f"[4/6] Computing spread & rolling {cfg.zscore_window}-day z-score ...")
    spread = compute_spread(prices, a, b, beta)
    zscore = compute_zscore(spread, cfg.zscore_window)
    signals = generate_signals(zscore, cfg)

    print("[5/6] Backtesting (long/short spread, no fees/borrow costs modeled) ...")
    bt = backtest_pairs(prices, a, b, beta, zscore, signals)
    n_test = int(len(bt) * cfg.test_frac)
    bt_test = bt.tail(n_test)
    total_ret = bt_test["strategy_cum"].iloc[-1] / bt_test["strategy_cum"].iloc[0] - 1
    n_trades = signals.isin(["LONG_SPREAD", "SHORT_SPREAD"]).sum()
    print(f"      -> Backtest window: last {n_test} sessions ({cfg.test_frac:.0%} of history)")
    print(f"      -> Strategy return over that window : {total_ret:+.2%}")
    print(f"      -> Number of entries taken           : {n_trades}")

    latest = bt.iloc[-1]
    today_et = market_today()
    is_stale = (today_et - latest["date"].normalize()).days > 3
    print("\n[6/6] Current status:")
    print(f"  Today (US market date) : {today_et.date()}")
    print(f"  Data as of              : {latest['date'].date()}")
    print(f"  Pair                    : {a} / {b}  (beta={beta:.4f})")
    print(f"  Current z-score         : {latest['zscore']:.3f}")
    print(f"  >>> SIGNAL: {latest['signal']} <<<")
    if is_stale:
        print(f"  ⚠ WARNING: data is {(today_et - latest['date'].normalize()).days} day(s) "
              f"behind today's US market date — treat this signal as informational only "
              f"until you refresh with current data.")

    # Persist position state so a future --predict-only run knows what's open
    position = None
    if latest["signal"] in ("LONG_SPREAD", "SHORT_SPREAD"):
        position = latest["signal"]
    elif latest["signal"].startswith("HOLDING_"):
        position = latest["signal"].replace("HOLDING_", "")
    save_state(cfg, a, b, beta, position,
               entry_date=latest["date"].strftime("%Y-%m-%d") if position else None,
               entry_zscore=float(latest["zscore"]) if position else None)

    log_signal({
        "run_timestamp": datetime.now().isoformat(timespec="seconds"),
        "stock_a": a, "stock_b": b, "beta": round(beta, 4),
        "as_of_date": latest["date"].strftime("%Y-%m-%d"),
        "zscore": round(float(latest["zscore"]), 4),
        "signal": latest["signal"],
    }, cfg.log_path)

    if plot:
        plot_pair(prices, bt, a, b, cfg, n_days=plot_days)

    print(f"\nNext time, get today's signal instantly with:")
    print(f"  python {os.path.basename(sys.argv[0])} --predict-only")

    return bt, a, b, beta


def predict_only(state_path: str = "pairs_state.json", log_path: str = "pairs_signal_log.csv",
                  synthetic: bool = False, plot: bool = False, plot_days: int = 180):
    """Fast daily path: load the saved pair + hedge ratio + open-position
    state, fetch fresh prices, and just report today's z-score/signal
    without re-scanning the whole universe or re-estimating beta."""
    state = load_state(state_path)
    a, b = state["stock_a"], state["stock_b"]
    beta = state["beta"]

    cfg = Config(
        universe=[a, b], pair=(a, b),
        zscore_window=state["zscore_window"], hedge_lookback=state["hedge_lookback"],
        entry_z=state["entry_z"], exit_z=state["exit_z"], stop_z=state["stop_z"],
        start=state["start"], state_path=state_path, log_path=log_path,
    )

    print(f"Loaded saved pair: {a} / {b}  (beta={beta:.4f})")
    prices = load_synthetic_prices([a, b], cfg.seed) if synthetic \
        else load_real_prices([a, b], cfg.start, cfg.end)

    spread = compute_spread(prices, a, b, beta)
    zscore = compute_zscore(spread, cfg.zscore_window)

    # Continue the signal state machine from wherever it was left off
    open_position = state.get("position")
    latest_z = zscore.iloc[-1]
    latest_date = prices.index[-1]

    if open_position is None:
        if latest_z >= cfg.entry_z:
            signal = "SHORT_SPREAD"
        elif latest_z <= -cfg.entry_z:
            signal = "LONG_SPREAD"
        else:
            signal = "HOLD"
    else:
        if abs(latest_z) >= cfg.stop_z:
            signal = "STOP"
        elif abs(latest_z) <= cfg.exit_z:
            signal = "EXIT"
        else:
            signal = f"HOLDING_{open_position}"

    today_et = market_today()
    is_stale = (today_et - latest_date.normalize()).days > 3

    print(f"Today (US market date) : {today_et.date()}")
    print(f"Data as of              : {latest_date.date()}")
    print(f"Current z-score         : {latest_z:.3f}")
    print(f"Open position           : {open_position or 'none'}")
    print(f">>> SIGNAL: {signal} <<<")
    if is_stale:
        print(f"⚠ WARNING: data is {(today_et - latest_date.normalize()).days} day(s) behind "
              f"today's US market date.")

    new_position = open_position
    if signal in ("LONG_SPREAD", "SHORT_SPREAD"):
        new_position = signal
    elif signal in ("EXIT", "STOP"):
        new_position = None
    save_state(cfg, a, b, beta, new_position,
               entry_date=latest_date.strftime("%Y-%m-%d") if new_position else None,
               entry_zscore=float(latest_z) if new_position else None)

    log_signal({
        "run_timestamp": datetime.now().isoformat(timespec="seconds"),
        "stock_a": a, "stock_b": b, "beta": round(beta, 4),
        "as_of_date": latest_date.strftime("%Y-%m-%d"),
        "zscore": round(float(latest_z), 4),
        "signal": signal,
    }, cfg.log_path)

    if plot:
        bt = backtest_pairs(prices, a, b, beta, zscore, pd.Series(signal, index=[latest_date]))
        # for a quick plot on predict-only, just show price+zscore, no full signal history needed
        plot_pair(prices, pd.DataFrame({
            "date": prices.index, "zscore": zscore, "signal": "HOLD",
        }), a, b, cfg, n_days=plot_days)

    return signal


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pairs trading bot (cointegration + z-score mean reversion)")
    parser.add_argument("--universe", nargs="+",
                         default=["KO", "PEP", "XOM", "CVX", "MSFT", "GOOGL", "AAPL", "META"],
                         help="Candidate tickers to scan for cointegrated pairs")
    parser.add_argument("--pair", nargs=2, default=None, metavar=("STOCK_A", "STOCK_B"),
                         help="Trade this specific pair directly, skip scanning")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--coint-pvalue-max", type=float, default=0.05)
    parser.add_argument("--hedge-lookback", type=int, default=252)
    parser.add_argument("--zscore-window", type=int, default=20)
    parser.add_argument("--entry-z", type=float, default=2.0)
    parser.add_argument("--exit-z", type=float, default=0.5)
    parser.add_argument("--stop-z", type=float, default=3.5)
    parser.add_argument("--synthetic", action="store_true",
                         help="Use synthetic cointegrated data instead of yfinance (no internet needed)")
    parser.add_argument("--plot", action="store_true", default=True)
    parser.add_argument("--no-plot", dest="plot", action="store_false")
    parser.add_argument("--plot-days", type=int, default=180)
    parser.add_argument("--state-path", default="pairs_state.json")
    parser.add_argument("--log-path", default="pairs_signal_log.csv")
    parser.add_argument("--predict-only", action="store_true",
                         help="Skip scanning/backtesting — load saved pair state and report today's signal")
    args, unknown = parser.parse_known_args()

    if args.predict_only:
        predict_only(state_path=args.state_path, log_path=args.log_path,
                     synthetic=args.synthetic, plot=args.plot, plot_days=args.plot_days)
    else:
        cfg = Config(
            universe=args.universe,
            pair=tuple(args.pair) if args.pair else None,
            start=args.start, end=args.end,
            coint_pvalue_max=args.coint_pvalue_max,
            hedge_lookback=args.hedge_lookback,
            zscore_window=args.zscore_window,
            entry_z=args.entry_z, exit_z=args.exit_z, stop_z=args.stop_z,
            state_path=args.state_path, log_path=args.log_path,
        )
        run(cfg, synthetic=args.synthetic, plot=args.plot, plot_days=args.plot_days)
