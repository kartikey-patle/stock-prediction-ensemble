"""
Time-Series Momentum Bot
=========================

Classic trend-following ("the trend is your friend"): for each stock in
your universe, independently, look at its own trailing return over a
lookback window. If it's been trending UP, go long. If it's been trending
DOWN, go short (or flat, if you disable shorting). No other stocks needed —
unlike pairs trading, each asset's signal comes purely from its own history.

This is the classic Moskowitz/Ooi/Pedersen "Time Series Momentum" approach:
sign of trailing return decides direction, inverse-volatility scaling
decides position size (so a calm stock and a wild stock contribute similar
RISK, not similar dollar amounts).

⚠️ DISCLAIMER: Educational tool, not financial advice. Momentum strategies
can suffer sharp, fast drawdowns during trend reversals ("momentum
crashes"), especially after sustained rallies. No transaction costs,
borrow fees for shorting, or slippage are modeled in the backtest. Never
trade on this alone — use proper risk management.

Requirements:
    pip install yfinance pandas numpy matplotlib

Usage:
    # Scan a universe, backtest, get today's signal for each ticker
    python momentum_bot.py --tickers AAPL MSFT GOOGL AMZN NVDA TSLA

    # Test offline with synthetic (fake but genuinely trending) data
    python momentum_bot.py --tickers AAPL MSFT GOOGL --synthetic

    # Fast daily check using previously saved positions
    python momentum_bot.py --predict-only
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
    tickers: List[str] = field(default_factory=lambda: ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"])
    start: str = "2016-01-01"
    end: Optional[str] = None

    lookback_days: int = 252         # trailing window for the momentum signal (~12 months)
    vol_window: int = 63             # window for realized volatility used in position sizing (~3 months)
    target_vol: float = 0.15         # annualized volatility target per position (15% is a common default)
    max_leverage: float = 2.0        # cap on |position size| after vol-scaling, e.g. 2.0 = max 2x notional
    entry_band: float = 0.0          # trailing return must exceed +/- this to take a position (0 = any sign counts)
    allow_short: bool = True         # if False, negative momentum just means "flat", not short

    rebalance: str = "monthly"       # "monthly" (classic TSM) or "daily" (more reactive, less standard)
    test_frac: float = 0.3           # fraction of history held out for backtesting

    state_path: str = "momentum_state.json"
    log_path: str = "momentum_signal_log.csv"
    seed: int = 42


# ----------------------------------------------------------------------
# 1. Data loading
# ----------------------------------------------------------------------

def load_real_prices(tickers: List[str], start: str, end: Optional[str]) -> pd.DataFrame:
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

    return pd.DataFrame(closes).dropna()


def load_synthetic_prices(tickers: List[str], seed: int, n_days: int = 2000) -> pd.DataFrame:
    """Generate synthetic prices with slowly regime-switching drift, so
    trends genuinely persist for months at a time (what makes time-series
    momentum work at all) rather than being pure random walk noise.
    NOT real market data — for offline pipeline testing only."""
    rng = np.random.default_rng(seed)
    today = market_today()
    dates = pd.bdate_range(end=today, periods=n_days)
    n_days = len(dates)

    closes = {}
    for i, t in enumerate(tickers):
        base_price = 50 + i * 25
        # Regime-switching drift: every ~150-350 days, pick a new trend
        # direction/strength and hold it — creates genuine multi-month trends.
        drift = np.zeros(n_days)
        day = 0
        while day < n_days:
            regime_len = rng.integers(150, 350)
            regime_drift = rng.normal(0, 0.0009)  # daily drift for this regime
            end_day = min(day + regime_len, n_days)
            drift[day:end_day] = regime_drift
            day = end_day

        noise = rng.normal(0, 0.014, n_days)
        log_ret = drift + noise
        log_price = np.log(base_price) + np.cumsum(log_ret)
        closes[t] = np.exp(log_price)

    return pd.DataFrame(closes, index=dates)


# ----------------------------------------------------------------------
# 2. Momentum signal, volatility sizing, rebalance scheduling
# ----------------------------------------------------------------------

def trailing_return(prices: pd.Series, lookback: int) -> pd.Series:
    """Trailing total return over the lookback window: price_t / price_{t-lookback} - 1."""
    return prices / prices.shift(lookback) - 1


def realized_vol(prices: pd.Series, window: int) -> pd.Series:
    """Annualized realized volatility from daily returns over a rolling window."""
    daily_ret = prices.pct_change(fill_method=None)
    return daily_ret.rolling(window).std() * np.sqrt(252)


def raw_direction(mom: pd.Series, entry_band: float, allow_short: bool) -> pd.Series:
    """+1 / -1 / 0 based on the sign of trailing momentum, with a dead band
    around zero to avoid trading on noise-level trends."""
    direction = pd.Series(0, index=mom.index, dtype=float)
    direction[mom > entry_band] = 1
    if allow_short:
        direction[mom < -entry_band] = -1
    return direction


def rebalance_dates(index: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """Which dates the strategy is allowed to change its position on."""
    if freq == "daily":
        return index
    if freq == "monthly":
        s = pd.Series(index, index=index)
        first_of_month = s.groupby([index.year, index.month]).transform("first")
        return pd.DatetimeIndex(sorted(set(first_of_month)))
    raise ValueError(f"Unknown rebalance frequency: {freq}")


def build_positions(prices: pd.Series, cfg: Config) -> pd.DataFrame:
    """Full signal pipeline for one ticker: momentum -> direction -> vol-scaled
    size -> held constant between rebalance dates."""
    mom = trailing_return(prices, cfg.lookback_days)
    vol = realized_vol(prices, cfg.vol_window)
    direction = raw_direction(mom, cfg.entry_band, cfg.allow_short)

    # Inverse-volatility position sizing: target_vol / realized_vol, capped
    # at max_leverage so a very quiet stock doesn't blow up into huge size.
    vol_scale = (cfg.target_vol / vol).clip(upper=cfg.max_leverage).fillna(0)
    raw_size = direction * vol_scale

    rebal_dates = rebalance_dates(prices.index, cfg.rebalance)
    is_rebal_day = prices.index.isin(rebal_dates)
    # Position only updates on rebalance days; holds flat otherwise (forward-fill)
    position = raw_size.where(is_rebal_day).ffill().fillna(0)

    out = pd.DataFrame({
        "price": prices,
        "trailing_return": mom,
        "realized_vol": vol,
        "direction": direction,
        "position": position,
    })
    return out


# ----------------------------------------------------------------------
# 3. Backtest
# ----------------------------------------------------------------------

def backtest_ticker(df: pd.DataFrame) -> pd.DataFrame:
    """Strategy return = yesterday's position * today's price return.
    No transaction costs, borrow fees, or slippage modeled."""
    daily_ret = df["price"].pct_change(fill_method=None).fillna(0)
    strategy_ret = df["position"].shift(1).fillna(0) * daily_ret
    out = df.copy()
    out["daily_ret"] = daily_ret
    out["strategy_ret"] = strategy_ret
    out["strategy_cum"] = (1 + strategy_ret).cumprod()
    out["buyhold_cum"] = (1 + daily_ret).cumprod()
    return out


def backtest_portfolio(prices: pd.DataFrame, cfg: Config) -> dict:
    """Backtest every ticker independently, then combine into an
    equal-weighted portfolio (each ticker contributes 1/N of the book)."""
    per_ticker = {}
    for t in prices.columns:
        per_ticker[t] = backtest_ticker(build_positions(prices[t], cfg))

    strat_rets = pd.DataFrame({t: per_ticker[t]["strategy_ret"] for t in prices.columns})
    bh_rets = pd.DataFrame({t: per_ticker[t]["daily_ret"] for t in prices.columns})

    portfolio_strat_ret = strat_rets.mean(axis=1)
    portfolio_bh_ret = bh_rets.mean(axis=1)

    portfolio = pd.DataFrame({
        "strategy_ret": portfolio_strat_ret,
        "buyhold_ret": portfolio_bh_ret,
    })
    portfolio["strategy_cum"] = (1 + portfolio["strategy_ret"]).cumprod()
    portfolio["buyhold_cum"] = (1 + portfolio["buyhold_ret"]).cumprod()

    return {"per_ticker": per_ticker, "portfolio": portfolio}


# ----------------------------------------------------------------------
# 4. Signal labels + state persistence
# ----------------------------------------------------------------------

def direction_to_signal(direction: float, prev_direction: Optional[float]) -> str:
    if direction > 0:
        return "BUY" if prev_direction != 1 else "HOLD_LONG"
    if direction < 0:
        return "SELL" if prev_direction != -1 else "HOLD_SHORT"
    if prev_direction in (1, -1):
        return "EXIT"
    return "FLAT"


def save_state(cfg: Config, positions: dict):
    state = {
        "tickers": cfg.tickers,
        "lookback_days": cfg.lookback_days,
        "vol_window": cfg.vol_window,
        "target_vol": cfg.target_vol,
        "max_leverage": cfg.max_leverage,
        "entry_band": cfg.entry_band,
        "allow_short": cfg.allow_short,
        "rebalance": cfg.rebalance,
        "start": cfg.start,
        "positions": positions,  # {ticker: direction (-1/0/1)}
    }
    with open(cfg.state_path, "w") as f:
        json.dump(state, f, indent=2)
    print(f"Saved state -> {cfg.state_path}")


def load_state(state_path: str) -> dict:
    if not os.path.exists(state_path):
        raise FileNotFoundError(
            f"No saved state at '{state_path}'. Run once WITHOUT --predict-only "
            f"first to build the universe and save it."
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
# 5. Chart
# ----------------------------------------------------------------------

def plot_portfolio(portfolio: pd.DataFrame, per_ticker: dict, cfg: Config,
                    n_days: int = 500, save_path: str = "momentum_chart.png"):
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8))

    recent = portfolio.tail(n_days)
    ax1.plot(recent.index, recent["strategy_cum"], label="TS Momentum strategy", color="#2563eb", linewidth=1.6)
    ax1.plot(recent.index, recent["buyhold_cum"], label="Equal-weight buy & hold", color="#9ca3af", linewidth=1.3)
    ax1.set_title(f"Portfolio: {', '.join(cfg.tickers)} — cumulative return ({n_days} sessions)")
    ax1.legend()
    ax1.axhline(1.0, color="#e5e7eb", linewidth=0.8)

    for t, df in per_ticker.items():
        ax2.plot(df.tail(n_days).index, df.tail(n_days)["trailing_return"], label=t, linewidth=1.1)
    ax2.axhline(0, color="#111827", linewidth=0.8)
    ax2.set_title(f"Trailing {cfg.lookback_days}-day return by ticker (the momentum signal)")
    ax2.legend(fontsize=8, ncol=min(len(per_ticker), 4))

    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved -> {save_path}")
    return save_path


# ----------------------------------------------------------------------
# 6. Main pipeline
# ----------------------------------------------------------------------

def run(cfg: Config, synthetic: bool = False, plot: bool = True, plot_days: int = 500):
    print(f"[1/5] Loading prices for {cfg.tickers} (synthetic={synthetic}) ...")
    prices = load_synthetic_prices(cfg.tickers, cfg.seed) if synthetic \
        else load_real_prices(cfg.tickers, cfg.start, cfg.end)
    print(f"      -> {len(prices)} aligned trading days")

    print(f"[2/5] Building momentum signals (lookback={cfg.lookback_days}d, "
          f"rebalance={cfg.rebalance}, vol target={cfg.target_vol:.0%}) ...")
    bt = backtest_portfolio(prices, cfg)
    portfolio, per_ticker = bt["portfolio"], bt["per_ticker"]

    print("[3/5] Backtesting ...")
    n_test = int(len(portfolio) * cfg.test_frac)
    test = portfolio.tail(n_test)
    strat_total = test["strategy_cum"].iloc[-1] / test["strategy_cum"].iloc[0] - 1
    bh_total = test["buyhold_cum"].iloc[-1] / test["buyhold_cum"].iloc[0] - 1
    ann_factor = 252 / n_test
    strat_ann_vol = test["strategy_ret"].std() * np.sqrt(252)
    sharpe = (test["strategy_ret"].mean() * 252) / strat_ann_vol if strat_ann_vol > 0 else float("nan")
    print(f"      -> Backtest window: last {n_test} sessions ({cfg.test_frac:.0%} of history)")
    print(f"      -> Strategy return over that window : {strat_total:+.2%}")
    print(f"      -> Equal-weight buy&hold return      : {bh_total:+.2%}")
    print(f"      -> Strategy annualized vol            : {strat_ann_vol:.2%}")
    print(f"      -> Strategy Sharpe (rf=0)              : {sharpe:.2f}")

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
        is_stale = (today_et - df.index[-1].normalize()).days > 3
        stale_flag = "  ⚠ STALE" if is_stale else ""
        print(f"  {t:6s}  trailing_ret={latest['trailing_return']:+.2%}  "
              f"position={latest['position']:+.2f}  signal={signal}{stale_flag}")
        log_rows.append({
            "run_timestamp": datetime.now().isoformat(timespec="seconds"),
            "ticker": t, "as_of_date": df.index[-1].strftime("%Y-%m-%d"),
            "trailing_return": round(float(latest["trailing_return"]), 4),
            "position_size": round(float(latest["position"]), 4),
            "signal": signal,
        })

    save_state(cfg, positions_state)
    log_signals(log_rows, cfg.log_path)

    print("\n[5/5] Done.")
    if plot:
        plot_portfolio(portfolio, per_ticker, cfg, n_days=plot_days)

    print(f"\nNext time, get today's signals instantly with:")
    print(f"  python {os.path.basename(sys.argv[0])} --predict-only")

    return bt


def predict_only(state_path: str = "momentum_state.json", log_path: str = "momentum_signal_log.csv",
                  synthetic: bool = False, plot: bool = False, plot_days: int = 500):
    """Fast daily path: reload the saved universe + params, fetch fresh
    prices, and report each ticker's current signal without a full backtest."""
    state = load_state(state_path)
    cfg = Config(
        tickers=state["tickers"], lookback_days=state["lookback_days"],
        vol_window=state["vol_window"], target_vol=state["target_vol"],
        max_leverage=state["max_leverage"], entry_band=state["entry_band"],
        allow_short=state["allow_short"], rebalance=state["rebalance"],
        start=state["start"], state_path=state_path, log_path=log_path,
    )
    prev_positions = state.get("positions", {})

    print(f"Loaded saved universe: {cfg.tickers}")
    prices = load_synthetic_prices(cfg.tickers, cfg.seed) if synthetic \
        else load_real_prices(cfg.tickers, cfg.start, cfg.end)

    today_et = market_today()
    new_positions = {}
    log_rows = []
    per_ticker = {}
    for t in cfg.tickers:
        df = build_positions(prices[t], cfg)
        per_ticker[t] = df
        latest = df.iloc[-1]
        direction = float(latest["direction"])
        prev_direction = prev_positions.get(t)
        signal = direction_to_signal(direction, prev_direction)
        new_positions[t] = direction

        is_stale = (today_et - df.index[-1].normalize()).days > 3
        stale_flag = "  ⚠ STALE" if is_stale else ""
        print(f"  {t:6s}  trailing_ret={latest['trailing_return']:+.2%}  "
              f"position={latest['position']:+.2f}  signal={signal}{stale_flag}")
        log_rows.append({
            "run_timestamp": datetime.now().isoformat(timespec="seconds"),
            "ticker": t, "as_of_date": df.index[-1].strftime("%Y-%m-%d"),
            "trailing_return": round(float(latest["trailing_return"]), 4),
            "position_size": round(float(latest["position"]), 4),
            "signal": signal,
        })

    save_state(cfg, new_positions)
    log_signals(log_rows, log_path)

    if plot:
        bt = backtest_portfolio(prices, cfg)
        plot_portfolio(bt["portfolio"], bt["per_ticker"], cfg, n_days=plot_days)

    return new_positions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Time-series momentum (trend-following) bot")
    parser.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"])
    parser.add_argument("--start", default="2016-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--lookback-days", type=int, default=252,
                         help="Trailing window for the momentum signal (default 252 ~ 12 months)")
    parser.add_argument("--vol-window", type=int, default=63,
                         help="Window for realized volatility used in position sizing (default 63 ~ 3 months)")
    parser.add_argument("--target-vol", type=float, default=0.15,
                         help="Annualized volatility target per position (default 0.15 = 15%%)")
    parser.add_argument("--max-leverage", type=float, default=2.0)
    parser.add_argument("--entry-band", type=float, default=0.0,
                         help="Trailing return must exceed +/- this to take a position")
    parser.add_argument("--no-short", dest="allow_short", action="store_false",
                         help="Disable shorting — negative momentum just means flat")
    parser.add_argument("--rebalance", choices=["daily", "monthly"], default="monthly")
    parser.add_argument("--synthetic", action="store_true",
                         help="Use synthetic trending data instead of yfinance (no internet needed)")
    parser.add_argument("--plot", action="store_true", default=True)
    parser.add_argument("--no-plot", dest="plot", action="store_false")
    parser.add_argument("--plot-days", type=int, default=500)
    parser.add_argument("--state-path", default="momentum_state.json")
    parser.add_argument("--log-path", default="momentum_signal_log.csv")
    parser.add_argument("--predict-only", action="store_true",
                         help="Skip the backtest — load saved universe/state and report today's signals")
    args, unknown = parser.parse_known_args()

    if args.predict_only:
        predict_only(state_path=args.state_path, log_path=args.log_path,
                     synthetic=args.synthetic, plot=args.plot, plot_days=args.plot_days)
    else:
        cfg = Config(
            tickers=args.tickers, start=args.start, end=args.end,
            lookback_days=args.lookback_days, vol_window=args.vol_window,
            target_vol=args.target_vol, max_leverage=args.max_leverage,
            entry_band=args.entry_band, allow_short=args.allow_short,
            rebalance=args.rebalance, state_path=args.state_path, log_path=args.log_path,
        )
        run(cfg, synthetic=args.synthetic, plot=args.plot, plot_days=args.plot_days)
