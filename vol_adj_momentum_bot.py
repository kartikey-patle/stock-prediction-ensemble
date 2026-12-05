"""
Volatility-Adjusted Momentum Bot
==================================

Trend-following where the SIGNAL itself is risk-normalized, not just the
position size. Instead of asking "is trailing return positive?" (raw
time-series momentum), this asks "is trailing return positive relative to
how volatile this stock has been?" — a rolling Sharpe-ratio-style score.

Why this matters: a stock up 10% on calm, steady price action is a
stronger, more reliable trend than a stock up 15% by whipsawing wildly.
Raw-return momentum can't tell them apart; volatility-adjusted momentum
does, because it divides return by the volatility that produced it.

This bot uses volatility in TWO places, deliberately:
  1. To build the SIGNAL — return / volatility = risk-adjusted momentum score.
  2. To size the POSITION — inverse-volatility scaling once a signal fires,
     same as the time-series momentum bot (equal risk contribution per name).

It also combines multiple lookback horizons (1/3/6/12 month) into one
composite score, which is standard practice — no single horizon is "right",
and averaging across several reduces the odds of overfitting to one.

⚠️ DISCLAIMER: Educational tool, not financial advice. No transaction
costs, borrow fees for shorting, or slippage are modeled in the backtest.
Never trade on this alone — use proper risk management.

Requirements:
    pip install yfinance pandas numpy matplotlib

Usage:
    python vol_adj_momentum_bot.py --tickers AAPL MSFT GOOGL AMZN NVDA
    python vol_adj_momentum_bot.py --tickers AAPL MSFT GOOGL --synthetic
    python vol_adj_momentum_bot.py --predict-only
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
    tickers: List[str] = field(default_factory=lambda: ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"])
    start: str = "2016-01-01"
    end: Optional[str] = None

    # Multiple momentum horizons (trading days), combined into one composite
    # score — standard practice, avoids over-relying on any single window.
    horizons: List[int] = field(default_factory=lambda: [21, 63, 126, 252])  # ~1/3/6/12 months

    entry_score: float = 0.5         # composite risk-adjusted score needed to OPEN a position
    exit_score: float = 0.15         # |score| below this CLOSES an open position (hysteresis)

    vol_window: int = 63             # window for position-sizing volatility (~3 months)
    target_vol: float = 0.15         # annualized volatility target per position
    max_leverage: float = 2.0

    allow_short: bool = True
    rebalance: str = "monthly"       # "daily" or "monthly"
    test_frac: float = 0.3

    state_path: str = "volmom_state.json"
    log_path: str = "volmom_signal_log.csv"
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
    """Synthetic prices with BOTH regime-switching drift AND regime-switching
    volatility (independently), so a stock can be trending on low vol,
    trending on high vol, flat on low vol, or flat on high vol at different
    times. This is what makes volatility-adjusted momentum meaningfully
    different from raw momentum in the backtest, rather than producing
    identical signals. NOT real market data — for offline testing only."""
    rng = np.random.default_rng(seed)
    today = market_today()
    dates = pd.bdate_range(end=today, periods=n_days)
    n_days = len(dates)

    closes = {}
    for i, t in enumerate(tickers):
        base_price = 40 + i * 20

        # Drift regimes (trend direction/strength)
        drift = np.zeros(n_days)
        day = 0
        while day < n_days:
            regime_len = rng.integers(150, 300)
            regime_drift = rng.normal(0, 0.0008)
            end_day = min(day + regime_len, n_days)
            drift[day:end_day] = regime_drift
            day = end_day

        # Volatility regimes, INDEPENDENT of drift regimes
        vol_level = np.zeros(n_days)
        day = 0
        while day < n_days:
            regime_len = rng.integers(60, 180)
            regime_vol = rng.uniform(0.008, 0.03)  # daily vol between calm and choppy
            end_day = min(day + regime_len, n_days)
            vol_level[day:end_day] = regime_vol
            day = end_day

        noise = rng.normal(0, 1, n_days) * vol_level
        log_price = np.log(base_price) + np.cumsum(drift + noise)
        closes[t] = np.exp(log_price)

    return pd.DataFrame(closes, index=dates)


# ----------------------------------------------------------------------
# 2. Volatility-adjusted momentum score
# ----------------------------------------------------------------------

def risk_adjusted_score(prices: pd.Series, horizon: int) -> pd.Series:
    """Rolling Sharpe-style score over one horizon: mean daily return divided
    by daily return volatility, both measured over the same window. This is
    dimensionless (a 'how many standard deviations of edge' measure), which
    is exactly what lets you fairly combine different horizons and different
    stocks with different volatility levels on one common scale."""
    daily_ret = prices.pct_change(fill_method=None)
    mean_ret = daily_ret.rolling(horizon).mean()
    std_ret = daily_ret.rolling(horizon).std()
    return (mean_ret / std_ret) * np.sqrt(252)  # annualized for interpretability


def composite_score(prices: pd.Series, horizons: List[int]) -> pd.Series:
    """Average the risk-adjusted score across all configured horizons."""
    scores = pd.concat([risk_adjusted_score(prices, h) for h in horizons], axis=1)
    return scores.mean(axis=1)


def realized_vol(prices: pd.Series, window: int) -> pd.Series:
    daily_ret = prices.pct_change(fill_method=None)
    return daily_ret.rolling(window).std() * np.sqrt(252)


def rebalance_dates(index: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    if freq == "daily":
        return index
    if freq == "monthly":
        s = pd.Series(index, index=index)
        first_of_month = s.groupby([index.year, index.month]).transform("first")
        return pd.DatetimeIndex(sorted(set(first_of_month)))
    raise ValueError(f"Unknown rebalance frequency: {freq}")


def stateful_direction(score: pd.Series, cfg: Config) -> pd.Series:
    """Walk the composite score day by day with hysteresis: open a position
    when |score| clears entry_score, hold it until |score| decays back
    below exit_score (or flips sign hard), rather than flip-flopping every
    time the score wobbles near zero."""
    direction = pd.Series(0.0, index=score.index)
    position = 0

    for date, s in score.items():
        if pd.isna(s):
            direction[date] = position
            continue
        if position == 0:
            if s >= cfg.entry_score:
                position = 1
            elif s <= -cfg.entry_score and cfg.allow_short:
                position = -1
        else:
            if position == 1 and s <= cfg.exit_score:
                position = 0 if s > -cfg.entry_score else (-1 if cfg.allow_short else 0)
            elif position == -1 and s >= -cfg.exit_score:
                position = 0 if s < cfg.entry_score else 1
        direction[date] = position

    return direction


def build_positions(prices: pd.Series, cfg: Config) -> pd.DataFrame:
    score = composite_score(prices, cfg.horizons)
    vol = realized_vol(prices, cfg.vol_window)
    direction = stateful_direction(score, cfg)

    vol_scale = (cfg.target_vol / vol).clip(upper=cfg.max_leverage).fillna(0)
    raw_size = direction * vol_scale

    rebal_dates = rebalance_dates(prices.index, cfg.rebalance)
    is_rebal_day = prices.index.isin(rebal_dates)
    position = raw_size.where(is_rebal_day).ffill().fillna(0)

    return pd.DataFrame({
        "price": prices,
        "score": score,
        "realized_vol": vol,
        "direction": direction,
        "position": position,
    })


# ----------------------------------------------------------------------
# 3. Backtest
# ----------------------------------------------------------------------

def backtest_ticker(df: pd.DataFrame) -> pd.DataFrame:
    daily_ret = df["price"].pct_change(fill_method=None).fillna(0)
    strategy_ret = df["position"].shift(1).fillna(0) * daily_ret
    out = df.copy()
    out["daily_ret"] = daily_ret
    out["strategy_ret"] = strategy_ret
    out["strategy_cum"] = (1 + strategy_ret).cumprod()
    out["buyhold_cum"] = (1 + daily_ret).cumprod()
    return out


def backtest_portfolio(prices: pd.DataFrame, cfg: Config) -> dict:
    per_ticker = {t: backtest_ticker(build_positions(prices[t], cfg)) for t in prices.columns}

    strat_rets = pd.DataFrame({t: per_ticker[t]["strategy_ret"] for t in prices.columns})
    bh_rets = pd.DataFrame({t: per_ticker[t]["daily_ret"] for t in prices.columns})

    portfolio = pd.DataFrame({
        "strategy_ret": strat_rets.mean(axis=1),
        "buyhold_ret": bh_rets.mean(axis=1),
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
        "tickers": cfg.tickers, "horizons": cfg.horizons,
        "entry_score": cfg.entry_score, "exit_score": cfg.exit_score,
        "vol_window": cfg.vol_window, "target_vol": cfg.target_vol,
        "max_leverage": cfg.max_leverage, "allow_short": cfg.allow_short,
        "rebalance": cfg.rebalance, "start": cfg.start,
        "positions": positions,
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
                    n_days: int = 500, save_path: str = "volmom_chart.png"):
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8))

    recent = portfolio.tail(n_days)
    ax1.plot(recent.index, recent["strategy_cum"], label="Volatility-adjusted momentum", color="#2563eb", linewidth=1.6)
    ax1.plot(recent.index, recent["buyhold_cum"], label="Equal-weight buy & hold", color="#9ca3af", linewidth=1.3)
    ax1.axhline(1.0, color="#e5e7eb", linewidth=0.8)
    ax1.set_title(f"Portfolio: {', '.join(cfg.tickers)} — cumulative return ({n_days} sessions)")
    ax1.legend()

    for t, df in per_ticker.items():
        ax2.plot(df.tail(n_days).index, df.tail(n_days)["score"], label=t, linewidth=1.1)
    ax2.axhline(cfg.entry_score, color="#e74c3c", linestyle="--", linewidth=0.8)
    ax2.axhline(-cfg.entry_score, color="#e74c3c", linestyle="--", linewidth=0.8)
    ax2.axhline(0, color="#111827", linewidth=0.6)
    ax2.set_title("Composite risk-adjusted momentum score by ticker")
    ax2.legend(fontsize=8, ncol=min(len(per_ticker), 5))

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

    print(f"[2/5] Building volatility-adjusted momentum signals "
          f"(horizons={cfg.horizons}d, entry={cfg.entry_score}, exit={cfg.exit_score}, "
          f"rebalance={cfg.rebalance}) ...")
    bt = backtest_portfolio(prices, cfg)
    portfolio, per_ticker = bt["portfolio"], bt["per_ticker"]

    print("[3/5] Backtesting ...")
    n_test = int(len(portfolio) * cfg.test_frac)
    test = portfolio.tail(n_test)
    strat_total = test["strategy_cum"].iloc[-1] / test["strategy_cum"].iloc[0] - 1
    bh_total = test["buyhold_cum"].iloc[-1] / test["buyhold_cum"].iloc[0] - 1
    ann_vol = test["strategy_ret"].std() * np.sqrt(252)
    sharpe = (test["strategy_ret"].mean() * 252) / ann_vol if ann_vol > 0 else float("nan")
    print(f"      -> Backtest window: last {n_test} sessions ({cfg.test_frac:.0%} of history)")
    print(f"      -> Strategy return over that window : {strat_total:+.2%}")
    print(f"      -> Equal-weight buy&hold return      : {bh_total:+.2%}")
    print(f"      -> Strategy annualized vol            : {ann_vol:.2%}")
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

        expected_next = df.index[-1] + pd.tseries.offsets.BDay(1)
        is_stale = expected_next.normalize() < today_et.normalize()
        stale_flag = "  ⚠ STALE" if is_stale else ""
        print(f"  {t:6s}  score={latest['score']:+.2f}  position={latest['position']:+.2f}  "
              f"signal={signal}{stale_flag}")
        log_rows.append({
            "run_timestamp": datetime.now().isoformat(timespec="seconds"),
            "ticker": t, "as_of_date": df.index[-1].strftime("%Y-%m-%d"),
            "score": round(float(latest["score"]), 4),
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


def predict_only(state_path: str = "volmom_state.json", log_path: str = "volmom_signal_log.csv",
                  synthetic: bool = False, plot: bool = False, plot_days: int = 500):
    state = load_state(state_path)
    cfg = Config(
        tickers=state["tickers"], horizons=state["horizons"],
        entry_score=state["entry_score"], exit_score=state["exit_score"],
        vol_window=state["vol_window"], target_vol=state["target_vol"],
        max_leverage=state["max_leverage"], allow_short=state["allow_short"],
        rebalance=state["rebalance"], start=state["start"],
        state_path=state_path, log_path=log_path,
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

        expected_next = df.index[-1] + pd.tseries.offsets.BDay(1)
        is_stale = expected_next.normalize() < today_et.normalize()
        stale_flag = "  ⚠ STALE" if is_stale else ""
        print(f"  {t:6s}  score={latest['score']:+.2f}  position={latest['position']:+.2f}  "
              f"signal={signal}{stale_flag}")
        log_rows.append({
            "run_timestamp": datetime.now().isoformat(timespec="seconds"),
            "ticker": t, "as_of_date": df.index[-1].strftime("%Y-%m-%d"),
            "score": round(float(latest["score"]), 4),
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
    parser = argparse.ArgumentParser(description="Volatility-adjusted momentum bot")
    parser.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"])
    parser.add_argument("--start", default="2016-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--horizons", nargs="+", type=int, default=[21, 63, 126, 252],
                         help="Momentum lookback horizons in trading days, combined into one composite score")
    parser.add_argument("--entry-score", type=float, default=0.5,
                         help="Composite risk-adjusted score needed to open a position")
    parser.add_argument("--exit-score", type=float, default=0.15,
                         help="|score| below this closes an open position")
    parser.add_argument("--vol-window", type=int, default=63)
    parser.add_argument("--target-vol", type=float, default=0.15)
    parser.add_argument("--max-leverage", type=float, default=2.0)
    parser.add_argument("--no-short", dest="allow_short", action="store_false")
    parser.add_argument("--rebalance", choices=["daily", "monthly"], default="monthly")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--plot", action="store_true", default=True)
    parser.add_argument("--no-plot", dest="plot", action="store_false")
    parser.add_argument("--plot-days", type=int, default=500)
    parser.add_argument("--state-path", default="volmom_state.json")
    parser.add_argument("--log-path", default="volmom_signal_log.csv")
    parser.add_argument("--predict-only", action="store_true")
    args, unknown = parser.parse_known_args()

    if args.predict_only:
        predict_only(state_path=args.state_path, log_path=args.log_path,
                     synthetic=args.synthetic, plot=args.plot, plot_days=args.plot_days)
    else:
        cfg = Config(
            tickers=args.tickers, start=args.start, end=args.end,
            horizons=args.horizons, entry_score=args.entry_score, exit_score=args.exit_score,
            vol_window=args.vol_window, target_vol=args.target_vol, max_leverage=args.max_leverage,
            allow_short=args.allow_short, rebalance=args.rebalance,
            state_path=args.state_path, log_path=args.log_path,
        )
        run(cfg, synthetic=args.synthetic, plot=args.plot, plot_days=args.plot_days)
