"""
Voting Ensemble over the 8 bots
================================
Put this file in the SAME folder as the 8 bot files, then run:

    python voting_ensemble_bots.py --target AAPL --context MSFT GOOGL SPY

It imports each bot, asks it for tomorrow's call on the target stock, turns every
answer into a vote (+1 BUY / 0 HOLD / -1 SELL) plus a probability of "up", and combines them:

  * Equal-weight hard vote   : classic majority-style voting classifier
  * Validated-weight vote    : each bot weighted by how far its out-of-sample
                               directional hit-rate beats 50% (no edge -> weight 0)
  * Soft vote                : weighted average of P(up)

A bot that fails (e.g. tensorflow not installed) is excluded and reported, never faked.

Requirements: whatever the bots themselves need (yfinance, tensorflow, xgboost, statsmodels, ...).
Educational tool, not financial advice.
"""
import argparse
import contextlib
import importlib
import io
import json
import os
import sys
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import List, Optional

import numpy as np
import pandas as pd

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:               # running inside a notebook (Colab/Jupyter): no __file__
    _HERE = os.getcwd()
for _p in (_HERE, os.getcwd()):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SIDE = {"BUY": 1, "HOLD": 0, "SELL": -1}
LABEL = {1: "BUY", 0: "HOLD", -1: "SELL"}
RULE_CONF = 0.10        # rule bots have no probability: +1 -> 0.60, -1 -> 0.40
MIN_OBS = 30            # min decisions needed before a hit-rate earns any weight
ETF_NOT_PAIRABLE = {"SPY", "QQQ", "IWM", "DIA", "VOO"}


@dataclass
class Vote:
    name: str
    vote: int = 0
    prob_up: float = 0.5
    hit_rate: Optional[float] = None
    n_obs: int = 0
    detail: str = ""
    ok: bool = True
    error: str = ""

    @property
    def edge(self) -> float:
        """Edge over 50%, but only if it is statistically distinguishable from luck (~95% one-sided)."""
        if self.hit_rate is None or self.n_obs < MIN_OBS:
            return 0.0
        edge = self.hit_rate - 0.5
        return edge if edge > 1.64 * 0.5 / np.sqrt(self.n_obs) else 0.0


# ------------------------------------------------------------------ helpers
def quiet(verbose):
    return contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())


def hit_rate_direction(direction: pd.Series, close: pd.Series, test_frac=0.3):
    """Out-of-sample directional accuracy: does direction[t] match sign of return t -> t+1?"""
    nxt = close.pct_change(fill_method=None).shift(-1)
    d = pd.DataFrame({"d": np.sign(direction), "r": np.sign(nxt)}).dropna()
    d = d.tail(int(len(d) * test_frac))
    d = d[(d.d != 0) & (d.r != 0)]
    return (float((d.d == d.r).mean()) if len(d) else None), int(len(d))


def hit_rate_backtest(bt: pd.DataFrame):
    """ML bots: accuracy of BUY/SELL calls on their held-out test period."""
    b = bt[bt["signal"].isin(["BUY", "SELL"])]
    if b.empty:
        return None, 0
    return float(((b["signal"] == "BUY") == (b["actual_up"] == 1)).mean()), len(b)


def ml_vote(name, live, bt) -> Vote:
    hr, n = hit_rate_backtest(bt)
    stale = " [STALE DATA]" if live.get("is_stale") else ""
    return Vote(name, SIDE[live["signal"]], float(live["prob_up"]), hr, n,
                f"as_of {live['as_of_date'].date()}{stale}")


def rule_vote(name, direction, close, detail) -> Vote:
    hr, n = hit_rate_direction(direction, close)
    d = int(np.sign(direction.iloc[-1]))
    return Vote(name, d, 0.5 + RULE_CONF * d, hr, n, detail)


# --------------------------------------------------------------------- bots
def bot_lstm(a):
    m = importlib.import_module("stock_lstm_bot")
    cfg = m.Config(target=a.target, context=a.context, start=a.start)
    with quiet(a.verbose):
        r = m.run(cfg, synthetic=a.synthetic, plot=False, save_dir=f"{a.out_dir}/saved_lstm")
    return ml_vote("LSTM", r[4], r[3])


def bot_rf(a):
    m = importlib.import_module("rf_alpha_bot")
    cfg = m.Config(target=a.target, context=a.context, start=a.start,
                   model_dir=f"{a.out_dir}/saved_rf", log_path=f"{a.out_dir}/rf_log.csv")
    with quiet(a.verbose):
        r = m.run(cfg, synthetic=a.synthetic, plot=False)
    return ml_vote("Random Forest", r[3], r[2])


def bot_xgb(a):
    m = importlib.import_module("xgboost_alpha_bot")
    cfg = m.Config(target=a.target, context=a.context, start=a.start,
                   model_dir=f"{a.out_dir}/saved_xgb", log_path=f"{a.out_dir}/xgb_log.csv")
    with quiet(a.verbose):
        r = m.run(cfg, synthetic=a.synthetic, plot=False)
    return ml_vote("XGBoost", r[3], r[2])


def bot_transformer(a):
    m = importlib.import_module("transformer_alpha_bot")
    cfg = m.Config(target=a.target, context=a.context, start=a.start,
                   model_dir=f"{a.out_dir}/saved_transformer", log_path=f"{a.out_dir}/transformer_log.csv")
    with quiet(a.verbose):
        r = m.run(cfg, synthetic=a.synthetic, plot=False)
    return ml_vote("Transformer", r[4], r[3])


def bot_momentum(a, ohlcv):
    m = importlib.import_module("momentum_bot")
    close = ohlcv[a.target]["Close"]
    df = m.build_positions(close, m.Config(tickers=[a.target]))
    last = df.iloc[-1]
    return rule_vote("TS Momentum", df["direction"], close,
                     f"12m trailing return {last['trailing_return']:+.1%}")


def bot_volmom(a, ohlcv):
    m = importlib.import_module("vol_adj_momentum_bot")
    close = ohlcv[a.target]["Close"]
    df = m.build_positions(close, m.Config(tickers=[a.target]))
    return rule_vote("Vol-Adj Momentum", df["direction"], close,
                     f"composite risk-adj score {df.iloc[-1]['score']:+.2f}")


def bot_flow(a, ohlcv):
    m = importlib.import_module("trade_flow_bot")
    df = m.build_ticker_frame(ohlcv[a.target], m.Config(tickers=[a.target]))
    return rule_vote("Trade Flow", df["direction"], df["close"],
                     f"Chaikin Money Flow {df.iloc[-1]['cmf']:+.3f}")


def bot_pairs(a, ohlcv):
    m = importlib.import_module("pairs_trading_bot")
    cfg = m.Config()
    partners = [c for c in a.context if c not in ETF_NOT_PAIRABLE and c != a.target]
    prices = pd.DataFrame({t: ohlcv[t]["Close"] for t in [a.target] + partners}).dropna()
    scan = m.scan_cointegrated_pairs(prices, cfg.coint_pvalue_max)
    scan = scan[scan["cointegrated"] & ((scan.stock_a == a.target) | (scan.stock_b == a.target))]
    if scan.empty:
        return Vote("Pairs Trading", 0, 0.5, None, 0, "abstains: no cointegrated partner for target")
    best = scan.iloc[0]
    sa, sb = best["stock_a"], best["stock_b"]
    beta = m.compute_hedge_ratio(prices, sa, sb, cfg.hedge_lookback)
    z = m.compute_zscore(m.compute_spread(prices, sa, sb, beta), cfg.zscore_window)
    # z high -> A rich: short A / long B.   Translate into a view on the TARGET only.
    tv = pd.Series(np.where(z >= cfg.entry_z, -1, np.where(z <= -cfg.entry_z, 1, 0)), index=z.index)
    if a.target == sb:
        tv = -tv
    return rule_vote("Pairs Trading", tv, prices[a.target],
                     f"pair {sa}/{sb} p={best['pvalue']:.3f}, z={z.iloc[-1]:+.2f}")


# ----------------------------------------------------------------- ensemble
def combine(votes: List[Vote], consensus=0.25):
    act = [v for v in votes if v.ok]
    if not act:
        return None
    w = np.array([v.edge for v in act])
    no_edge = w.sum() == 0
    if no_edge:
        w = np.ones(len(act))
    w = w / w.sum()
    vv = np.array([v.vote for v in act])
    pp = np.array([v.prob_up for v in act])

    def label(x):
        return 1 if x >= consensus else (-1 if x <= -consensus else 0)

    eq_net, w_net = vv.mean(), float(w @ vv)
    return {
        "n_voting": len(act),
        "equal_weight": {"net": round(float(eq_net), 3), "signal": LABEL[label(eq_net)],
                         "buy": int((vv > 0).sum()), "hold": int((vv == 0).sum()), "sell": int((vv < 0).sum())},
        "validated_weight": {"net": round(w_net, 3), "signal": LABEL[label(w_net)],
                             "weights": {v.name: round(float(x), 3) for v, x in zip(act, w)},
                             "note": "no bot showed statistically significant out-of-sample edge; weights fell back to equal" if no_edge else ""},
        "soft_prob_up": round(float(w @ pp), 3),
        "agree": label(eq_net) == label(w_net),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="Voting ensemble over the 8 trading bots")
    p.add_argument("--target", default="AAPL")
    p.add_argument("--context", nargs="+", default=["MSFT", "GOOGL", "SPY"])
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--synthetic", action="store_true", help="fake data, pipeline test only")
    p.add_argument("--skip", nargs="*", default=[], help="bots to skip: lstm pairs momentum volmom flow rf xgb transformer")
    p.add_argument("--consensus", type=float, default=0.25, help="|net vote| needed for BUY/SELL")
    p.add_argument("--out-dir", default="ensemble_out")
    p.add_argument("--verbose", action="store_true")
    a, _ = p.parse_known_args(argv)   # ignores notebook kernel args
    os.makedirs(a.out_dir, exist_ok=True)

    print(f"Loading shared OHLCV for rule-based bots ({'synthetic' if a.synthetic else 'yfinance'}) ...")
    rf = importlib.import_module("rf_alpha_bot")
    cfg = rf.Config(target=a.target, context=a.context, start=a.start)
    with quiet(a.verbose):
        ohlcv = rf.load_synthetic_data(cfg) if a.synthetic else rf.load_real_data(cfg)

    jobs = [("lstm", bot_lstm, False), ("pairs", bot_pairs, True), ("momentum", bot_momentum, True),
            ("volmom", bot_volmom, True), ("flow", bot_flow, True), ("rf", bot_rf, False),
            ("xgb", bot_xgb, False), ("transformer", bot_transformer, False)]
    names = {"lstm": "LSTM", "pairs": "Pairs Trading", "momentum": "TS Momentum", "volmom": "Vol-Adj Momentum",
             "flow": "Trade Flow", "rf": "Random Forest", "xgb": "XGBoost", "transformer": "Transformer"}
    votes = []
    for key, fn, needs_data in jobs:
        if key in a.skip:
            continue
        print(f"  running {key} ...")
        try:
            votes.append(fn(a, ohlcv) if needs_data else fn(a))
        except Exception as e:
            votes.append(Vote(names[key], ok=False, error=f"{type(e).__name__}: {str(e)[:90]}"))

    print(f"\n=== {a.target}: next-session call, {datetime.now():%Y-%m-%d %H:%M} ===")
    print(f"{'Bot':18s}{'Vote':6s}{'P(up)':7s}{'Hit-rate (n)':15s}Detail")
    for v in votes:
        if not v.ok:
            print(f"{v.name:18s}{'--':6s}{'--':7s}{'--':15s}EXCLUDED: {v.error}")
            continue
        hr = f"{v.hit_rate:.1%} ({v.n_obs})" if v.hit_rate is not None else "n/a"
        print(f"{v.name:18s}{LABEL[v.vote]:6s}{v.prob_up:<7.3f}{hr:15s}{v.detail}")

    res = combine(votes, a.consensus)
    if res is None:
        print("\nNo bot produced a vote.")
        return
    eq, vw = res["equal_weight"], res["validated_weight"]
    print(f"\nBots voting: {res['n_voting']}/{len(votes)}")
    print(f"Equal-weight vote : {eq['signal']:4s} (BUY {eq['buy']} / HOLD {eq['hold']} / SELL {eq['sell']}, net {eq['net']:+.2f})")
    print(f"Validated-weight  : {vw['signal']:4s} (net {vw['net']:+.2f}) {vw['note']}")
    print(f"Soft vote P(up)   : {res['soft_prob_up']:.3f}")
    print(f">>> FINAL: {vw['signal']} <<<  ({'both methods agree' if res['agree'] else 'methods DISAGREE - low conviction'})")

    with open(f"{a.out_dir}/ensemble_latest.json", "w") as f:
        json.dump({"target": a.target, "synthetic": a.synthetic, "time": datetime.now().isoformat(timespec="seconds"),
                   "votes": [asdict(v) for v in votes], "result": res}, f, indent=2, default=str)
    print(f"\nSaved -> {a.out_dir}/ensemble_latest.json")


if __name__ == "__main__":
    main()
