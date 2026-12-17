"""Shared one-session decision rule and long-only validation simulator."""

from dataclasses import dataclass
from functools import lru_cache
from math import floor, isfinite

import exchange_calendars as xc
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Policy:
    per_fund: float = 0.20
    combined: float = 0.35
    downside: float = 0.05
    loss_stop: float = 0.03
    margin_bps: float = 5
    fee_bps: float = 1
    spread_bps: float = 2
    slip_bps: float = 2
    opening_buffer: float = 0.10

    def __post_init__(self):
        if not all(isfinite(x) and x >= 0 for x in vars(self).values()):
            raise ValueError("invalid policy")
        if not (
            0 < self.per_fund <= self.combined <= 1
            and 0 < self.loss_stop <= 1
            and self.downside <= 1
            and self.cost < 1
        ):
            raise ValueError("unsafe policy")

    @property
    def cost(self):
        return (self.fee_bps + self.spread_bps + self.slip_bps) / 10000


DEFAULT_POLICY = Policy()


@lru_cache(maxsize=20)
def calendar(year):
    return xc.get_calendar("XNYS", start=f"{year - 2}-01-01", end=f"{year + 1}-12-31")


@lru_cache(maxsize=50000)
def times(day):
    cal = calendar(int(day[:4]))
    prev = cal.previous_session(day)
    cutoff = pd.Timestamp(str(prev.date()) + " 18:00", tz="America/New_York")
    return cutoff, cal.session_open(day), cal.session_close(day)


def decision(row, policy, day, now):
    cutoff, opening, _ = times(day)
    now = pd.Timestamp(now)
    if (
        row["target_session"] != day
        or int(row["horizon"]) != 1
        or pd.Timestamp(row["cutoff"]) != cutoff
        or str(row["session"]) != cutoff.date().isoformat()
        or not cutoff <= now < opening - pd.Timedelta(minutes=2)
    ):
        return False
    edge, tail = float(row["expected_return"]), float(row["p10_return"])
    return (
        isfinite(edge)
        and isfinite(tail)
        and -policy.downside <= tail
        and edge > 2 * policy.cost + policy.margin_bps / 10000
    )


def size(reference, cash, equity, gross, fund, policy, *, stress=1):
    """Use an opening limit, so the execution price cannot breach the size cap."""
    if (
        stress not in (1, 2)
        or not all(
            isfinite(x) and x >= 0 for x in (reference, cash, equity, gross, fund)
        )
        or not reference
    ):
        raise ValueError("invalid sizing inputs")
    limit = floor(reference * (1 + policy.opening_buffer) * 100) / 100
    room = min(
        cash / (1 + policy.cost * stress),
        equity * policy.combined - gross,
        equity * policy.per_fund - fund,
    )
    return max(0, floor(room / limit)) if limit else 0, limit


def backtest(rows, policy=DEFAULT_POLICY, initial=100000.0, stress=1):
    """One matched panel, one model. fill_buy/fill_sell simulate auction fractions."""
    if stress not in (1, 2) or initial <= 0 or not isfinite(initial):
        raise ValueError("invalid stress or capital")
    data = pd.DataFrame(rows).sort_values(["target_session", "ticker"])
    if (
        data.empty
        or not data.horizon.eq(1).all()
        or data.duplicated(["target_session", "ticker"]).any()
    ):
        raise ValueError("need one forecast per symbol and session at h=1")
    groups = list(data.groupby("target_session", sort=True))
    symbols = set(data.ticker)
    cal = calendar(int(groups[0][0][:4]))
    if len(groups) > 1:
        cal = xc.get_calendar(
            "XNYS",
            start=str(int(groups[0][0][:4]) - 1) + "-01-01",
            end=str(int(groups[-1][0][:4]) + 1) + "-12-31",
        )
    if len(cal.sessions_in_range(groups[0][0], groups[-1][0])) != len(groups):
        raise ValueError("missing trading sessions")
    days = []
    for day, panel in groups:
        if set(panel.ticker) != symbols:
            raise ValueError("unmatched panel")
        records = panel.to_dict("records")
        for r in records:
            for key in ("target_open", "target_close", "prior_close", "target_split"):
                if not isfinite(r[key]) or r[key] <= 0:
                    raise ValueError(key)
            if not isfinite(r["target_distribution"]) or r["target_distribution"] < 0:
                raise ValueError("distribution")
            if not all(0 <= r.get(k, 1) <= 1 for k in ("fill_buy", "fill_sell")):
                raise ValueError("invalid fill")
        days.append((day, records))
    ledger = []
    cost = policy.cost * stress
    for rule in ("cash", "hold", "intraday", "forecast"):
        cash = equity = initial
        halted = False
        qty = dict.fromkeys(symbols, 0.0)
        for index, (day, records) in enumerate(days):
            start = equity
            turnover = fees = dividends = trades = missed = reserved = 0
            for r in records:
                t = r["ticker"]
                qty[t] *= r["target_split"]
                dividends += qty[t] * r["target_distribution"]
            # No fresh entries with unresolved overnight exposure. Size all orders
            # before looking at any opening fill. Reserve full limit notional.
            orders = {}
            if not halted and not any(qty.values()):
                for r in records:
                    if (
                        rule == "intraday"
                        or (rule == "hold" and index == 0)
                        or (
                            rule == "forecast"
                            and decision(
                                r, policy, day, times(day)[1] - pd.Timedelta(minutes=10)
                            )
                        )
                    ):
                        count, limit = size(
                            r["prior_close"],
                            max(0, cash - reserved * (1 + cost)),
                            equity,
                            reserved,
                            0,
                            policy,
                            stress=stress,
                        )
                        orders[r["ticker"]] = (count, limit)
                        reserved += count * limit
            for r in records:
                t = r["ticker"]
                count, limit = orders.get(t, (0, 0))
                count, limit = (
                    floor(count * r["target_split"]),
                    limit / r["target_split"],
                )
                buy = (
                    floor(count * r.get("fill_buy", 1))
                    if r["target_open"] <= limit
                    else 0
                )
                missed += int(buy < count)
                qty[t] += buy
                sell = 0.0
                if rule != "hold" or index == len(days) - 1:
                    sell = qty[t] * r.get("fill_sell", 1)
                    missed += int(sell < qty[t])
                qty[t] -= sell
                debit, credit = buy * r["target_open"], sell * r["target_close"]
                turnover += debit + credit
                fees += (debit + credit) * cost
                trades += int(buy > 0) + int(sell > 0)
                cash += credit - debit
            cash += dividends - fees
            gross = sum(qty[r["ticker"]] * r["target_close"] for r in records)
            equity = cash + gross
            if rule == "forecast" and equity <= start * (1 - policy.loss_stop):
                halted = True
            ledger.append(
                {
                    "rule": rule,
                    "session": day,
                    "stress": stress,
                    "equity": equity,
                    "cash": cash,
                    "gross": gross,
                    "dividends": dividends,
                    "costs": fees,
                    "trades": trades,
                    "missed": missed,
                    "turnover": turnover / start,
                    "reserved": reserved / start,
                    "daily_return": equity / start - 1,
                }
            )
    return pd.DataFrame(ledger)


def performance(ledger):
    summary = []
    for (stress, rule), d in ledger.groupby(["stress", "rule"]):
        r = d.daily_return
        wealth = (1 + r).cumprod()
        sigma = r.std()
        summary.append(
            {
                "rule": rule,
                "stress": stress,
                "net": wealth.iloc[-1] - 1,
                "drawdown": (wealth / wealth.cummax().clip(lower=1) - 1).min(),
                "sharpe": np.sqrt(252) * r.mean() / sigma if sigma > 0 else None,
                "turnover": d.turnover.sum(),
                "trades": d.trades.sum(),
                "missed": d.missed.sum(),
                "peak_reserved": d.reserved.max(),
                "peak_close_exposure": (d.gross / d.equity).max(),
                "final_exposure": d.gross.iloc[-1],
            }
        )
    return pd.DataFrame(summary)
