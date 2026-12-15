"""Retrospective attribution in log basis points. Never an input to dataset.build."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from .dataset import build
from .market import calendar
from .store import instant, number, snapshot


def explain(actual, contributions, x=80, *, epsilon=0.01):
    x = number(x)
    if not 0 <= x <= 100:
        raise ValueError("coverage must be between 0 and 100")
    if abs(actual) < epsilon:
        return {"selected": [], "coverage": None, "residual": actual, "met": None}
    selected = []
    residual = actual
    coverage = 0
    for name, value in sorted(contributions.items(), key=lambda item: -abs(item[1])):
        if coverage >= x:
            break
        selected.append(name)
        residual -= value
        coverage = 100 * (1 - abs(residual) / abs(actual))
    return {
        "selected": selected,
        "coverage": coverage,
        "residual": residual,
        "met": coverage >= x,
    }


def run(db, ticker, session, window, x=80, *, as_of=None):
    if window not in ("gap", "intraday"):
        raise ValueError("window must be gap or intraday")
    now = as_of or datetime.now(UTC)
    cal = calendar()
    bounds = (
        cal.session_close(cal.previous_session(session)),
        cal.session_open(session),
        cal.session_close(session),
    )
    left, right = bounds[:2] if window == "gap" else bounds[1:]
    if instant(now) < instant(right):
        raise ValueError("window incomplete")
    if window == "gap" and instant(now) < instant(cal.session_close(session)):
        # Both labels share availability at session end.
        raise ValueError("daily prices not yet available")
    factors = snapshot(db, "factor", ticker, now)
    target = build(db, [ticker], end=session, as_of=now)
    if target.empty:
        raise ValueError("no market data")
    data = target.set_index("target_session")
    aligned = []
    for day, row in data.iterrows():
        factor = factors.get(day + "/" + window)
        if not factor or pd.isna(row[window]) or day > session:
            continue
        if day == session or (
            factor["available_at"] < instant(left)
            and instant(row.label_available_at) < instant(left)
        ):
            aligned.append({"day": day, "bp": 10000 * row[window], **factor})
    if len(aligned) < 6 or aligned[-1]["day"] != session:
        raise ValueError("need target and five earlier aligned observations")
    frame = pd.DataFrame(aligned)
    train = frame.iloc[:-1]
    cols = ["benchmark_bp", "rate_bp", "volatility_bp"]
    # Retain one representative from each highly collinear group.
    correlation = train[cols].corr().abs()
    keep = []
    grouped = {}
    for name in cols:
        proxy = next((k for k in keep if correlation.at[k, name] >= 0.95), None)
        if proxy:
            grouped[proxy].append(name)
        elif train[name].std() > 0:
            keep.append(name)
            grouped[name] = [name]
    if not keep:
        raise ValueError("no varying factors")
    coefficients = np.linalg.lstsq(train[keep], train.bp, rcond=None)[0]
    contributions = {
        k: float(frame.iloc[-1][k] * v) for k, v in zip(keep, coefficients)
    }
    actual = float(frame.bp.iloc[-1])
    evidence = [
        e
        for e in snapshot(db, "event", ticker, now).values()
        if e["category"] != "coverage"
        and instant(left) < e["occurred_at"] <= instant(right)
    ]
    summary = explain(actual, contributions, x)
    drivers = [
        {
            "ticker": ticker,
            "session": session,
            "window": window,
            "driver": k,
            "contribution_bp": v,
            "selected": k in summary["selected"],
            "model_version": "ols-v1",
            "source_url": aligned[-1]["source_url"],
        }
        for k, v in contributions.items()
    ]
    return dict(
        actual_bp=actual,
        target_pct=x,
        **summary,
        drivers=drivers,
        grouped=grouped,
        full_residual_bp=actual - sum(contributions.values()),
        events=evidence,
        fit_sessions=len(train),
        as_of=instant(now),
    )
