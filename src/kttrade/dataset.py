"""Only names in px_, nav_ and event_ are eligible predictors."""

import hashlib
import json
import math
from datetime import UTC, datetime
from statistics import pstdev

import pandas as pd

from .events import features
from .market import calendar, cutoff, sessions
from .store import history, instant


def _updates(db, kind, ticker):
    for row in history(db, kind, ticker):
        yield row["available"], row["key"], json.loads(row["payload"])


def _stream(db, kind, ticker):
    seq = iter(_updates(db, kind, ticker))
    head = next(seq, None)
    values = {}

    def advance(at):
        nonlocal head
        if kind == "event":
            values.clear()  # Only newly released events can enter this window.
        while head and head[0] <= at:
            if kind == "event":
                head[2]["available_at"] = head[0]
            values[head[1]] = head[2]
            head = next(seq, None)
        return values

    return advance


def _predictors(days, i, known, nav, events):
    """At most 20 close-to-close returns. Never bridge a missing observation."""
    day = days[i]
    if day not in known:
        return None
    returns = []
    for k in range(i, max(i - 20, 0), -1):
        a, b = known.get(days[k - 1]), known.get(days[k])
        if not a or not b:
            break
        returns.append(math.log(b["close"] * b["split"] / a["close"]))
    latest = max((key for key in nav if key <= day), default=None)
    values = {
        "px_return": returns[0] if returns else math.nan,
        "px_volume": known[day]["volume"],
        "px_volatility": pstdev(returns) if len(returns) == 20 else math.nan,
        "nav_return": nav[latest]["NAV Change (%)"] / 100 if latest else math.nan,
    }
    values.update(
        features(events.values(), instant(cutoff(days[i - 1])), instant(cutoff(day)))
    )
    return values


def build(
    db, tickers=("TQQQ", "UPRO"), horizons=(1,), *, start=None, end=None, as_of=None
):
    """Build features from point-in-time history and first-published outcomes.

    Pending outcomes have null labels. The prior close in target units, target actions
    and all realized prices are outcomes, never model inputs.
    """
    horizons = sorted(set(horizons))
    if not horizons or not all(type(h) is int and h > 0 for h in horizons):
        raise ValueError("expected positive trading horizons")
    at = instant(as_of or datetime.now(UTC))
    rows = []
    for ticker in dict.fromkeys(tickers):
        # History is ordered by availability. Later revisions must not shift the
        # training cutoff of earlier observations, even when only volume changed.
        labels = {}
        for ts, key, payload in _updates(db, "bar", ticker):
            if ts > at:
                break
            labels.setdefault(key, (ts, payload))
        if not labels:
            continue
        known = _stream(db, "bar", ticker)
        nav = _stream(db, "nav", ticker)
        events = _stream(db, "event", ticker)
        grid = calendar()
        days = sessions(
            grid.previous_session(min(labels)),
            grid.session_offset(max(labels), max(horizons)),
        )
        for i, day in enumerate(days):
            if not i or (start and day < start):
                continue
            stamp = instant(cutoff(day))
            if (end and day > end) or stamp > at or i >= len(days) - max(horizons):
                break
            bars = known(stamp)
            predictors = _predictors(days, i, bars, nav(stamp), events(stamp))
            if not predictors:
                continue
            raw = bars[day]["close"]
            for h in horizons:
                target = days[i + h]
                row = dict(
                    ticker=ticker,
                    session=day,
                    cutoff=cutoff(day),
                    target_session=target,
                    horizon=h,
                    raw_prior_close=raw,
                    **predictors,
                )
                path = [labels.get(d) for d in days[i + 1 : i + h + 1]]
                if all(path):
                    adjusted = raw / math.prod(p[1]["split"] for p in path)
                    price = path[-1][1]
                    row.update(
                        prior_close=adjusted,
                        target_open=price["open"],
                        target_close=price["close"],
                        target_split=price["split"],
                        target_distribution=price["distribution"],
                        label_available_at=datetime.fromisoformat(
                            max(p[0] for p in path)
                        ),
                        gap=math.log(price["open"] / adjusted),
                        intraday=math.log(price["close"] / price["open"]),
                    )
                else:
                    row.update(
                        prior_close=raw,
                        label_available_at=pd.NaT,
                        **{
                            k: math.nan
                            for k in (
                                "gap",
                                "intraday",
                                "target_open",
                                "target_close",
                                "target_split",
                                "target_distribution",
                            )
                        },
                    )
                rows.append(row)
    result = pd.DataFrame(rows)
    if rows:
        result["label_available_at"] = pd.to_datetime(
            result["label_available_at"], utc=True
        )
    return result


def export(frame, path):
    """CSV plus companion manifest. The hash identifies the exact exported observations."""
    from pathlib import Path

    path = Path(path)
    frame.to_csv(path, index=False)
    manifest = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "cutoff": "18:00 America/New_York",
        "feature_dictionary": "DATA.md",
        "features": [c for c in frame if c.startswith(("px_", "nav_", "event_"))],
        "rows": len(frame),
        "missing_outcomes": int(frame["gap"].isna().sum()) if len(frame) else 0,
    }
    path.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    return manifest
