"""Calendar, paginated provider interface, and transactional refresh of OHLCV."""

import csv
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from zoneinfo import ZoneInfo

import exchange_calendars

from .store import instant, merge, number, snapshot

NY = ZoneInfo("America/New_York")


@cache
def calendar():
    return exchange_calendars.get_calendar("XNYS", start="2005-01-01", end="2035-12-31")


def sessions(start, end):
    return calendar().sessions_in_range(start, end).strftime("%Y-%m-%d").tolist()


def cutoff(day):
    return datetime.fromisoformat(day + "T18:00:00").replace(tzinfo=NY).astimezone(UTC)


class CSVProvider:
    """A snapshot exported by a feed. Network adapters implement the same page method."""

    def __init__(self, path, page_size=1000):
        self.source = Path(path).name
        with Path(path).open(encoding="utf-8-sig", newline="") as f:
            self.rows = list(csv.DictReader(f))
        self.size = page_size

    def page(self, ticker, start, end, token):
        rows = [
            r
            for r in self.rows
            if r["ticker"] == ticker and start <= r["session"] <= end
        ]
        offset = token or 0
        stop = offset + self.size
        return rows[offset:stop], stop if stop < len(rows) else None


def bar(row):
    values = {k: number(row[k]) for k in ("open", "high", "low", "close", "volume")}
    values["split"] = number(row.get("split") or 1)
    values["distribution"] = number(row.get("distribution") or 0)
    values["basis"] = row.get("basis") or "raw"
    if values["basis"] not in ("raw", "split_adjusted"):
        raise ValueError("unknown basis")
    if (
        min(values["low"], values["split"]) <= 0
        or values["volume"] < 0
        or values["distribution"] < 0
    ):
        raise ValueError("invalid price, action or volume")
    if not all(values["low"] <= values[k] <= values["high"] for k in ("open", "close")):
        raise ValueError("inconsistent OHLC")
    if values["basis"] == "split_adjusted" and values["split"] != 1:
        raise ValueError("do not apply splits twice")
    available = instant(row["available_at"])
    if available < instant(calendar().session_close(row["session"])):
        raise ValueError("bar available before close")
    return row["ticker"], row["session"], available, values


def refresh(db, provider, ticker, start, end, *, overlap=5, full=False, retrieved=None):
    if overlap < 1:
        raise ValueError("overlap must be positive")
    now = retrieved or datetime.now(UTC)
    expected = sessions(start, end)
    if not expected or instant(calendar().session_close(expected[-1])) > instant(now):
        raise ValueError("request a completed session range")
    current = snapshot(db, "bar", ticker, now)
    existing = [i for i, d in enumerate(expected) if d in current]
    first_missing = next(
        (i for i, d in enumerate(expected) if d not in current), len(expected)
    )
    offset = (
        0
        if full or not existing
        else max(0, min(first_missing, existing[-1] + 1 - overlap))
    )
    needed = set(expected[offset:])
    tokens = set()
    token = None
    rows = []
    rejected = 0
    while True:
        if token in tokens:
            raise ValueError("repeated pagination token")
        tokens.add(token)
        for attempt in range(3):
            try:
                page, token = provider.page(ticker, expected[offset], end, token)
                break
            except (TimeoutError, ConnectionError):
                if attempt == 2:
                    raise
        for row in page:
            try:
                if row["ticker"] != ticker or row["session"] not in needed:
                    raise ValueError
                parsed = bar(row)
                if parsed[2] > instant(now):
                    raise ValueError
                rows.append(parsed)
            except (ValueError, KeyError, TypeError):
                rejected += 1
        if token is None:
            break
    bases = {r[3]["basis"] for r in rows} | {x["basis"] for x in current.values()}
    if len(bases) > 1:
        raise ValueError("cannot mix raw and adjusted history")
    counts = merge(db, "bar", rows, provider.source, retrieved=now)
    counts["rejected"] += rejected
    saved = set(current) | {r[1] for r in rows}
    present = sorted(set(expected) & saved)
    missing = sorted(set(expected) - saved)
    stale = expected[-1] not in {r[1] for r in rows}
    return dict(
        **counts,
        ticker=ticker,
        source=provider.source,
        first=present[0] if present else None,
        last=present[-1] if present else None,
        missing=missing,
        stale=stale,
        ready=not (missing or stale or counts["rejected"]),
    )
