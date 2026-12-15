"""Curated events and observed risk factors. URLs are provenance, never fetched."""

import csv
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from .store import instant, merge, number


def _read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            url = urlparse(row["source_url"])
            if url.scheme not in ("http", "https") or not url.hostname:
                raise ValueError("missing evidence URL")
            row["available_at"] = instant(row["available_at"])
            yield row


def import_events(db, path):
    def records():
        # merge() consumes records under its write lock. Scope validation and
        # revision writes must succeed together for every affected instrument.
        scopes = {}
        for key, ticker in db.execute(
            "SELECT DISTINCT key,ticker FROM observations WHERE kind='event'"
        ):
            scopes.setdefault(key, set()).add(ticker)
        for row in _read(path):
            row["occurred_at"] = instant(row["occurred_at"])
            if row["occurred_at"] > row["available_at"]:
                raise ValueError("event outcome precedes occurrence")
            if not row["region"] or row["category"] not in {
                "geopolitics",
                "earnings",
                "macro",
                "fund",
                "coverage",
                "other",
            }:
                raise ValueError("invalid category or region")
            if row.get("standardized_surprise"):
                number(row["standardized_surprise"])
            for col in ("actual", "expected", "surprise"):
                row[col] = number(row[col]) if row.get(col) else None
            if (
                row["surprise"] is None
                and row["actual"] is not None
                and row["expected"] is not None
            ):
                row["surprise"] = row["actual"] - row["expected"]
            scope = {t.strip() for t in row["tickers"].split("|")}
            if "" in scope or scopes.setdefault(row["event_id"], scope) != scope:
                raise ValueError(
                    f"invalid or changed ticker scope for {row['event_id']}"
                )
            for ticker in sorted(scope):
                yield ticker, row["event_id"], row["available_at"], row

    return merge(db, "event", records(), Path(path).name)


def import_factors(db, path):
    def records():
        for row in _read(path):
            if row["window"] not in ("gap", "intraday"):
                raise ValueError("unknown window")
            for field in ("benchmark_bp", "rate_bp", "volatility_bp"):
                row[field] = number(row[field])
            yield (
                row["ticker"],
                row["session"] + "/" + row["window"],
                row["available_at"],
                row,
            )

    return merge(db, "factor", records(), Path(path).name)


def features(events, since, through):
    """Count evidence released between forecast cutoffs, including delayed releases."""
    window = [event for event in events if since < event["available_at"] <= through]
    geo = [e for e in window if e["category"] == "geopolitics"]
    other = [e for e in window if e["category"] not in ("geopolitics", "coverage")]
    covered = any(
        e["category"] == "coverage" and since < e["occurred_at"] <= through
        for e in window
    )

    def count(group):
        return len(group) if covered or group else float("nan")

    def age(group):
        if not group:
            return float("nan")
        last = max(e["available_at"] for e in group)
        return (
            datetime.fromisoformat(through) - datetime.fromisoformat(last)
        ).total_seconds() / 3600

    # Raw surprise values have different units. Aggregate only standardized surprise.
    shocks = [
        number(e["standardized_surprise"])
        for e in other
        if e.get("standardized_surprise")
    ]
    return {
        "event_count": count(other),
        "event_recency_hours": age(other),
        "event_surprise": sum(shocks) if shocks else float("nan"),
        "event_geo_count": count(geo),
        "event_geo_recency_hours": age(geo),
        "event_geo_us": count([e for e in geo if e["region"] == "US"]),
        "event_geo_local": count([e for e in geo if e["region"] == "local"]),
        "event_geo_global": count(
            [e for e in geo if e["region"] not in ("US", "local")]
        ),
    }
