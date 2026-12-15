"""Immutable observations. All stored instants are UTC with microsecond precision."""

import csv
import hashlib
import json
import math
import sqlite3
from datetime import UTC, datetime
from pathlib import Path


def instant(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if value.tzinfo is None:
        raise ValueError("expected an offset-aware timestamp")
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def number(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite observation")
    return result


def connect(path=":memory:"):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version == 0:
        db.executescript("""
        BEGIN IMMEDIATE;
        CREATE TABLE observations (
            kind TEXT NOT NULL, ticker TEXT NOT NULL, key TEXT NOT NULL,
            available TEXT NOT NULL, retrieved TEXT NOT NULL, source TEXT NOT NULL,
            checksum TEXT NOT NULL, payload TEXT NOT NULL,
            PRIMARY KEY (kind,ticker,key,available)
        );
        CREATE INDEX vintage ON observations(kind,ticker,available);
        PRAGMA user_version=1;
        COMMIT;
        """)
    elif version != 1:
        db.close()
        raise ValueError("unsupported storage version")
    return db


def merge(db, kind, rows, source, *, retrieved=None):
    """Merge one validated snapshot atomically. A key may occur once per snapshot."""
    now = instant(retrieved or datetime.now(UTC))
    counts = {"inserted": 0, "changed": 0, "unchanged": 0, "rejected": 0}
    seen = set()
    with db:
        db.execute("BEGIN IMMEDIATE")
        for ticker, key, available, payload in rows:
            identity = (kind, ticker, key)
            if not ticker or not key or identity in seen:
                counts["rejected"] += 1
                continue
            seen.add(identity)
            encoded = json.dumps(payload, sort_keys=True, allow_nan=False)
            checksum = hashlib.sha256(encoded.encode()).hexdigest()
            previous = db.execute(
                "SELECT available, checksum FROM observations WHERE kind=? AND ticker=? "
                "AND key=? ORDER BY available DESC LIMIT 1",
                identity,
            ).fetchone()
            when = instant(available) if available else now
            if previous:
                if previous["checksum"] == checksum:
                    counts["unchanged"] += 1
                    continue
                # Revisions without a newer publication timestamp become known now.
                if when <= previous["available"]:
                    when = now
                if when <= previous["available"]:
                    raise ValueError("non-increasing revision timestamp")
            db.execute(
                "INSERT INTO observations VALUES (?,?,?,?,?,?,?,?)",
                (*identity, when, now, source, checksum, encoded),
            )
            counts["changed" if previous else "inserted"] += 1
    return counts


def history(db, kind, ticker):
    return db.execute(
        "SELECT key,available,payload FROM observations WHERE kind=? AND ticker=? "
        "ORDER BY available,key",
        (kind, ticker),
    )


def snapshot(db, kind, ticker, at):
    through = instant(at)
    result = {}
    for row in history(db, kind, ticker):
        if row["available"] > through:
            break
        result[row["key"]] = json.loads(row["payload"])
    return result


def import_nav(db, path, *, retrieved=None):
    """Keep original fields, including share units. Never infer release at session close."""
    rows = []
    rejected = 0
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {
            "Date",
            "ProShares Name",
            "Ticker",
            "NAV",
            "Prior NAV",
            "NAV Change (%)",
            "NAV Change ($)",
            "Shares Outstanding (000)",
            "Assets Under Management",
        }
        if set(reader.fieldnames or []) != required:
            raise ValueError("unexpected NAV fields")
        for row in reader:
            try:
                day = datetime.strptime(row["Date"], "%m/%d/%Y").date().isoformat()
                if not row["ProShares Name"] or None in row:
                    raise ValueError
                for field in required - {"Date", "Ticker", "ProShares Name"}:
                    row[field] = number(row[field])
                if min(row["NAV"], row["Prior NAV"]) <= 0:
                    raise ValueError
                rows.append((row["Ticker"], day, None, row))
            except (ValueError, TypeError):
                rejected += 1
    result = merge(db, "nav", rows, Path(path).name, retrieved=retrieved)
    result["rejected"] += rejected
    return result
