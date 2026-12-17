"""Prospective, one-session research journal. No order submission or date overrides."""

import argparse
import csv
import hashlib
import io
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from . import dataset, forecast, market, models, store

TICKERS = ("TQQQ", "UPRO")
METHODS = ("unchanged", "rolling", "lightgbm")
SEALED = "2025-12-01"
FRESH = "2026-12-01"


def _now():
    return datetime.now(UTC)


def _schema(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS journal_training (
        id INTEGER PRIMARY KEY CHECK (id=1), digest TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS unchanged_publications (
        ticker TEXT, target TEXT, available TEXT NOT NULL,
        PRIMARY KEY (ticker, target, available)
    );
    CREATE TABLE IF NOT EXISTS forecasts (
        ticker TEXT, target TEXT, model TEXT, payload TEXT NOT NULL,
        PRIMARY KEY (ticker, target, model)
    );
    CREATE TABLE IF NOT EXISTS actuals (
        ticker TEXT, target TEXT, revision INTEGER, available TEXT NOT NULL,
        settled TEXT NOT NULL, payload TEXT NOT NULL,
        PRIMARY KEY (ticker, target, revision)
    );
    """)


def _check_training(db, digest, *, migrate=False):
    frozen = db.execute("SELECT digest FROM journal_training WHERE id=1").fetchone()
    if frozen:
        if frozen[0] != digest:
            raise ValueError(
                "Different training digest. Start a separate journal for a new training set."
            )
    elif db.execute("SELECT 1 FROM forecasts LIMIT 1").fetchone() and not migrate:
        raise ValueError("Legacy journal requires migrate_training with the original training digest")


def migrate_training(db, training_path, expected_sha256):
    """Pin a legacy journal to an independently recorded digest without rewriting forecasts."""
    digest = hashlib.sha256(Path(training_path).read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError("File does not match the original training digest")
    _schema(db)
    with db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("SELECT 1 FROM forecasts LIMIT 1").fetchone():
            raise ValueError("No existing forecasts to migrate")
        _check_training(db, digest, migrate=True)
        db.execute("INSERT OR IGNORE INTO journal_training VALUES(1,?)", (digest,))


def _window(now):
    cal = market.calendar()
    day = cal.date_to_session(now.astimezone(market.NY).date(), direction="previous")
    if now < market.cutoff(day.date().isoformat()):
        day = cal.previous_session(day)
    following = cal.next_session(day)
    if now >= cal.session_open(following) or day.date().isoformat() < FRESH:
        raise ValueError("Lock after 18:00 ET and before the next session opens")
    return day.date().isoformat(), following.date().isoformat()


def _bars(source, through):
    records = {}
    for row in csv.DictReader(io.StringIO(source.decode("utf-8-sig"))):
        if row["ticker"] not in TICKERS:
            continue
        if row["session"] < FRESH:
            raise ValueError("Fresh bars must exclude the sealed year and all earlier sessions")
        ticker, day, available, values = market.bar(row)
        if available > store.instant(through) or values["basis"] != "raw":
            raise ValueError("Require raw bars available by the requested cutoff")
        if (ticker, day) in records:
            raise ValueError("Duplicate fresh bar")
        records[ticker, day] = (available, values)
    return records


def _paths(train, today):
    cols = models._columns(today, "price")
    y = train[models.TARGETS].to_numpy(float)
    if len(y) < 252 or not np.isfinite(y).all():
        raise ValueError("Need 252 finite paired training observations per ticker")

    def fit(sample, test):
        medians = sample[cols].median().fillna(0)
        x = sample[cols].fillna(medians).to_numpy(float)
        xt = test[cols].fillna(medians).to_numpy(float)
        return forecast.fit("lightgbm", sample[models.TARGETS].to_numpy(float), x, xt, None, 42)

    # Use past errors from a strictly later calibration block when available.
    calibration = min(len(train) - 252, 252)
    if calibration >= 40:
        past = train.iloc[:-calibration]
        valid = train.iloc[-calibration:]
        past = past[past.label_available_at <= valid.cutoff.iloc[0]]
        if len(past) >= 252:
            center, _ = fit(past, valid)
            residuals = y[-calibration:] - center
        else:
            calibration = 0
    if calibration < 40:
        residuals = y[-252:] - np.median(y[-252:], axis=0)
        calibration = 0
    center, grid = fit(train, today)
    return {
        "unchanged": np.zeros((1, 1, 2)),
        "rolling": y[None, -252:],
        "lightgbm": forecast.scenarios(center, grid, residuals),
    }, calibration


def lock(db, training_path, bars_path):
    """Commit all six forecasts together, including a second deadline check after fitting."""
    _schema(db)
    day, target = _window(_now())
    training = Path(training_path).read_bytes()
    digest = hashlib.sha256(training).hexdigest()
    _check_training(db, digest)
    if db.execute("SELECT 1 FROM forecasts WHERE target=?", (target,)).fetchone():
        return 0
    cutoff = market.cutoff(day)
    current = Path(bars_path).read_bytes()
    frame = pd.read_csv(io.BytesIO(training))
    if not frame.target_session.lt(SEALED).all():
        raise ValueError("Use a dedicated training file ending before the sealed year")
    train = models._scope(frame, SEALED, (1,)).dropna(subset=models.TARGETS)
    records = _bars(current, cutoff)
    with closing(store.connect()) as scratch:
        store.merge(scratch, "bar", ((*key, *value) for key, value in records.items()), "fresh")
        latest = dataset.build(scratch, start=day, end=day, as_of=cutoff)
    if len(latest) != len(TICKERS) or not latest.target_session.eq(target).all():
        raise ValueError("Missing current completed bars for both funds")
    vintage = hashlib.sha256(training + b"\x00" + current).hexdigest()
    rows = []
    for ticker in TICKERS:
        history = train.loc[train.ticker == ticker]
        today = latest.loc[latest.ticker == ticker]
        paths, calibration = _paths(history, today)
        prior = float(today.raw_prior_close.iloc[0])
        for model, draws in paths.items():
            fields = forecast.summarize(draws, [prior], 10)
            rows.append(
                {
                    "ticker": ticker,
                    "session": day,
                    "target_session": target,
                    "horizon": 1,
                    "model": model,
                    "group": "price",
                    "cutoff": store.instant(cutoff),
                    "data_version": vintage,
                    "model_version": "journal-v1+" + version("lightgbm"),
                    "prior_close": prior,
                    "short_history": bool(today.px_volatility.isna().iloc[0]),
                    "training_through": history.target_session.max(),
                    "train_n": len(history),
                    "calibration_n": calibration if model == "lightgbm" else 0,
                    **{k: float(v[0]) for k, v in fields.items()},
                }
            )
    with db:
        db.execute("BEGIN IMMEDIATE")
        _check_training(db, digest)
        db.execute("INSERT OR IGNORE INTO journal_training VALUES(1,?)", (digest,))
        locked = _now()
        if _window(locked) != (day, target):
            raise ValueError("Lock window changed during fitting")
        if db.execute("SELECT 1 FROM forecasts WHERE target=?", (target,)).fetchone():
            return 0
        for row in rows:
            row["locked_at"] = store.instant(locked)
            db.execute(
                "INSERT INTO forecasts VALUES(?,?,?,?)",
                (row["ticker"], target, row["model"], json.dumps(row, allow_nan=False)),
            )
    return len(rows)


def settle(db, bars_path):
    """Keep a distinct immutable version for each newly published price correction."""
    _schema(db)
    now = _now()
    bars = _bars(Path(bars_path).read_bytes(), now)
    count = 0
    with db:
        db.execute("BEGIN IMMEDIATE")
        for ticker, day in db.execute("SELECT DISTINCT ticker,target FROM forecasts"):
            if (ticker, day) not in bars:
                continue
            available, values = bars[ticker, day]
            payload = json.dumps({key: values[key] for key in ("open", "close", "split")})
            previous = db.execute(
                "SELECT revision,available,payload FROM actuals WHERE ticker=? AND target=? "
                "ORDER BY revision DESC LIMIT 1",
                (ticker, day),
            ).fetchone()
            if previous:
                # Older journals have only actuals. Unchanged publications also
                # advance the watermark, without creating extra price revisions.
                last_repeat = db.execute(
                    "SELECT MAX(available) FROM unchanged_publications WHERE ticker=? AND target=?",
                    (ticker, day),
                ).fetchone()[0]
                watermark = max(previous[1], last_repeat or "")
                if available < watermark:
                    continue
                if previous[2] == payload:
                    if available > watermark:
                        db.execute(
                            "INSERT INTO unchanged_publications VALUES(?,?,?)", (ticker, day, available)
                        )
                    continue
                if available == watermark:
                    raise ValueError("Give a correction its new publication timestamp")
            revision = previous[0] + 1 if previous else 1
            db.execute(
                "INSERT INTO actuals VALUES(?,?,?,?,?,?)",
                (ticker, day, revision, available, store.instant(now), payload),
            )
            count += 1
    return count


def _scored(db, now):
    records = []
    for (payload,) in db.execute("SELECT payload FROM forecasts ORDER BY target,ticker,model"):
        row = json.loads(payload)
        day = row["target_session"]
        actual = db.execute(
            "SELECT revision,settled,payload FROM actuals WHERE ticker=? AND target=? "
            "ORDER BY revision DESC LIMIT 1",
            (row["ticker"], day),
        ).fetchone()
        if actual:
            prices = json.loads(actual[2])
            row.update(
                status="settled", actual_revision=actual[0], settled_at=actual[1], split=prices["split"]
            )
        else:
            done = now >= market.calendar().session_close(day)
            row.update(
                status="missing_actual" if done else "pending",
                actual_revision=None,
                settled_at=None,
                split=None,
            )
        for field in ("open", "close"):
            raw = prices[field] if actual else None
            value = raw * row["split"] if actual else None
            row["raw_" + field] = raw
            row["actual_" + field] = value
            row[field + "_error"] = row[field + "_p50"] - value if actual else None
            row[field + "_covered"] = (
                row[field + "_p10"] <= value <= row[field + "_p90"] if actual else None
            )
        records.append(row)
    return pd.DataFrame(records)


def export(db, folder):
    """Export all locked forecasts and gaps, plus trailing calendar-month paired metrics."""
    _schema(db)
    now = _now()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows = _scored(db, now)
    if rows.empty:
        raise ValueError("No forecasts locked yet")
    cal = market.calendar()
    last = cal.date_to_session(now.astimezone(market.NY).date(), direction="previous")
    if now < cal.session_open(last):
        last = cal.previous_session(last)
    end = max(last.date().isoformat(), rows.target_session.max())
    first = rows.target_session.min()
    start = max(
        first, (pd.Timestamp(end) - pd.DateOffset(months=1) + pd.Timedelta(days=1)).date().isoformat()
    )
    days = market.sessions(first, end)
    index = pd.MultiIndex.from_product(
        [TICKERS, METHODS, days], names=["ticker", "model", "target_session"]
    )
    grid = rows.set_index(index.names).reindex(index)
    grid["status"] = grid.status.fillna("missed")
    gaps = grid.loc[grid.status.isin(["missed", "missing_actual"]), ["status"]]
    month = grid.reset_index()
    month = month[month.target_session >= start]
    summary = []
    for (ticker, model), part in month.groupby(["ticker", "model"]):
        settled = part[part.status == "settled"]
        reference = month[
            (month.ticker == ticker) & (month.model == "rolling") & (month.status == "settled")
        ]
        paired = settled.merge(reference, on="target_session", suffixes=("", "_base"))
        stats = {
            "ticker": ticker,
            "model": model,
            "start": start,
            "end": end,
            "expected": len(part),
            "locked": int((part.status != "missed").sum()),
            "settled": len(settled),
            "missed": int((part.status == "missed").sum()),
            "missing_actual": int((part.status == "missing_actual").sum()),
            "paired": len(paired),
        }
        for field in ("open", "close"):
            err = paired[field + "_error"].abs()
            stats[field + "_mae"] = err.mean()
            stats[field + "_coverage"] = paired[field + "_covered"].mean()
            stats[field + "_mae_delta"] = (err - paired[field + "_error_base"].abs()).mean()
        summary.append(stats)
    rows.to_csv(folder / "journal.csv", index=False)
    gaps.to_csv(folder / "gaps.csv")
    pd.DataFrame(summary).to_csv(folder / "summary.csv", index=False)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    lock_cmd = sub.add_parser("lock")
    lock_cmd.add_argument("--training", required=True)
    lock_cmd.add_argument("--bars", required=True)
    sub.add_parser("settle").add_argument("--bars", required=True)
    sub.add_parser("export")
    args = parser.parse_args()
    args.db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(args.db)) as db:
        if args.command == "lock":
            print(f"New forecasts locked: {lock(db, args.training, args.bars)}")
        elif args.command == "settle":
            print(f"New or corrected outcomes: {settle(db, args.bars)}")
        rows = export(db, args.out)
        print(f"Journal rows: {len(rows)}, settled: {sum(rows.status == 'settled')}")


if __name__ == "__main__":
    main()
