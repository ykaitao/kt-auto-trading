import itertools
import sqlite3
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from kttrade import journal, market


def clock(monkeypatch, stamp):
    monkeypatch.setattr(journal, "_now", lambda: datetime.fromisoformat(stamp))


@pytest.fixture
def inputs(tmp_path):
    ds = market.sessions("2023-09-01", "2025-11-28")
    train = []
    rng = np.random.default_rng(1)
    for ticker in journal.TICKERS:
        for day, target in itertools.pairwise(ds):
            train.append(
                {
                    "ticker": ticker,
                    "session": day,
                    "target_session": target,
                    "horizon": 1,
                    "cutoff": market.cutoff(day),
                    "label_available_at": target + "T21:30Z",
                    "prior_close": 100,
                    "gap": rng.normal(0, 0.015),
                    "intraday": rng.normal(0, 0.01),
                    "px_return": 0.001,
                    "px_volume": 500,
                    "px_volatility": 0.01,
                }
            )
    path = tmp_path / "training.csv"
    pd.DataFrame(train).to_csv(path, index=False)
    return path, tmp_path / "bars.csv"


def fresh(path, end="2026-12-15", *, opening=100, split=1, time="21:30"):
    days = market.sessions("2026-12-01", end)
    rows = []
    for ticker in journal.TICKERS:
        for day in days:
            final = day == end
            rows.append(
                {
                    "ticker": ticker,
                    "session": day,
                    "open": opening if final else 100,
                    "high": 110,
                    "low": 40,
                    "close": 52 if final and split == 2 else 100,
                    "volume": 1000,
                    "split": split if final else 1,
                    "available_at": day + "T" + (time if final else "21:30") + "Z",
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture
def db():
    conn = sqlite3.connect(":memory:")
    yield conn
    conn.close()


def test_lock_settle_revisions_and_summary(db, inputs, monkeypatch, tmp_path):
    training, bars = inputs
    fresh(bars)
    clock(monkeypatch, "2026-12-15T23:00:00Z")
    assert journal.lock(db, training, bars) == 6
    before = journal.export(db, tmp_path)
    assert before.short_history.all() and before.status.eq("pending").all()
    assert before.target_session.eq("2026-12-16").all()
    assert before.training_through.eq("2025-11-28").all()
    assert before.open_p50.between(before.open_p10, before.open_p90).all()
    assert before.actual_open.isna().all()
    clock(monkeypatch, "2026-12-16T14:29:59Z")
    fresh(bars, opening=99)
    assert journal.lock(db, training, bars) == 0
    pd.testing.assert_frame_equal(journal.export(db, tmp_path), before)
    clock(monkeypatch, "2026-12-16T22:00:00Z")
    fresh(bars, "2026-12-16", opening=51, split=2)
    assert journal.settle(db, bars) == 2
    assert journal.settle(db, bars) == 0
    scored = journal.export(db, tmp_path)
    unchanged = scored[scored.model == "unchanged"]
    assert unchanged.open_error.eq(-2).all() and unchanged.close_error.eq(-4).all()
    assert unchanged.raw_open.eq(51).all() and unchanged.actual_open.eq(102).all()
    assert not unchanged.close_covered.any()
    summary = pd.read_csv(tmp_path / "summary.csv")
    assert summary.paired.eq(1).all() and summary.missed.eq(0).all()
    assert summary[summary.model == "rolling"].open_mae_delta.eq(0).all()
    fresh(bars, "2026-12-16", opening=50, split=2, time="21:40")
    assert journal.settle(db, bars) == 2
    revised = journal.export(db, tmp_path)
    assert revised.actual_revision.eq(2).all() and revised.actual_open.eq(100).all()
    assert db.execute("SELECT COUNT(*) FROM actuals").fetchone() == (4,)
    assert revised.data_version.equals(before.data_version)
    assert revised.open_p50.equals(before.open_p50)
    fresh(bars, "2026-12-16", opening=51, split=2)
    assert journal.settle(db, bars) == 0


def test_guard_window_and_atomicity(db, inputs, monkeypatch):
    training, bars = inputs
    fresh(bars)
    for instant in ("2026-12-15T22:59:59Z", "2026-12-16T14:30:00Z"):
        clock(monkeypatch, instant)
        with pytest.raises(ValueError, match="before the next"):
            journal.lock(db, training, bars)
    times = iter([datetime.fromisoformat(s) for s in ("2026-12-16T14:29:59Z", "2026-12-16T14:30:00Z")])
    monkeypatch.setattr(journal, "_now", lambda: next(times))
    with pytest.raises(ValueError, match="before the next"):
        journal.lock(db, training, bars)
    assert db.execute("SELECT COUNT(*) FROM forecasts").fetchone() == (0,)
    assert journal._window(datetime.fromisoformat("2026-12-26T19:00Z")) == ("2026-12-24", "2026-12-28")


def test_holdout_and_freshness_guards(db, inputs, monkeypatch):
    training, bars = inputs
    clock(monkeypatch, "2026-12-15T23:01:00Z")
    fresh(bars, "2026-12-14")
    with pytest.raises(ValueError, match="Missing current"):
        journal.lock(db, training, bars)
    fresh(bars, time="23:01")
    with pytest.raises(ValueError, match="available"):
        journal.lock(db, training, bars)
    fresh(bars)
    modified = pd.read_csv(bars)
    modified.loc[0, "session"] = "2026-11-30"
    modified.to_csv(bars, index=False)
    with pytest.raises(ValueError, match="sealed"):
        journal.lock(db, training, bars)
    train = pd.read_csv(training)
    train.loc[0, "target_session"] = "2025-12-01"
    train.to_csv(training, index=False)
    with pytest.raises(ValueError, match="sealed"):
        journal.lock(db, training, bars)


def test_cli_missed_dates_and_rolling_month(inputs, monkeypatch, tmp_path):
    training, bars = inputs
    fresh(bars)
    clock(monkeypatch, "2026-12-15T23:05:00Z")
    base = ["journal", "--db", str(tmp_path / "journal.sqlite"), "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", base + ["lock", "--training", str(training), "--bars", str(bars)])
    journal.main()
    clock(monkeypatch, "2027-01-19T23:05:00Z")
    monkeypatch.setattr(sys, "argv", base + ["export"])
    journal.main()
    summary = pd.read_csv(tmp_path / "summary.csv")
    assert summary.expected.eq(len(market.sessions("2026-12-20", "2027-01-19"))).all()
    assert summary.missed.eq(summary.expected).all()
    assert summary.paired.eq(0).all() and summary.open_mae.isna().all()
    gaps = pd.read_csv(tmp_path / "gaps.csv")
    assert set(gaps.status) == {"missed", "missing_actual"}
    assert "2026-12-25" not in set(gaps.target_session)
