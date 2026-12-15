import csv
import json
import math
import sys

import pandas as pd
import pytest

from kttrade import attribution, dataset, events, market, store
from kttrade.__main__ import main

EARLY = "2024-11-29"
BEFORE = "2024-11-27"
LAST = "2024-12-06"
FUND = "UPRO"


@pytest.fixture
def db():
    db = store.connect()
    yield db
    db.close()


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def prices(tmp_path):
    rows = []
    for ticker in ("UPRO", "TQQQ"):
        for i, day in enumerate(market.sessions(BEFORE, LAST)):
            op = 100 if not i else 50 + i
            rows.append(
                {
                    "ticker": ticker,
                    "session": day,
                    "open": op,
                    "high": op + 2,
                    "low": op - 1,
                    "close": op + (i % 2),
                    "volume": 1e6 + i,
                    "split": 2 if i == 1 else 1,
                    "distribution": 0.5 if i == 1 else 0,
                    "available_at": day + "T21:30Z",
                }
            )
    return write(tmp_path / "prices.csv", rows)


def load(db, path, ticker=FUND, **kwargs):
    return market.refresh(
        db, market.CSVProvider(path, 2), ticker, BEFORE, LAST, **kwargs
    )


def test_nav_versions_and_recovery(tmp_path, db):
    path = tmp_path / "nav.csv"
    header = "Date,ProShares Name,Ticker,NAV,Prior NAV,NAV Change (%),NAV Change ($),Shares Outstanding (000),Assets Under Management\n"
    row = "11/27/2024,Example,UPRO,105,100,5,5,1000,105000000\n"
    path.write_text(
        header + 2 * row + row.replace("11/27", "11/31") + row.replace("105,", "-1,")
    )
    first = "2024-11-27T23:30Z"
    second = "2024-11-28T01:00Z"
    assert store.import_nav(db, path, retrieved=first) == {
        "inserted": 1,
        "changed": 0,
        "unchanged": 0,
        "rejected": 3,
    }
    path.write_text(header + row.replace("105,", "106,"))
    assert store.import_nav(db, path, retrieved=second)["changed"] == 1
    assert store.import_nav(db, path, retrieved=second)["unchanged"] == 1
    assert store.snapshot(db, "nav", FUND, first)[BEFORE]["NAV"] == 105
    assert not store.snapshot(db, "nav", FUND, market.cutoff(BEFORE))
    with pytest.raises(ValueError):
        store.merge(
            db,
            "nav",
            [(FUND, BEFORE, None, {"NAV": 107}), ("X", EARLY, None, {"n": math.nan})],
            "bad",
        )
    assert store.snapshot(db, "nav", FUND, "2030-01-01T00:00Z")[BEFORE]["NAV"] == 106


def test_refresh_retries_and_rolls_back(db, prices):
    class Unreliable(market.CSVProvider):
        calls = 0

        def page(self, *args):
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError()
            if self.calls == 3:
                raise RuntimeError()
            return super().page(*args)

    provider = Unreliable(prices, 2)
    with pytest.raises(RuntimeError):
        market.refresh(db, provider, FUND, BEFORE, LAST)
    assert not list(store.history(db, "bar", FUND))
    assert market.refresh(db, provider, FUND, BEFORE, LAST)["inserted"] == 7
    assert load(db, prices)["unchanged"] == 5
    assert load(db, prices, full=True)["unchanged"] == 7


def test_incomplete_market_blocked(db, prices):
    provider = market.CSVProvider(prices)
    provider.rows[0]["high"] = "90"
    provider.rows[1]["available_at"] = EARLY + "T17:59Z"
    provider.rows[5]["volume"] = "-1"
    del provider.rows[6]
    result = market.refresh(db, provider, FUND, BEFORE, LAST)
    assert not result["ready"] and result["stale"] and result["rejected"] == 3
    assert result["missing"] == [BEFORE, EARLY, "2024-12-05", LAST]
    frame = dataset.build(db)
    assert pd.isna(frame.iloc[-1].gap)


def test_calendar_targets_and_export(db, prices, tmp_path):
    assert market.cutoff("2024-03-08").hour == 23
    assert market.cutoff("2024-03-11").hour == 22
    assert market.calendar().session_close(EARLY).hour == 18
    assert load(db, prices)["ready"]
    frame = dataset.build(db, horizons=(1, 2, 5))
    one = frame.iloc[0]
    assert list(frame.target_session[:3]) == [EARLY, "2024-12-02", "2024-12-05"]
    assert one.prior_close == 50 and one.raw_prior_close == 100
    assert one.target_split == 2 and one.target_distribution == 0.5
    assert one.gap == pytest.approx(math.log(51 / 50))
    assert one.intraday == pytest.approx(math.log(52 / 51))
    assert one.prior_close * math.exp(one.gap + one.intraday) == pytest.approx(52)
    assert frame.iloc[3].px_return == pytest.approx(math.log(52 / 50))
    assert not frame.label_available_at.dropna().empty
    assert dataset.export(frame, tmp_path / "features.csv")["missing_outcomes"] == 8


def test_future_prices_and_revisions_do_not_change_features(db, prices):
    load(db, prices)
    original = dataset.build(db)
    provider = market.CSVProvider(prices)
    provider.rows[0]["volume"] = 500
    provider.rows[1]["split"] = 3
    res = market.refresh(
        db, provider, FUND, BEFORE, LAST, full=True, retrieved="2024-12-10T01:00Z"
    )
    assert res["changed"] == 2
    later = dataset.build(db)
    pd.testing.assert_frame_equal(
        original.filter(regex="^px_"), later.filter(regex="^px_")
    )
    pd.testing.assert_frame_equal(original, later)
    earlier = dataset.build(db, as_of=BEFORE + "T23:00Z")
    assert len(earlier) == 1 and pd.isna(earlier.iloc[0].gap)


def test_volume_revision_preserves_historical_training_membership(db, prices):
    load(db, prices)
    original = dataset.build(db, horizons=(1, 2, 5))
    provider = market.CSVProvider(prices)
    provider.rows[1]["volume"] = 500
    market.refresh(
        db, provider, FUND, BEFORE, LAST, full=True, retrieved="2024-12-10T01:00Z"
    )
    replay = dataset.build(db, horizons=(1, 2, 5))
    for data in (original, replay):
        assert (data.label_available_at < pd.Timestamp("2024-12-02T23:00Z")).sum() == 3
    pd.testing.assert_frame_equal(original, replay)
    assert store.snapshot(db, "bar", FUND, "2024-12-11T01:00Z")[EARLY]["volume"] == 500


def test_geopolitics_delay_coverage_and_revisions(db, prices, tmp_path):
    load(db, prices)
    file = tmp_path / "events.csv"
    event = {
        "event_id": "a",
        "region": "US",
        "category": "geopolitics",
        "tickers": "UPRO|TQQQ",
        "occurred_at": BEFORE + "T18:00Z",
        "available_at": BEFORE + "T23:15Z",
        "source_url": "https://example.org/e",
        "actual": "",
        "expected": "",
        "standardized_surprise": "",
    }
    records = [
        event,
        {**event, "event_id": "b", "region": "CA"},
        {**event, "event_id": "c", "region": "local"},
        {
            **event,
            "event_id": "d",
            "category": "macro",
            "expected": 8,
            "actual": 10,
            "standardized_surprise": 1.5,
        },
        {
            **event,
            "event_id": "e",
            "category": "coverage",
            "occurred_at": "2024-12-02T22:00Z",
            "available_at": "2024-12-02T22:00Z",
        },
    ]
    assert events.import_events(db, write(file, records + [event]))["rejected"] == 2
    assert events.import_events(db, file)["unchanged"] == 10
    new = {**event, "region": "DE", "available_at": LAST + "T22:00Z"}
    assert events.import_events(db, write(file, [new]))["changed"] == 2
    assert (
        store.snapshot(db, "event", "TQQQ", market.cutoff(EARLY))["d"]["surprise"] == 2
    )
    a, b, c, *_, last = dataset.build(db).itertuples()
    assert pd.isna(a.event_geo_count)
    assert (
        b.event_geo_count == 3
        and b.event_geo_us == b.event_geo_local == b.event_geo_global == 1
    )
    assert b.event_count == 1 and b.event_surprise == 1.5
    assert b.event_geo_recency_hours == 47.75
    assert c.event_geo_count == 0 and last.event_geo_global == 1


@pytest.mark.parametrize("move", [100, -100])
def test_coverage(move):
    factors = {"a": move * 0.6, "b": move * 0.25}
    assert attribution.explain(move, factors, 50)["selected"] == ["a"]
    assert attribution.explain(move, factors, 80)["coverage"] == 85
    assert attribution.explain(move, factors, 95)["met"] is False
    assert attribution.explain(0.0001, factors, 95)["coverage"] is None
    assert attribution.explain(move, {"a": 2 * move, "b": -move}, 95)["met"]
    with pytest.raises(ValueError):
        attribution.explain(move, factors, 101)


def test_daily_and_attribution_cli(prices, tmp_path, monkeypatch):
    db = tmp_path / "research.db"

    def invoke(*args):
        monkeypatch.setattr(sys, "argv", ["kttrade", "--db", str(db), *map(str, args)])
        main()

    # The session preceding a gap has not yet been published when that gap starts.
    first = "2024-11-26"
    bars = market.CSVProvider(prices).rows
    write(
        prices,
        bars
        + [
            {
                **bars[0],
                "ticker": t,
                "session": first,
                "available_at": first + "T21:30Z",
            }
            for t in ["UPRO", "TQQQ"]
        ],
    )
    invoke("refresh", prices, first, LAST, "--export", tmp_path / "out.csv")
    assert json.loads((tmp_path / "out.json").read_text())["rows"] == 16
    rows = [
        {
            "ticker": t,
            "session": d,
            "window": w,
            "benchmark_bp": i,
            "rate_bp": 0,
            "volatility_bp": i * 2,
            "available_at": d + "T21:30Z",
            "source_url": "https://example.org/factors",
        }
        for t in ["UPRO", "TQQQ"]
        for w in ["gap", "intraday"]
        for i, d in enumerate(market.sessions(first, LAST))
    ]
    invoke("factors", write(tmp_path / "factors.csv", rows))
    path = tmp_path / "report.json"
    for t in ["UPRO", "TQQQ"]:
        for w in ["gap", "intraday"]:
            invoke("explain", t, LAST, w, "--output", path)
            report = json.loads(path.read_text())
            assert "volatility_bp" in report["grouped"]["benchmark_bp"]
            assert report["drivers"][0]["contribution_bp"] + report[
                "full_residual_bp"
            ] == pytest.approx(report["actual_bp"])


def test_event_scope_cannot_silently_change(db, tmp_path):
    path = tmp_path / "events.csv"
    event = {
        "event_id": "geo1",
        "category": "geopolitics",
        "region": "US",
        "tickers": "UPRO|TQQQ",
        "occurred_at": EARLY + "T15:00Z",
        "available_at": EARLY + "T16:00Z",
        "source_url": "https://example.org/a",
    }
    events.import_events(db, write(path, [event]))
    corrected = {**event, "region": "CA", "available_at": EARLY + "T17:00Z"}
    for scope in ("TQQQ", "UPRO|TQQQ|QQQ"):
        with pytest.raises(ValueError, match="scope"):
            events.import_events(
                db,
                write(
                    path,
                    [{**event, "event_id": "other"}, {**corrected, "tickers": scope}],
                ),
            )
        assert list(store.snapshot(db, "event", "UPRO", market.cutoff(EARLY))) == [
            "geo1"
        ]
    assert (
        events.import_events(db, write(path, [{**corrected, "tickers": "TQQQ|UPRO"}]))[
            "changed"
        ]
        == 2
    )
