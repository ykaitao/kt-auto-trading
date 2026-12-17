import json

import pandas as pd
import pytest

from kttrade import evaluation as ev
from kttrade.paper import AlpacaPaper, Desk, FakeBroker, Stop
from kttrade.proxy import chart
from kttrade.rehearsal import example, rehearse
from kttrade.strategy import Policy, backtest, performance, size


def bar(**updates):
    return {
        **example(),
        "target_open": 100,
        "target_close": 102,
        "target_split": 1,
        "target_distribution": 0,
        **updates,
    }


def test_ledger():
    df = backtest([bar()])
    a = df.set_index("rule").loc["forecast"]
    assert a.equity == pytest.approx(100000 + 181 * 2 - 181 * 202 * 0.0005)
    stress = backtest([bar()], stress=2)
    assert stress.set_index("rule").loc["forecast"].costs == pytest.approx(2 * a.costs)
    assert df.set_index("rule").loc["cash"].cash == 100000
    assert (
        backtest([bar(cutoff="2024-11-26T23:00Z")])
        .set_index("rule")
        .loc["forecast"]
        .trades
        == 0
    )
    assert (
        backtest([bar(target_open=120)]).set_index("rule").loc["forecast"].missed == 1
    )
    assert (
        backtest([bar(fill_sell=0)]).set_index("rule").loc["forecast"].gross
        == 181 * 102
    )
    assert backtest([bar(fill_buy=0.5)]).set_index("rule").loc[
        "forecast"
    ].costs == pytest.approx(90 * 202 * 0.0005)
    assert performance(df).peak_reserved.max() <= 0.35


def test_corporate_action_and_incomplete():
    two = bar(
        session="2024-11-29",
        cutoff="2024-11-29T23:00Z",
        target_session="2024-12-02",
        prior_close=102,
        target_split=2,
        target_open=51,
        target_close=51,
        target_distribution=0.5,
    )
    df = backtest([bar(), two])
    hold = df[df.rule == "hold"].iloc[-1]
    assert hold.dividends == 181
    assert hold.equity == pytest.approx(100000 + 181 * 3 - 181 * 202 * 0.0005)
    assert df[df.rule == "forecast"].dividends.sum() == 0
    with pytest.raises(ValueError):
        backtest([bar(), {**two, "ticker": "UPRO"}])
    with pytest.raises(ValueError):
        backtest([bar(), bar()])
    with pytest.raises(ValueError):
        backtest([bar(target_open=float("nan"))])


def test_paper_gates(tmp_path, monkeypatch):
    monkeypatch.delenv("KT_PAPER_SECRET", raising=False)
    with pytest.raises(Stop):
        AlpacaPaper()
    with pytest.raises(Stop):
        AlpacaPaper("https://api.alpaca.markets")
    with pytest.raises(ValueError):
        Policy(combined=1.1)
    assert size(100, 1e5, 1e5, 35000, 0, Policy())[0] == 0
    b = FakeBroker()
    d = Desk(tmp_path / "orders", b, 100000, approved=True)
    for cut in (
        {"expected_return": 0},
        {"p10_return": -0.12},
        {"expected_return": float("nan")},
    ):
        assert d.submit({**example(), **cut}, "buy", now="2024-11-29T13:00Z") is None
    with pytest.raises(Stop):
        d.submit(example(), "buy", now="2024-11-29T14:28Z")
    assert b.attempts == 0


def test_reserve_both_and_stop(tmp_path):
    b = FakeBroker()
    d = Desk(tmp_path / "orders", b, 100000, approved=True)
    for ticker in ("TQQQ", "UPRO"):
        d.submit({**example(), "ticker": ticker}, "buy", now="2024-11-29T13:00Z")
    assert (
        sum(int(o["qty"]) * float(o["limit_price"]) for o in b.orders.values()) <= 35000
    )
    b.start += 1
    with pytest.raises(Stop, match="disagree"):
        d.reconcile()
    assert d.db.execute("SELECT halted FROM control").fetchone()[0] == 1


def test_clock_and_recovery(tmp_path):
    cases = {item["case"]: item for item in rehearse(tmp_path)["cases"]}
    assert cases["normal"]["cash"] == 100181 and cases["normal"]["attempts"] == 2
    assert cases["partial"]["cash"] == 100010 and not cases["partial"]["positions"]
    assert cases["timeout"]["attempts"] == 1 and cases["timeout"]["pending"]
    assert cases["manual-stop"]["attempts"] == cases["no-go"]["attempts"] == 0
    assert cases["rejection"]["halted"] and not cases["rejection"]["positions"]
    for i, (side, at) in enumerate(
        [("buy", "2024-11-28T13:00Z"), ("sell", "2024-11-29T17:50Z")]
    ):
        d = Desk(tmp_path / f"clock{i}", FakeBroker(), 100000, approved=True)
        with pytest.raises(Stop):
            d.submit(example(), side, now=at)


def test_access_log_and_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "revision", lambda: "pinned")
    p = ev.freeze(
        tmp_path,
        as_of="2026-12-04",
        panel_sha256="f" * 64,
        source_evidence="fixture",
        candidate="lightgbm",
        group="price",
    )
    with pytest.raises(PermissionError):
        ev.evaluate(tmp_path, "missing", p)
    with pytest.raises(PermissionError):
        ev.evaluate(tmp_path, "missing", "changed", verified=True)
    assert not (tmp_path / "access.json").exists()
    panel = tmp_path / "input"
    panel.write_text("different")
    with pytest.raises(PermissionError):
        ev.evaluate(tmp_path, panel, p, verified=True)
    assert (tmp_path / "access.json").exists()
    with pytest.raises(FileExistsError):
        ev.evaluate(tmp_path, panel, p, verified=True)


def test_proxy_dates(tmp_path):
    path = tmp_path / "fund.json"
    path.write_text(
        json.dumps(
            {
                "chart": {
                    "result": [
                        {
                            "meta": {"symbol": "TQQQ", "dataGranularity": "1d"},
                            "timestamp": [
                                int(pd.Timestamp("2025-12-01T15:00Z").timestamp())
                            ],
                        }
                    ]
                }
            }
        )
    )
    with pytest.raises(ValueError, match="development dates"):
        chart(path, "TQQQ", "2025-12-01")


def test_stressed_opening_fill_reserves_full_cost():
    day = bar(target_open=110, target_close=110, fill_sell=0)
    frame = backtest([day], Policy(combined=1, per_fund=1), initial=100050, stress=2)
    assert frame.cash.min() >= 0
    assert frame.set_index("rule").loc["forecast"].cash == pytest.approx(
        100050 - 908 * 110 * 1.001
    )
