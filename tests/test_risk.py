import pytest

from kttrade.paper import Desk, FakeBroker, Stop
from kttrade.rehearsal import example


def test_realized_loss_stop_survives_restart(tmp_path):
    broker = FakeBroker()
    path = tmp_path / "paper"
    desk = Desk(path, broker, 100000, approved=True)
    for side, stamp, price in [("buy", "14:00", "100"), ("sell", "17:00", "70")]:
        key = desk.submit(example(), side, now=f"2024-11-29T{stamp}Z")
        o = broker.orders[key]
        o.update(status="filled", filled_qty=o["qty"], filled_avg_price=price)
    with pytest.raises(Stop, match="daily loss"):
        desk.reconcile()
    desk.db.close()
    with pytest.raises(Stop, match="disabled"):
        Desk(path, broker, 100000, approved=True).submit(
            example(), "buy", now="2024-11-29T14:00Z"
        )


@pytest.mark.parametrize("phase", ["submit", "reconcile"])
@pytest.mark.parametrize(
    "mutation",
    [
        {"qty": "1000"},
        {"limit_price": "175"},
        {"time_in_force": "day"},
        {"type": "market"},
        {"status": "filled", "filled_qty": "181", "filled_avg_price": "150"},
        {"status": "partially_filled", "filled_qty": "1", "filled_avg_price": "110.01"},
        {"status": "filled", "filled_qty": "1", "filled_avg_price": "100"},
        {"status": "partially_filled"},
        {"status": "new", "filled_qty": "1", "filled_avg_price": "100"},
        {"status": "unsupported"},
        {"status": "filled", "filled_qty": "181", "filled_avg_price": "NaN"},
    ],
)
def test_broker_mismatch_stops_new_risk(tmp_path, phase, mutation):
    class Changed(FakeBroker):
        def submit(self, order):
            response = super().submit(order)
            if phase == "submit":
                response.update(mutation)
            return response

    broker = Changed()
    desk = Desk(tmp_path / "risk", broker, 100000, approved=True)
    now = "2024-11-29T13:00Z"
    other = {**example(), "ticker": "UPRO"}
    if phase == "reconcile":
        key = desk.submit(example(), "buy", now=now)
        broker.orders[key].update(mutation)
    with pytest.raises(Stop):
        desk.submit(other if phase == "reconcile" else example(), "buy", now=now)
    assert broker.attempts == 1
    assert desk.db.execute("SELECT halted FROM control").fetchone()[0] == 1


def test_equivalent_broker_number_format(tmp_path):
    broker = FakeBroker()
    desk = Desk(tmp_path / "risk", broker, 100000, approved=True)
    key = desk.submit(example(), "buy", now="2024-11-29T13:00Z")
    broker.orders[key].update(
        qty=181,
        limit_price="110.0000",
        status="filled",
        filled_qty="181.00",
        filled_avg_price=110,
    )
    assert desk.reconcile()[1] == {"TQQQ": 181}
