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
