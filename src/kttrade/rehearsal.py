"""Offline operator drill on a shortened session. This command has no broker switch."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .paper import Desk, FakeBroker, Stop


def example():
    return {
        "ticker": "TQQQ",
        "session": "2024-11-27",
        "target_session": "2024-11-29",
        "cutoff": "2024-11-27T23:00Z",
        "horizon": 1,
        "prior_close": 100,
        "expected_return": 0.005,
        "p10_return": -0.02,
        "model": "synthetic",
        "data_version": "drill-v1",
    }


def rehearse(folder):
    report = {
        "broker": "fake",
        "candidate_enabled": False,
        "signal": example(),
        "cases": [],
    }
    for case in ("normal", "no-go", "rejection", "partial", "timeout", "manual-stop"):
        broker = FakeBroker()
        path = Path(folder) / (case + ".sqlite")
        desk = Desk(path, broker, 100000, approved=case != "no-go")
        row = example()
        now = "2024-11-29T14:00Z"
        if case == "manual-stop":
            desk.stop("operator stopped")
        broker.timeout = case == "timeout"
        try:
            key = desk.submit(row, "buy", now=now)
            order = broker.orders[key]
            if case == "rejection":
                order.update(status="rejected")
                try:
                    desk.reconcile()
                except Stop as exc:
                    if str(exc) != "order rejected":
                        raise
            else:
                qty = order["qty"] if case == "normal" else "10"
                order.update(
                    status="filled" if case == "normal" else "partially_filled",
                    filled_qty=qty,
                    filled_avg_price="100",
                )
                desk.reconcile()
                if case == "partial":
                    order.update(status="canceled")
                desk.db.close()
                desk = Desk(path, broker, 100000, approved=True)
                desk.submit(row, "buy", now=now)
                exit_key = desk.submit(row, "sell", now="2024-11-29T17:30Z")
                broker.orders[exit_key].update(
                    status="filled", filled_qty=qty, filled_avg_price="101"
                )
        except TimeoutError:
            desk.db.close()
            desk = Desk(path, broker, 100000, approved=True)
            try:
                desk.submit(row, "buy", now=now)
            except Stop:
                pass
        except Stop:
            if case not in {"manual-stop", "no-go"}:
                raise
        if case == "rejection":
            cash, held, pending = broker.account()
            cash = float(cash)
        else:
            cash, held, pending = desk.reconcile()
        report["cases"].append(
            {
                "case": case,
                "cash": cash,
                "positions": held,
                "pending": sorted(pending),
                "attempts": broker.attempts,
                "halted": bool(
                    desk.db.execute("SELECT halted FROM control").fetchone()[0]
                ),
                "trace": list(
                    desk.db.execute("SELECT kind,message FROM audit ORDER BY id")
                ),
            }
        )
        desk.db.close()
    return report


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(rehearse(folder), indent=2))
