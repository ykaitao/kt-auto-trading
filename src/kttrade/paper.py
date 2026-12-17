"""Single dedicated, initially flat paper account. Never retries uncertain submissions."""

import json
import os
import sqlite3
from decimal import Decimal, InvalidOperation
from urllib import request
from urllib.error import HTTPError

import pandas as pd

from .strategy import DEFAULT_POLICY, decision, size, times

PAPER = "https://paper-api.alpaca.markets"
TERMINAL = {"filled", "expired", "canceled", "rejected"}


class Stop(RuntimeError):
    pass


def _decimal(raw):
    try:
        value = Decimal(str(raw))
    except InvalidOperation as exc:
        raise Stop("invalid broker number") from exc
    if not value.is_finite():
        raise Stop("invalid broker number")
    return value


def _validate_order(order, expected):
    """Verify both submission acknowledgments and subsequent broker snapshots."""
    fields = ("client_order_id", "symbol", "side", "type", "time_in_force")
    quantity = _decimal(expected["qty"])
    if (
        not order
        or not order.get("id")
        or any(order.get(k) != expected[k] for k in fields)
        or _decimal(order.get("qty")) != quantity
    ):
        raise Stop("uncertain intent")
    limit = expected.get("limit_price")
    if limit is not None:
        if _decimal(order.get("limit_price")) != _decimal(limit):
            raise Stop("limit mismatch")
    elif order.get("limit_price") is not None:
        raise Stop("unexpected market order limit")
    status = order.get("status")
    if status == "rejected":
        raise Stop("order rejected")
    filled = _decimal(order.get("filled_qty"))
    avg = order.get("filled_avg_price")
    price = _decimal(avg) if avg is not None else Decimal(0)
    if (
        not 0 <= filled <= quantity
        or filled != filled.to_integral_value()
        or (filled == 0 and price != 0)
        or (filled > 0 and price <= 0)
        or (limit is not None and price > _decimal(limit))
    ):
        raise Stop("invalid fill")
    if status not in TERMINAL | {
        "new",
        "pending_new",
        "accepted",
        "partially_filled",
        "pending_cancel",
    }:
        raise Stop("unknown order status")
    if (
        (status == "filled") != (filled == quantity)
        or (status == "partially_filled" and not filled)
        or (status in {"new", "pending_new", "accepted"} and filled)
    ):
        raise Stop("inconsistent fill status")
    return filled, price


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise Stop("redirect blocked")


class AlpacaPaper:
    """Only the paper origin is reachable, including on redirect."""

    def __init__(self, endpoint=PAPER):
        if endpoint != PAPER:
            raise Stop("paper only")
        self.headers = {
            "APCA-API-KEY-ID": os.getenv("KT_PAPER_KEY"),
            "APCA-API-SECRET-KEY": os.getenv("KT_PAPER_SECRET"),
        }
        if not all(self.headers.values()):
            raise Stop("missing paper credentials")

    def _call(self, path, data=None):
        req = request.Request(
            PAPER + "/v2/" + path,
            headers={**self.headers, "Content-Type": "application/json"},
            data=None if data is None else json.dumps(data).encode(),
        )
        with request.build_opener(NoRedirect()).open(req, timeout=10) as reply:
            return json.load(reply)

    def submit(self, order):
        return self._call("orders", order)

    def lookup(self, key):
        try:
            return self._call("orders:by_client_order_id?client_order_id=" + key)
        except HTTPError as e:
            if e.code != 404:
                raise
            return None

    def account(self):
        info = self._call("account")
        if (
            info["trading_blocked"]
            or info["account_blocked"]
            or info["status"] != "ACTIVE"
        ):
            raise Stop("account unavailable")
        positions = {p["symbol"]: Decimal(p["qty"]) for p in self._call("positions")}
        orders = self._call("orders?status=open")
        return Decimal(info["cash"]), positions, {o["id"] for o in orders}


class FakeBroker:
    def __init__(self, capital=100000):
        self.start = Decimal(str(capital))
        self.orders = {}
        self.attempts = 0
        self.timeout = False

    def submit(self, order):
        self.attempts += 1
        key = order["client_order_id"]
        if key in self.orders:
            raise Stop("duplicate submission")
        self.orders[key] = dict(
            order, id=key, status="new", filled_qty="0", filled_avg_price=None
        )
        if self.timeout:
            self.timeout = False
            raise TimeoutError()
        return self.orders[key]

    def lookup(self, key):
        return self.orders.get(key)

    def account(self):
        balances = {}
        cash = self.start
        pending = set()
        for key, o in self.orders.items():
            if o["status"] not in TERMINAL:
                pending.add(key)
            delta = Decimal(o["filled_qty"]) * (1 if o["side"] == "buy" else -1)
            cash -= delta * Decimal(o["filled_avg_price"] or 0)
            balances[o["symbol"]] = balances.get(o["symbol"], 0) + delta
        return cash, {k: v for k, v in balances.items() if v}, pending


class Desk:
    """One writer per dedicated account. Independent cash/position ledger from cumulative fills."""

    def __init__(self, path, broker, capital, *, policy=DEFAULT_POLICY, approved=False):
        self.db = sqlite3.connect(path)
        self.broker = broker
        self.policy = policy
        self.approved = approved is True
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS control(capital TEXT, halted INTEGER);
            CREATE TABLE IF NOT EXISTS intents(key TEXT PRIMARY KEY, payload TEXT, evidence TEXT);
            CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, at TEXT DEFAULT CURRENT_TIMESTAMP,
                                               kind TEXT, message TEXT);
        """)
        with self.db:
            self.db.execute(
                "INSERT INTO control SELECT ?,0 WHERE NOT EXISTS (SELECT 1 FROM control)",
                (str(capital),),
            )
        self.capital = Decimal(
            self.db.execute("SELECT capital FROM control").fetchone()[0]
        )
        if self.capital != Decimal(str(capital)) or self.capital <= 0:
            raise Stop("incorrect initial cash")

    def log(self, kind, message):
        self.db.execute("INSERT INTO audit(kind,message) VALUES (?,?)", (kind, message))

    def stop(self, message):
        with self.db:
            self.db.execute("UPDATE control SET halted=1")
            self.log("alert", message)

    def reconcile(self, day=None):
        cash = self.capital
        balances = {}
        pending = set()
        self.reserved = 0.0
        daily_cash = {}
        self.pending_sides = set()
        try:
            for key, raw in self.db.execute("SELECT key,payload FROM intents"):
                expected = json.loads(raw)
                o = self.broker.lookup(key)
                filled, price = _validate_order(o, expected)
                if o["status"] not in TERMINAL:
                    pending.add(o["id"])
                    if key.startswith(f"kt-{day}-"):
                        self.pending_sides.add(o["side"])
                        if o["side"] == "buy":
                            self.reserved += float(expected["limit_price"]) * int(
                                expected["qty"]
                            )
                    else:
                        self.pending_sides.add("old")
                qty = filled if o["side"] == "buy" else -filled
                t = o["symbol"]
                cash -= qty * price
                session = key[3:13]
                daily_cash[session] = daily_cash.get(session, Decimal(0)) - qty * price
                balances[t] = balances.get(t, 0) + qty
                self.log(
                    "order", json.dumps([key, o["status"], str(filled), str(price)])
                )
            positions = {k: v for k, v in balances.items() if v}
            actual, held, opened = self.broker.account()
            if (
                abs(cash - actual) > Decimal("0.01")
                or positions != held
                or pending != opened
            ):
                raise Stop("cash, positions or orders disagree")
            if cash < 0 or any(x < 0 for x in positions.values()):
                raise Stop("unexpected leverage")
            if not positions and not pending:
                start = self.capital
                for session in sorted(daily_cash):
                    if daily_cash[session] <= -start * Decimal(
                        str(self.policy.loss_stop)
                    ):
                        raise Stop("daily loss stop")
                    start += daily_cash[session]
            self.db.commit()
            return float(cash), positions, pending
        except Exception:
            self.stop("reconciliation failed")
            raise

    def submit(self, row, side, *, now=None):
        """Run between 07:00 ET and the auction deadline. Clock injection only for the fake."""
        if now is not None and not isinstance(self.broker, FakeBroker):
            raise Stop("use real clock")
        try:
            return self._submit(row, side, now)
        except Exception as error:
            self.stop(
                str(error)
                if isinstance(error, Stop)
                else "verify broker before resuming"
            )
            raise

    def _submit(self, row, side, now):
        db = self.db
        if not self.approved or db.execute("SELECT halted FROM control").fetchone()[0]:
            raise Stop("disabled")
        ticker, day = row["ticker"], row["target_session"]
        if ticker not in {"TQQQ", "UPRO"} or side not in {"buy", "sell"}:
            raise Stop("unsupported instrument or side")
        key = f"kt-{day}-{ticker}-{side}"
        cash, held, pending = self.reconcile(day)
        if db.execute("SELECT 1 FROM intents WHERE key=?", (key,)).fetchone():
            return key
        if pending and self.pending_sides != {side}:
            raise Stop("pending orders")
        now = pd.Timestamp.now("UTC") if now is None else pd.Timestamp(now)
        cutoff, opening, close = times(day)
        local = now.tz_convert("America/New_York")
        if (
            str(local.date()) != day
            or local.hour < 7
            or pd.Timestamp(row["cutoff"]) != cutoff
        ):
            raise Stop("stale forecast or invalid routing window")
        policy = self.policy
        if side == "buy":
            if held:
                raise Stop("resolve outstanding positions first")
            if now >= opening - pd.Timedelta(minutes=2):
                raise Stop("late auction order")
            if not decision(row, policy, day, now):
                with db:
                    self.log("skip", key + " outside risk/return policy")
                return None
            qty, limit = size(
                float(row["prior_close"]),
                max(0, cash - self.reserved * (1 + policy.cost)),
                cash,
                self.reserved,
                0,
                policy,
            )
            params = {
                "type": "limit",
                "limit_price": str(limit),
                "time_in_force": "opg",
            }
        else:
            if not opening <= now < close - pd.Timedelta(minutes=10):
                raise Stop("outside closing order window")
            qty = held.get(ticker, 0)
            params = {"type": "market", "time_in_force": "cls"}
        if not qty and side == "buy":
            with db:
                self.log("skip", key + " insufficient capacity")
            return None
        if not qty or int(qty) != qty:
            raise Stop("invalid quantity")
        order = dict(
            client_order_id=key, symbol=ticker, qty=str(int(qty)), side=side, **params
        )
        evidence = {
            k: row[k]
            for k in (
                "model",
                "data_version",
                "cutoff",
                "expected_return",
                "p10_return",
                "prior_close",
            )
        }
        with db:
            db.execute(
                "INSERT INTO intents VALUES (?,?,?)",
                (key, json.dumps(order), json.dumps(evidence, default=str)),
            )
            self.log("submit", key)
        response = self.broker.submit(order.copy())
        _validate_order(response, order)
        return key
