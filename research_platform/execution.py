"""Deterministic local paper broker. No network or live broker imports."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading
from typing import Protocol

from .accounting import Ledger, RiskLimits, TradingCosts


def _number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    return float(value)


def _clock(value):
    value = _number(value, "timestamp")
    try:
        datetime.fromtimestamp(value, timezone.utc)
    except (ValueError, OverflowError, OSError) as exc:
        raise ValueError("timestamp is outside the supported UTC range") from exc
    return value


def _stamp(value):
    return datetime.fromtimestamp(_clock(value), timezone.utc).isoformat()


@dataclass(frozen=True)
class Order:
    client_order_id: str
    symbol: str
    quantity: float
    created_at: float

    def __post_init__(self):
        for name in ("client_order_id", "symbol"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or len(value) > 200:
                raise ValueError(f"Invalid {name}")
        if _number(self.quantity, "quantity") == 0:
            raise ValueError("quantity must be nonzero")
        _clock(self.created_at)


@dataclass(frozen=True)
class Quote:
    price: float
    timestamp: float

    def __post_init__(self):
        _number(self.price, "price", positive=True)
        _clock(self.timestamp)


class Broker(Protocol):
    def submit(self, order: Order, quotes: dict[str, Quote] | None = None,
               *, now: float, fill: bool = True) -> dict: ...
    def cancel(self, order_id: str, *, now: float) -> dict: ...
    def reconcile(self, quotes: dict[str, Quote] | None = None,
                  *, now: float | None = None) -> dict: ...


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class SimBroker:
    """One account, market orders and fractional shares, with durable idempotency.

    All fills are local simulations. One pending order is allowed at a time;
    no partial fills, liquidity model, borrowing charge or live connectivity.
    """

    def __init__(self, state_path=None, *, initial_cash=100000.0, costs=None,
                 limits=None, max_quote_age=60.0, max_order_notional=25000.0,
                 max_order_age=86400.0):
        self.costs = costs or TradingCosts()
        self.limits = limits or RiskLimits()
        self.config = {"initial_cash": _number(initial_cash, "initial_cash", positive=True),
                       "costs": asdict(self.costs), "limits": asdict(self.limits),
                       "max_quote_age": _number(max_quote_age, "max_quote_age", positive=True),
                       "max_order_age": _number(max_order_age, "max_order_age", positive=True),
                       "max_order_notional": _number(max_order_notional, "max_order_notional", positive=True)}
        self.path = Path(state_path) if state_path is not None else None
        self._lock = threading.RLock()
        self.ledger = Ledger(initial_cash)
        self.orders: dict[str, dict] = {}
        self.kill_switch = False
        self.as_of = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._transaction():
                pass

    def _payload(self):
        return {"version": 1, "config": self.config, "cash": self.ledger.cash,
                "holdings": self.ledger.holdings, "fills": self.ledger.fills,
                "orders": self.orders, "kill_switch": self.kill_switch, "as_of": self.as_of}

    def snapshot(self):
        """Return an independent in-memory snapshot; reconcile refreshes from disk."""
        return deepcopy(self._payload())

    def _restore(self, state):
        if not isinstance(state, dict) or set(state) != {
                "version", "config", "cash", "holdings", "fills", "orders", "kill_switch", "as_of"}:
            raise ValueError("Invalid broker state schema")
        if type(state["version"]) is not int or state["version"] != 1 or _encoded(state["config"]) != _encoded(self.config) or type(state["kill_switch"]) is not bool:
            raise ValueError("Broker configuration/version mismatch")
        if not isinstance(state["orders"], dict) or not isinstance(state["fills"], list):
            raise ValueError("Invalid broker orders/fills")
        ledger = Ledger(self.config["initial_cash"])
        as_of = _clock(state["as_of"]) if state["as_of"] is not None else None
        pending = 0
        for key, record in state["orders"].items():
            if set(record) != {"order", "state", "reason", "history", "fill"}:
                raise ValueError("Invalid order record")
            order = Order(**record["order"])
            if order.client_order_id != key or record["state"] not in {"pending", "filled", "cancelled", "rejected"}:
                raise ValueError("Invalid order identity/state")
            history = record["history"]
            if not isinstance(history, list) or not history or any(not isinstance(row, dict) or set(row) != {"state", "timestamp"} for row in history):
                raise ValueError("Invalid order history")
            if record["reason"] is not None and not isinstance(record["reason"], str):
                raise ValueError("Invalid order reason")
            statuses = [row["state"] for row in history]
            allowed = (["rejected"], ["accepted", "pending"], ["accepted", "pending", "filled"],
                       ["accepted", "pending", "cancelled"], ["accepted", "pending", "rejected"])
            if statuses not in allowed or statuses[-1] != record["state"]:
                raise ValueError("Invalid order lifecycle")
            timestamps = [_number(row["timestamp"], "event timestamp") for row in history]
            if as_of is None or max(timestamps) > as_of or any(b < a for a, b in zip(timestamps, timestamps[1:])):
                raise ValueError("Reversed order lifecycle")
            pending += record["state"] == "pending"
            if (record["fill"] is not None) != (record["state"] == "filled"):
                raise ValueError("Order/fill status mismatch")
        if pending > 1 or (state["kill_switch"] and pending):
            raise ValueError("Invalid pending order state")
        seen = set()
        for fill in state["fills"]:
            key = fill["order_id"]
            if key in seen or key not in state["orders"]:
                raise ValueError("Duplicate or unknown fill")
            seen.add(key)
            record = state["orders"][key]
            order = Order(**record["order"])
            if record["state"] != "filled" or record["fill"] != fill or order.symbol != fill["symbol"] or order.quantity != fill["quantity"]:
                raise ValueError("Fill does not match its order")
            if (fill["timestamp"] != _stamp(record["history"][-1]["timestamp"])
                    or record["history"][-1]["timestamp"] < order.created_at):
                raise ValueError("Fill timestamp does not match order events")
            replay = ledger.execute(order.symbol, order.quantity, fill["reference_price"], self.costs,
                                    order_id=key, timestamp=fill["timestamp"])
            if replay != fill:
                raise ValueError("Fill accounting does not reconcile")
        if seen != {key for key, row in state["orders"].items() if row["state"] == "filled"}:
            raise ValueError("Missing filled order receipt")
        if ledger.cash != state["cash"] or ledger.holdings != state["holdings"]:
            raise ValueError("Cash/holdings do not reconcile")
        self.ledger, self.orders, self.kill_switch = ledger, deepcopy(state["orders"]), state["kill_switch"]
        self.as_of = as_of

    def _read(self):
        try:
            envelope = json.loads(self.path.read_text())
            payload = envelope["payload"]
            if set(envelope) != {"sha256", "payload"} or hashlib.sha256(_encoded(payload)).hexdigest() != envelope["sha256"]:
                raise ValueError("Broker state checksum mismatch")
            self._restore(payload)
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("Malformed broker state") from exc

    def _save(self):
        if self.path is None:
            return
        payload = self._payload()
        body = _encoded({"sha256": hashlib.sha256(_encoded(payload)).hexdigest(), "payload": payload})
        fd, temporary = tempfile.mkstemp(prefix=f".{self.path.name}-", dir=self.path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(body)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            directory = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @contextmanager
    def _transaction(self):
        # ponytail: serialize one account file; use a transactional store for multiple accounts.
        with self._lock:
            lock = self.path.with_suffix(self.path.suffix + ".lock").open("a") if self.path else None
            try:
                if lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                if self.path and self.path.exists():
                    self._read()
                before = self.snapshot()
                try:
                    yield
                    self._save()
                except BaseException:
                    self._restore(before)
                    raise
            finally:
                if lock:
                    lock.close()

    def _advance(self, now):
        if self.as_of is not None and now < self.as_of:
            raise ValueError("Event time precedes account state")
        self.as_of = now

    def _prices(self, quotes, symbols, now):
        now = _clock(now)
        prices = {}
        for symbol in symbols:
            quote = quotes.get(symbol) if isinstance(quotes, dict) else None
            if not isinstance(quote, Quote):
                raise ValueError(f"Missing quote: {symbol}")
            age = now - quote.timestamp
            if age < 0 or age > self.config["max_quote_age"]:
                raise ValueError(f"Stale or future quote: {symbol}")
            prices[symbol] = quote.price
        return prices

    @staticmethod
    def _transition(record, status, now, reason=None):
        record.update(state=status, reason=reason)
        record["history"].append({"state": status, "timestamp": now})

    def _process(self, record, quotes, now):
        order = Order(**record["order"])
        if now < record["history"][-1]["timestamp"]:
            raise ValueError("Processing time precedes order event")
        try:
            if now - order.created_at > self.config["max_order_age"]:
                raise ValueError("Future or stale order")
            prices = self._prices(quotes, set(self.ledger.holdings) | {order.symbol}, now)
            if abs(order.quantity * prices[order.symbol]) > self.config["max_order_notional"]:
                raise ValueError("Order notional limit exceeded")
            prospective = deepcopy(self.ledger)
            fill = prospective.execute(order.symbol, order.quantity, prices[order.symbol], self.costs,
                                       order_id=order.client_order_id, timestamp=_stamp(now))
            prospective.check_risk(prices, self.limits)
        except ValueError as exc:
            self._transition(record, "rejected", now, str(exc))
            return
        self.ledger = prospective
        record["fill"] = fill
        self._transition(record, "filled", now)

    def submit(self, order, quotes=None, *, now, fill=True):
        if not isinstance(order, Order) or type(fill) is not bool:
            raise ValueError("An Order and boolean fill flag are required")
        now = _clock(now)
        with self._transaction():
            existing = self.orders.get(order.client_order_id)
            if existing is not None:
                if existing["order"] != asdict(order):
                    raise ValueError("Client order ID already has a different payload")
                return deepcopy(existing)
            self._advance(now)
            record = {"order": asdict(order), "state": "accepted", "reason": None, "history": [], "fill": None}
            self.orders[order.client_order_id] = record
            reason = None
            if self.kill_switch:
                reason = "Kill switch active"
            elif now < order.created_at or now - order.created_at > self.config["max_order_age"]:
                reason = "Future or stale order"
            elif any(row["state"] == "pending" for row in self.orders.values()):
                # ponytail: one pending order; add reservations before allowing parallel pending orders.
                reason = "Another order is pending"
            if reason:
                self._transition(record, "rejected", now, reason)
            else:
                self._transition(record, "accepted", now)
                self._transition(record, "pending", now)
                if fill and quotes is not None:
                    self._process(record, quotes, now)
            return deepcopy(record)

    def process(self, order_id, quotes, *, now):
        now = _clock(now)
        with self._transaction():
            record = self.orders[order_id]
            if record["state"] == "pending":
                self._advance(now)
                self._process(record, quotes, now)
            return deepcopy(record)

    def cancel(self, order_id, *, now):
        now = _clock(now)
        with self._transaction():
            record = self.orders[order_id]
            self._advance(now)
            if now < record["history"][-1]["timestamp"]:
                raise ValueError("Cancellation precedes order event")
            if record["state"] == "pending":
                self._transition(record, "cancelled", now, "Cancelled by caller")
            return deepcopy(record)

    def set_kill_switch(self, enabled, *, now):
        if type(enabled) is not bool:
            raise ValueError("Kill switch flag must be boolean")
        now = _clock(now)
        with self._transaction():
            self._advance(now)
            if any(now < row["history"][-1]["timestamp"] for row in self.orders.values()):
                raise ValueError("Kill switch time precedes order events")
            self.kill_switch = enabled
            if enabled:
                for row in self.orders.values():
                    if row["state"] == "pending":
                        self._transition(row, "cancelled", now, "Kill switch active")
            return self.kill_switch

    def flatten(self, quotes, *, now, id_prefix):
        """Explicit all-or-none local liquidation; allowed while the kill switch is active.

        Fresh quotes and final account risk checks still apply. The aggregate
        liquidation bypasses the per-order size cap to close existing exposure.
        """
        now = _clock(now)
        if not isinstance(id_prefix, str) or not id_prefix.strip():
            raise ValueError("A stable flatten ID prefix is required")
        with self._transaction():
            self._advance(now)
            if any(row["state"] == "pending" for row in self.orders.values()):
                raise ValueError("Cancel pending orders before flattening")
            symbols = sorted(self.ledger.holdings)
            prices = self._prices(quotes, symbols, now)
            prospective, records = deepcopy(self.ledger), {}
            for symbol in symbols:
                order = Order(f"{id_prefix}:{symbol}", symbol, -self.ledger.holdings[symbol], now)
                if order.client_order_id in self.orders:
                    raise ValueError("Flatten ID already used; choose a new liquidation ID")
                fill = prospective.execute(symbol, order.quantity, prices[symbol], self.costs,
                                           order_id=order.client_order_id, timestamp=_stamp(now))
                record = {"order": asdict(order), "state": "accepted", "reason": None, "history": [], "fill": fill}
                for state in ("accepted", "pending", "filled"):
                    self._transition(record, state, now)
                records[order.client_order_id] = record
            prospective.check_risk(prices, self.limits)
            self.ledger = prospective
            self.orders.update(records)
            return deepcopy(list(records.values()))

    def reconcile(self, quotes=None, *, now=None):
        """Replay durable local fill receipts and compare cash/holdings exactly."""
        with self._transaction():
            self._restore(self.snapshot())
            result = {"status": "ok", "scope": "local_simulation", "cash": self.ledger.cash,
                      "holdings": deepcopy(self.ledger.holdings), "fill_count": len(self.ledger.fills),
                      "pending": [key for key, row in self.orders.items() if row["state"] == "pending"],
                      "kill_switch": self.kill_switch}
            if quotes is not None:
                if self.as_of is not None and _clock(now) < self.as_of:
                    raise ValueError("Quote valuation precedes account state")
                prices = self._prices(quotes, set(self.ledger.holdings), now)
                result["nav"] = self.ledger.nav(prices)
            return result
