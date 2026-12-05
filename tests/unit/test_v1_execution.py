"""Synthetic paper execution checks; no broker or market data access."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json

import pytest

from research_platform.accounting import RiskLimits, TradingCosts
from research_platform.execution import Order, Quote, SimBroker


def broker(path=None, **kwargs):
    return SimBroker(path, initial_cash=1000, costs=TradingCosts(10, 10),
                     limits=RiskLimits(max_position=0.5), max_order_notional=500, **kwargs)


def quotes(now=100, price=100):
    return {"A": Quote(price, now)}


def test_fills_restart_idempotency_and_reconciliation(tmp_path):
    path = tmp_path / "paper.json"
    first = broker(path)
    order = Order("buy-a", "A", 2.0, 100)
    filled = first.submit(order, quotes(), now=100)
    assert filled["state"] == "filled"
    assert [row["state"] for row in filled["history"]] == ["accepted", "pending", "filled"]
    assert first.ledger.cash == pytest.approx(799.5998)
    assert first.ledger.holdings == {"A": 2.0}
    second = broker(path)
    assert second.submit(order, quotes(price=500), now=200) == filled
    assert len(second.ledger.fills) == 1
    assert second.reconcile(quotes(200), now=200)["nav"] == pytest.approx(999.5998)
    with pytest.raises(ValueError, match="different payload"):
        first.submit(replace(order, quantity=3.0), quotes(), now=100)
    assert first.reconcile()["fill_count"] == 1
    copy = second.snapshot()
    copy["holdings"]["A"] = 999
    assert second.ledger.holdings["A"] == 2


def test_pending_cancel_and_durable_kill_switch(tmp_path):
    path = tmp_path / "paper.json"
    sim = broker(path)
    assert sim.submit(Order("one", "A", 1, 100), now=100)["state"] == "pending"
    assert sim.submit(Order("two", "A", 1, 100), now=100)["reason"] == "Another order is pending"
    assert sim.cancel("one", now=101)["state"] == "cancelled"
    sim.submit(Order("three", "A", 1, 101), now=101)
    sim.set_kill_switch(True, now=102)
    assert sim.orders["three"]["state"] == "cancelled"
    restarted = broker(path)
    assert restarted.kill_switch
    assert restarted.submit(Order("four", "A", 1, 102), quotes(102), now=102)["reason"] == "Kill switch active"
    restarted.set_kill_switch(False, now=103)
    assert restarted.submit(Order("five", "A", 1, 103), quotes(103), now=103)["state"] == "filled"


def test_rejections_do_not_change_account_and_all_marks_must_be_fresh():
    sim = broker()
    for name, qty, quote, now in (("stale", 1, quotes(1), 100), ("future", 1, quotes(101), 100),
                                   ("large", 6, quotes(), 100), ("short", -1, quotes(), 100),
                                   ("postcost", 5, quotes(), 100)):
        result = sim.submit(Order(name, "A", qty, now), quote, now=now)
        assert result["state"] == "rejected"
        assert sim.ledger.cash == 1000 and sim.ledger.holdings == {} and sim.ledger.fills == []
    sim.submit(Order("buy", "A", 1, 100), quotes(), now=100)
    result = sim.submit(Order("b", "B", 1, 200), {"B": Quote(100, 200), "A": Quote(100, 100)}, now=200)
    assert result["state"] == "rejected" and "Stale" in result["reason"]
    with pytest.raises(ValueError, match="Missing quote"):
        sim.reconcile({}, now=200)


def test_process_clock_checks_and_expired_orders():
    sim = broker(max_order_age=10)
    sim.submit(Order("a", "A", 1, 100), now=100)
    with pytest.raises(ValueError, match="precedes"):
        sim.process("a", quotes(99), now=99)
    assert sim.orders["a"]["state"] == "pending"
    assert sim.process("a", quotes(101), now=101)["state"] == "filled"
    assert sim.process("a", quotes(102), now=102)["state"] == "filled"
    sim.submit(Order("expired", "A", 1, 100), now=101)
    assert sim.process("expired", quotes(111), now=111)["state"] == "rejected"
    assert sim.reconcile()["fill_count"] == 1


def test_atomic_flatten_requires_all_marks_and_works_while_killed():
    sim = broker()
    sim.submit(Order("a", "A", 1, 100), quotes(), now=100)
    both = {"A": Quote(100, 101), "B": Quote(100, 101)}
    sim.submit(Order("b", "B", 1, 101), both, now=101)
    sim.set_kill_switch(True, now=102)
    before = sim.snapshot()
    with pytest.raises(ValueError, match="Missing quote"):
        sim.flatten(quotes(102), now=102, id_prefix="close")
    assert sim.snapshot() == before
    records = sim.flatten({s: Quote(100, 102) for s in ("A", "B")}, now=102, id_prefix="close")
    assert len(records) == 2 and sim.ledger.holdings == {}
    assert sim.reconcile()["fill_count"] == 4
    assert sim.flatten({}, now=102, id_prefix="close") == []


def test_tampered_and_inconsistent_persisted_states_fail_closed(tmp_path):
    path = tmp_path / "paper.json"
    sim = broker(path)
    sim.submit(Order("a", "A", 1, 100), quotes(), now=100)
    original = json.loads(path.read_text())
    data = deepcopy(original)
    data["payload"]["cash"] += 10
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="checksum"):
        broker(path)
    data["sha256"] = hashlib.sha256(json.dumps(data["payload"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="reconcile"):
        broker(path)
    path.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="configuration"):
        SimBroker(path)


def test_failed_persistence_rolls_back_memory_and_can_retry(tmp_path, monkeypatch):
    sim = broker(tmp_path / "paper.json")
    before = sim.snapshot()
    save = sim._save
    monkeypatch.setattr(sim, "_save", lambda: (_ for _ in ()).throw(OSError("disk full")))
    order = Order("a", "A", 1, 100)
    with pytest.raises(OSError, match="disk full"):
        sim.submit(order, quotes(), now=100)
    assert sim.snapshot() == before
    monkeypatch.setattr(sim, "_save", save)
    assert sim.submit(order, quotes(), now=100)["state"] == "filled"
    assert sim.reconcile()["fill_count"] == 1


def test_two_loaded_brokers_refresh_under_file_lock(tmp_path):
    path = tmp_path / "paper.json"
    left, right = broker(path), broker(path)
    order = Order("shared", "A", 1, 100)
    left.submit(order, quotes(), now=100)
    right.submit(order, quotes(), now=100)
    assert left.reconcile()["fill_count"] == right.reconcile()["fill_count"] == 1
    assert left.ledger.cash == right.ledger.cash


@pytest.mark.parametrize("quantity", [0, float("nan"), float("inf"), True])
def test_invalid_order_values_fail_at_boundary(quantity):
    with pytest.raises(ValueError):
        Order("invalid", "A", quantity, 100)


def test_account_clock_cannot_move_backwards():
    sim = broker()
    sim.set_kill_switch(True, now=100)
    with pytest.raises(ValueError, match="precedes"):
        sim.set_kill_switch(False, now=99)
    assert sim.kill_switch and sim.as_of == 100
    with pytest.raises(ValueError, match="precedes"):
        sim.submit(Order("past", "A", 1, 99), quotes(99), now=99)
    assert "past" not in sim.orders
