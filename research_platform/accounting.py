"""Shared fractional-unit ledger for local simulation, with explicit fill costs."""
from __future__ import annotations

from dataclasses import dataclass
import math


def _number(value, name, *, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return float(value)


@dataclass(frozen=True)
class TradingCosts:
    commission_bps: float = 1.0
    slippage_bps: float = 2.0

    def __post_init__(self):
        for name in ("commission_bps", "slippage_bps"):
            if _number(getattr(self, name), name, minimum=0) >= 10000:
                raise ValueError(f"{name} must be < 10000")


@dataclass(frozen=True)
class RiskLimits:
    long_only: bool = True
    max_gross: float = 1.0
    min_net: float = 0.0
    max_net: float = 1.0
    max_position: float = 0.25

    def __post_init__(self):
        if not isinstance(self.long_only, bool):
            raise ValueError("long_only must be boolean")
        for name in ("max_gross", "min_net", "max_net", "max_position"):
            _number(getattr(self, name), name)
        if (self.max_gross < 0 or self.max_position < 0 or self.min_net > self.max_net
                or self.min_net < -self.max_gross or self.max_net > self.max_gross
                or (self.long_only and self.min_net < 0)):
            raise ValueError("Invalid gross/net/position exposure bounds")


class Ledger:
    def __init__(self, initial_cash=100000.0):
        self.initial_cash = _number(initial_cash, "initial_cash")
        if self.initial_cash <= 0:
            raise ValueError("initial_cash must be positive")
        self.cash = self.initial_cash
        self.holdings: dict[str, float] = {}
        self.fills: list[dict] = []

    def nav(self, prices):
        cash = _number(self.cash, "cash")
        notionals = []
        for symbol, units in self.holdings.items():
            units = _number(units, f"holdings[{symbol}]")
            if units:
                price = _number(prices.get(symbol), f"fresh price[{symbol}]")
                if price <= 0:
                    raise ValueError(f"fresh price[{symbol}] must be positive")
                notionals.append(units * price)
        return _number(math.fsum([cash, *notionals]), "NAV")

    def execute(self, symbol, quantity, price, costs, *, order_id, timestamp):
        """Apply one validated fill. Preview on a deepcopy before risk admission."""
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("symbol must be a nonempty string")
        if not isinstance(order_id, str) or not order_id.strip():
            raise ValueError("order_id must be a nonempty string")
        if not isinstance(timestamp, str) or not timestamp.strip():
            raise ValueError("timestamp must be a nonempty string")
        if not isinstance(costs, TradingCosts):
            raise ValueError("TradingCosts required")
        quantity, price = _number(quantity, "quantity"), _number(price, "price")
        if quantity == 0 or price <= 0:
            raise ValueError("quantity must be nonzero and price positive")
        # ponytail: linear duplicate check for bounded local demos; index IDs if throughput matters.
        if any(fill["order_id"] == order_id for fill in self.fills):
            raise ValueError("Duplicate fill order_id")
        fill_price = price * (1 + math.copysign(costs.slippage_bps * 1e-4, quantity))
        notional = quantity * fill_price
        commission = abs(notional) * costs.commission_bps * 1e-4
        cash = _number(self.cash - notional - commission, "cash after fill")
        units = _number(self.holdings.get(symbol, 0.0) + quantity, "units after fill")
        record = {"order_id": order_id, "timestamp": timestamp, "symbol": symbol,
                  "quantity": quantity, "reference_price": price, "price": fill_price,
                  "notional": notional, "commission": commission,
                  "slippage_cost": abs(quantity) * price * costs.slippage_bps * 1e-4,
                  "cash_after": cash, "units_after": units}
        self.cash = cash
        if units:
            self.holdings[symbol] = units
        else:
            self.holdings.pop(symbol, None)
        self.fills.append(record)
        return record.copy()

    def check_risk(self, prices, limits):
        if not isinstance(limits, RiskLimits):
            raise ValueError("RiskLimits required")
        nav = self.nav(prices)
        if nav <= 0:
            raise ValueError("Nonpositive NAV")
        weights = {s: q * prices[s] / nav for s, q in self.holdings.items() if q}
        gross, net = math.fsum(map(abs, weights.values())), math.fsum(weights.values())
        tolerance = 1e-9
        if limits.long_only and any(w < -tolerance for w in weights.values()):
            raise ValueError("Long-only limit exceeded")
        if gross > limits.max_gross + tolerance:
            raise ValueError("Gross exposure limit exceeded")
        if not limits.min_net - tolerance <= net <= limits.max_net + tolerance:
            raise ValueError("Net exposure limit exceeded")
        if any(abs(w) > limits.max_position + tolerance for w in weights.values()):
            raise ValueError("Position limit exceeded")
        if limits.long_only and self.cash < -tolerance * nav and limits.max_gross <= 1:
            raise ValueError("Insufficient cash")
        return {"nav": nav, "gross_exposure": gross, "net_exposure": net,
                "leverage": gross, "weights": weights}
