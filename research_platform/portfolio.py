"""Close-time target weights, next-open baskets and explicit daily account marks."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from backtest_viz.metrics import performance_metrics
from .accounting import Ledger, RiskLimits, TradingCosts, _number


def weights_from_scores(scores, eligible, *, mode="long_only", gross=0.9, max_position=0.25):
    """Equal-weight the upper half; long/short uses equal gross on both tails.

    Average ranks keep tied scores together. Missing/constant scores are cash;
    position caps leave unused capital as cash rather than changing the universe.
    """
    if mode not in ("long_only", "long_short"):
        raise ValueError("mode must be long_only or long_short")
    gross = _number(gross, "gross", minimum=0)
    max_position = _number(max_position, "max_position", minimum=0)
    if not isinstance(scores, pd.DataFrame) or not isinstance(eligible, pd.DataFrame):
        raise ValueError("scores and eligible must be DataFrames")
    if (not scores.index.equals(eligible.index) or not scores.columns.equals(eligible.columns)
            or not scores.index.is_unique or not scores.columns.is_unique
            or any(dtype != bool for dtype in eligible.dtypes) or eligible.isna().any().any()):
        raise ValueError("scores and eligible must have matching unique axes and boolean eligibility")
    values = scores.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Infinite scores are invalid")
    values = scores.astype(float).where(eligible)
    weights = pd.DataFrame(0.0, index=scores.index, columns=scores.columns)
    for date, row in values.iterrows():
        row = row.dropna()
        if len(row) < 2 or row.nunique() < 2:
            continue
        ranks = row.rank(method="average")
        long = ranks[ranks > (len(row) + 1) / 2].index
        short = ranks[ranks < (len(row) + 1) / 2].index
        if mode == "long_only" and len(long):
            weights.loc[date, long] = min(max_position, gross / len(long))
        elif mode == "long_short" and len(long) and len(short):
            # Equal leg gross preserves zero net even when tied tails differ in size.
            leg = min(gross / 2, max_position * len(long), max_position * len(short))
            weights.loc[date, long] = leg / len(long)
            weights.loc[date, short] = -leg / len(short)
    return weights


def _target_equity(before, old, weights, costs):
    """Solve E_after + exact adverse fill costs(E_after) = E_before."""
    commission, slippage = costs.commission_bps * 1e-4, costs.slippage_bps * 1e-4

    def residual(equity):
        delta = weights * equity - old
        fees = np.abs(delta) * (slippage + commission * (1 + np.sign(delta) * slippage))
        return float(equity + fees.sum() - before)

    if before <= 0 or residual(0) >= 0:
        raise ValueError("Account cannot fund liquidation costs")
    low, high = 0.0, before
    # ponytail: bounded bisection handles sign changes without a new solver dependency.
    for _ in range(80):
        middle = (low + high) / 2
        if residual(middle) > 0:
            high = middle
        else:
            low = middle
    return (low + high) / 2


def backtest(panel, targets, *, initial_cash=100000.0, costs=None, limits=None):
    """Simulate atomic next-open baskets, then mark at each session close.

    No marks are carried forward. Missing unheld quotes need no valuation;
    missing held marks or requested execution quotes raise before any result
    is returned. Positions remain open at the final close (no invented exit).
    Limits admit post-cost opening baskets; market-driven close breaches are
    reported and the next opening basket must restore compliance.
    """
    from .data import validate_panel

    validate_panel(panel)
    costs = TradingCosts() if costs is None else costs
    limits = RiskLimits() if limits is None else limits
    if not isinstance(costs, TradingCosts) or not isinstance(limits, RiskLimits):
        raise ValueError("TradingCosts and RiskLimits required")
    if (not isinstance(targets, pd.DataFrame) or not targets.index.equals(panel.open.index)
            or not targets.columns.equals(panel.open.columns)):
        raise ValueError("Target axes must exactly match the panel")
    weights = targets.to_numpy(dtype=float)
    if not np.isfinite(weights).all():
        raise ValueError("Targets must be finite; explicitly choose zero for cash")
    if np.any((weights != 0) & ~panel.eligible.to_numpy(dtype=bool)):
        raise ValueError("Targets cannot hold ineligible signal-time assets")
    symbols = list(panel.open.columns)
    for row in weights:
        target = Ledger(1.0)
        target.holdings = {s: float(w) for s, w in zip(symbols, row) if w}
        target.cash = 1.0 - float(row.sum())
        target.check_risk(dict.fromkeys(symbols, 1.0), limits)

    account = Ledger(initial_cash)
    rows, breaches = [], []
    previous_nav, peak = account.cash, account.cash
    for i, date in enumerate(panel.open.index):
        timestamp = date.isoformat()
        opening = {s: float(p) for s, p in panel.open.iloc[i].items()}
        closing = {s: float(p) for s, p in panel.close.iloc[i].items()}
        start_fill = len(account.fills)
        turnover, before = 0.0, previous_nav
        if i:
            try:
                before = account.nav(opening)
                if before <= 0:
                    raise ValueError("Nonpositive opening NAV")
                active = [j for j, symbol in enumerate(symbols)
                          if weights[i - 1, j] or account.holdings.get(symbol, 0)]
                for j in active:
                    if not math.isfinite(opening[symbols[j]]) or opening[symbols[j]] <= 0:
                        raise ValueError(f"Missing execution quote[{symbols[j]}]")
                active_prices = np.array([opening[symbols[j]] for j in active])
                old_units = np.array([account.holdings.get(symbols[j], 0.0) for j in active])
                after = _target_equity(before, old_units * active_prices, weights[i - 1, active], costs)
                desired_units = weights[i - 1, active] * after / active_prices
                deltas = desired_units - old_units
                # A basket commits only after all its costs and final exposures pass.
                preview = Ledger(account.initial_cash)
                preview.cash, preview.holdings = account.cash, account.holdings.copy()
                preview.fills = list(account.fills)
                for k in np.argsort(deltas, kind="stable"):
                    quantity, symbol = float(deltas[k]), symbols[active[k]]
                    if quantity:
                        preview.execute(symbol, quantity, opening[symbol], costs,
                                        order_id=f"{i}:{symbol}", timestamp=timestamp)
                preview.check_risk(opening, limits)
                account = preview
                turnover = float(np.abs(deltas * active_prices).sum() / before)
            except ValueError as exc:
                raise ValueError(f"{timestamp} open: {exc}") from exc
        try:
            nav = account.nav(closing)
            if nav <= 0:
                raise ValueError("Nonpositive closing NAV")
        except ValueError as exc:
            raise ValueError(f"{timestamp} close: {exc}") from exc
        notionals = [q * closing[s] for s, q in account.holdings.items() if q]
        gross, net = math.fsum(map(abs, notionals)) / nav, math.fsum(notionals) / nav
        breach = None
        try:
            account.check_risk(closing, limits)
        except ValueError as exc:
            breach = str(exc)
            breaches.append({"date": timestamp, "reason": breach})
        peak = max(peak, nav)
        fills = account.fills[start_fill:]
        rows.append({"cash": account.cash, "nav": nav, "return": nav / previous_nav - 1,
                     "holdings": account.holdings.copy(), "turnover": turnover,
                     "commission": math.fsum(fill["commission"] for fill in fills),
                     "slippage": math.fsum(fill["slippage_cost"] for fill in fills),
                     "gross_exposure": gross, "net_exposure": net, "leverage": gross,
                     "drawdown": 1 - nav / peak, "risk_breach": breach})
        previous_nav = nav
    history = pd.DataFrame(rows, index=panel.open.index)
    returns = history["return"].iloc[1:].to_numpy()
    metrics = performance_metrics(returns if len(returns) else np.array([0.0]), periods_per_year=252)
    years = (panel.open.index[-1] - panel.open.index[0]).total_seconds() / (365.25 * 86400)
    exponent = math.log(previous_nav / account.initial_cash) / years if years > 0 else None
    metrics.update(final_nav=previous_nav, initial_cash=account.initial_cash,
                   cagr=math.expm1(exponent) if exponent is not None and exponent < 709 else None,
                   total_turnover=float(history["turnover"].sum()),
                   total_commission=float(history["commission"].sum()),
                   total_slippage=float(history["slippage"].sum()), fill_count=len(account.fills),
                   max_leverage=float(history["leverage"].max()),
                   close_risk_breach_dates=len(breaches))
    return {"ledger": history, "fills": account.fills, "metrics": metrics,
            "risk_events": breaches,
            "execution": {"signal": "close[t]", "fill": "open[t+1]", "mark": "close[t]",
                          "basket": "atomic fractional units; post-cost target weights",
                          "missing_data": "fail on held marks or requested fills; unheld missing quotes allowed",
                          "risk": "opening admission; close drift reported; next basket restores limits",
                          "terminal": "holdings marked at final close; no forced liquidation",
                          "turnover": "one-way absolute reference traded notional / pretrade NAV",
                          "periods_per_year": 252,
                          "unsupported": ["corporate actions", "FX", "borrow availability/fees", "funding interest", "partial fills"]},
            "support": {"calendar_dates": len(history), "valued_dates": len(history),
                        "missing_unheld_prices": int(panel.close.isna().sum().sum()),
                        "returns_imputed": 0}}
