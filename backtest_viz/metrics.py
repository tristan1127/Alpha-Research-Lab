"""Account metrics from simple period returns; initial wealth is one."""
import math

import numpy as np

from model_core.versions import ACCOUNTING_VERSION

SECONDS_PER_YEAR = 365.25 * 86400


def holding_period_returns(returns):
    """Merge the initial open's entry fee into the first open-to-open return."""
    r = np.asarray(returns, dtype=np.float64)
    periods = r[1:].copy()
    if len(periods):
        periods[0] = (1 + r[0]) * (1 + r[1]) - 1
    return periods


def cost_rate_from_percent(commission: float, slippage: float) -> float:
    """CLI inputs are single-side percentages; engine inputs are decimals."""
    if not all(math.isfinite(x) and x >= 0 for x in (commission, slippage)):
        raise ValueError("Commission/slippage must be finite nonnegative percentages")
    rate = (commission + slippage) / 100
    if rate >= 1:
        raise ValueError("Combined single-side cost must be less than 100%")
    return rate


def performance_metrics(returns, times=None, periods_per_year=6240) -> dict:
    """With timestamps, returns[0] is the initial open's cost-only event.

    Risk ratios use the subsequent holding intervals, including the entry fee
    in the first interval. Without timestamps, inputs are ordinary period returns.
    """
    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 1 or not len(r) or not np.isfinite(r).all() or (r <= -1).any():
        raise ValueError("Returns must be finite, nonempty and greater than -100%")
    equity = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    years = None
    risk_returns = r
    if times is not None:
        t = np.asarray(times, dtype=np.float64)
        if t.shape != r.shape or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
            raise ValueError("Metric timestamps must be finite and strictly increasing")
        years = (t[-1] - t[0]) / SECONDS_PER_YEAR
        risk_returns = holding_period_returns(r)
        if years > 0:
            periods_per_year = len(risk_returns) / years
    if not math.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("periods_per_year must be finite and positive")
    mean = float(risk_returns.mean()) if len(risk_returns) else 0.0
    std = float(risk_returns.std(ddof=0)) if len(risk_returns) else 0.0
    downside = float(np.sqrt(np.mean(np.minimum(risk_returns, 0) ** 2))) if len(risk_returns) else 0.0
    # Undefined risk ratios use zero (cash/constant/no-downside series).
    sharpe = float(mean / std * math.sqrt(periods_per_year)) if std > 1e-12 else 0.0
    sortino = float(mean / downside * math.sqrt(periods_per_year)) if downside > 1e-12 else 0.0
    cagr = None
    if years and years > 0:
        exponent = math.log(float(equity[-1])) / years
        cagr = math.expm1(exponent) if exponent < 709 else None
    return {
        "total_return": float(equity[-1] - 1),
        "max_drawdown": float(np.max(1 - equity / peak)),
        "cagr": cagr, "sharpe": sharpe, "sortino": sortino,
    }
