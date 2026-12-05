"""Small numerical checks for the shared V1 cash ledger and portfolio engine."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from research_platform.accounting import Ledger, RiskLimits, TradingCosts
from research_platform.data import Panel
from research_platform.portfolio import backtest, weights_from_scores


def test_ledger_costs_roundtrip_and_atomic_risk_preview():
    ledger = Ledger(1000)
    costs = TradingCosts(commission_bps=10, slippage_bps=20)
    fill = ledger.execute("A", 2, 100, costs, order_id="one", timestamp="2020-01-01")
    assert fill["price"] == pytest.approx(100.2)
    assert ledger.cash == pytest.approx(799.3996)
    assert ledger.nav({"A": 100}) == pytest.approx(999.3996)
    ledger.check_risk({"A": 100}, RiskLimits())
    preview = deepcopy(ledger)
    preview.execute("A", 1, 100, costs, order_id="two", timestamp="2020-01-02")
    with pytest.raises(ValueError, match="Position"):
        preview.check_risk({"A": 100}, RiskLimits())
    assert ledger.holdings == {"A": 2}
    with pytest.raises(ValueError, match="Duplicate"):
        ledger.execute("A", 2, 100, costs, order_id="one", timestamp="2020-01-01")
    with pytest.raises(ValueError, match="fresh price"):
        ledger.nav({})
    ledger.execute("A", -2, 100, costs, order_id="exit", timestamp="2020-01-03")
    assert ledger.holdings == {}
    assert ledger.cash == pytest.approx(998.8)
    assert ledger.nav({}) == ledger.cash


def test_ledger_rejects_invalid_numbers_and_short_limits():
    for invalid in (float("nan"), float("inf"), -1, True):
        with pytest.raises(ValueError):
            TradingCosts(slippage_bps=invalid)
    ledger = Ledger(1000)
    ledger.execute("A", -2, 100, TradingCosts(0, 0), order_id="short", timestamp="2020-01-01")
    with pytest.raises(ValueError, match="Long-only"):
        ledger.check_risk({"A": 100}, RiskLimits())
    result = ledger.check_risk({"A": 100}, RiskLimits(False, 1, -1, 1, 0.5))
    assert result["gross_exposure"] == 0.2
    assert result["net_exposure"] == -0.2
    with pytest.raises(ValueError, match="Nonpositive"):
        ledger.check_risk({"A": 1000}, RiskLimits(False, 1, -1, 1, 0.5))


def _panel(opens, closes):
    opens = pd.DataFrame(opens, index=pd.date_range("2020-01-01", periods=len(opens)))
    closes = pd.DataFrame(closes, index=opens.index)
    opens.columns = closes.columns = [f"A{i}" for i in range(opens.shape[1])]
    return Panel(opens, closes, pd.DataFrame(True, index=opens.index, columns=opens.columns))


def test_next_open_fills_exact_cash_nav_and_post_cost_weights():
    panel = _panel([[100], [100], [110]], [[100], [110], [120]])
    targets = pd.DataFrame([0.5, 0.0, 0.0], panel.open.index, panel.open.columns)
    result = backtest(panel, targets, initial_cash=1000, costs=TradingCosts(0, 0),
                      limits=RiskLimits(max_position=0.5))
    assert result["ledger"].nav.tolist() == [1000, 1050, 1050]
    assert result["ledger"].cash.tolist() == [1000, 500, 1050]
    assert [x["quantity"] for x in result["fills"]] == [5, -5]
    assert result["fills"][0]["timestamp"] == panel.open.index[1].isoformat()
    assert result["metrics"]["total_return"] == pytest.approx(0.05)
    assert result["support"]["valued_dates"] == 3
    assert result["risk_events"][0]["date"] == panel.open.index[1].isoformat()

    panel = _panel([[100, 100], [100, 100]], [[100, 100], [100, 100]])
    targets = panel.open * 0 + 0.5
    result = backtest(panel, targets, initial_cash=1000, costs=TradingCosts(10, 20),
                      limits=RiskLimits(max_position=0.5))
    expected = 1000 / (1 + 0.002 + 0.001 * 1.002)
    assert result["ledger"].nav.iloc[-1] == pytest.approx(expected)
    assert result["ledger"].cash.iloc[-1] == pytest.approx(0, abs=1e-10)
    assert result["ledger"].gross_exposure.iloc[-1] == pytest.approx(1)
    assert sum(f["commission"] + f["slippage_cost"] for f in result["fills"]) == pytest.approx(1000 - expected)


def test_missing_marks_are_not_imputed_and_ineligible_targets_rejected():
    panel = _panel([[100, np.nan], [100, np.nan], [100, np.nan]],
                   [[100, np.nan], [100, np.nan], [100, np.nan]])
    targets = panel.open.fillna(0) * 0
    targets["A0"] = 0.2
    result = backtest(panel, targets)
    assert result["support"]["calendar_dates"] == result["support"]["valued_dates"] == 3
    assert result["support"]["returns_imputed"] == 0
    panel.close.iloc[2, 0] = np.nan
    with pytest.raises(ValueError, match="2020-01-03.*close.*fresh price"):
        backtest(panel, targets)
    panel.close.iloc[2, 0] = 100
    panel.open.iloc[2, 0] = np.nan
    with pytest.raises(ValueError, match="2020-01-03.*open.*fresh price"):
        backtest(panel, targets)
    panel.open.iloc[2, 0] = 100
    panel.eligible.iloc[0, 0] = False
    with pytest.raises(ValueError, match="ineligible"):
        backtest(panel, targets)
    targets.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        backtest(panel, targets)


def test_long_short_weights_ties_caps_and_accounting():
    panel = _panel([[100, 100], [100, 100]], [[100, 100], [120, 80]])
    targets = pd.DataFrame([[0.25, -0.25], [0.25, -0.25]], panel.open.index, panel.open.columns)
    result = backtest(panel, targets, initial_cash=1000, costs=TradingCosts(0, 0),
                      limits=RiskLimits(False, 1, -1, 1, 0.25))
    assert result["ledger"].cash.iloc[-1] == 1000
    assert result["ledger"].nav.iloc[-1] == 1100
    assert result["ledger"].holdings.iloc[-1] == {"A0": 2.5, "A1": -2.5}
    with pytest.raises(ValueError, match="Long-only"):
        backtest(panel, targets)
    scores = pd.DataFrame([[1, 1, 1, 1], [1, 2, 3, 3], [1, 2, np.nan, 4]])
    eligible = scores.notna()
    weights = weights_from_scores(scores, eligible, mode="long_short", gross=0.9, max_position=0.2)
    assert not weights.iloc[0].any()
    assert np.allclose(weights.sum(axis=1), 0)
    assert weights.abs().max().max() <= 0.2
    assert weights.iloc[1, 2] == weights.iloc[1, 3]
    assert weights.iloc[2, 2] == 0
