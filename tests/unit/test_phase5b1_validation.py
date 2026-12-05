"""Independent arithmetic and explicit adverse cases; synthetic data only."""
import json
import numpy as np
import pandas as pd
import pytest

from research_platform.accounting import Ledger, RiskLimits, TradingCosts
from research_platform.cross_section import build_features
from research_platform.data import Panel, make_synthetic_panel
from research_platform.portfolio import backtest, weights_from_scores
from research_platform.validation import (
    CONFIG, approved_panel, buy_and_hold, compare_accounts, read_json,
    reference_account, reference_equity, validate_panel_accounts,
)


def small_panel():
    dates = pd.bdate_range("2018-01-02", periods=4)
    op = pd.DataFrame({"A": [100., 100., 110., 120.], "B": [100., 100., 90., 80.]}, index=dates)
    cl = pd.DataFrame({"A": [100., 110., 120., 125.], "B": [100., 90., 80., 75.]}, index=dates)
    return Panel(op, cl, pd.DataFrame(True, index=dates, columns=op.columns))


def test_independent_analytic_reference_and_signed_cash_flows():
    p = small_panel()
    costs = TradingCosts(10, 20)
    expected = 1000 / (1 + .002 + .001 * 1.002)
    assert reference_equity(1000, np.zeros(2), np.array([.5, .5]), costs) == pytest.approx(expected)
    limits = RiskLimits(False, 1, -1, 1, .8)
    targets = pd.DataFrame([[.4, -.3], [-.2, .3], [0., 0.], [0., 0.]], p.open.index, p.open.columns)
    result = backtest(p, targets, initial_cash=1000, costs=costs, limits=limits)
    ref, fills = reference_account(p, targets, costs, 1000)
    compare_accounts(result, ref, fills)
    # Hand-computed round trip: buys pay 100.2, sells receive 99.8, both pay 10 bp.
    ledger = Ledger(1000)
    ledger.execute("A", 2, 100, costs, order_id="in", timestamp="2018-01-02")
    ledger.execute("A", -2, 100, costs, order_id="out", timestamp="2018-01-03")
    assert ledger.cash == pytest.approx(998.8)
    assert sum(f["slippage_cost"] for f in ledger.fills) == pytest.approx(.8)


def test_buy_hold_is_fixed_units_and_differs_from_constant_weights():
    p = small_panel()
    targets = pd.DataFrame(.4, p.open.index, p.open.columns)
    limits, costs = RiskLimits(max_position=.8), TradingCosts(1, 2)
    held = buy_and_hold(p, targets, costs, 1000, limits)
    ref, fills = reference_account(p, targets, costs, 1000, buy_hold=True)
    compare_accounts(held, ref, fills)
    assert len(held["fills"]) == 2
    assert held["ledger"].holdings.iloc[1] == held["ledger"].holdings.iloc[-1]
    daily = backtest(p, targets, costs=costs, initial_cash=1000, limits=limits)
    assert len(daily["fills"]) > 2
    assert daily["ledger"].nav.iloc[-1] != pytest.approx(held["ledger"].nav.iloc[-1])


def test_missing_signals_prices_and_membership_have_distinct_meanings():
    p = small_panel()
    scores = pd.DataFrame([[1., 2.], [np.nan, np.nan], [2., 1.], [2., 1.]], p.open.index, p.open.columns)
    targets = weights_from_scores(scores, p.eligible, gross=.2, max_position=.25)
    result = backtest(p, targets)
    assert result["ledger"].holdings.iloc[2] == {}  # explicit next-open liquidation, not zero return filling
    assert result["ledger"]["return"].iloc[1] != 0
    assert result["support"]["returns_imputed"] == 0
    p.open.iloc[2, 1] = np.nan
    with pytest.raises(ValueError, match="open.*fresh price"):
        backtest(p, targets)  # suspension cannot be converted to a free liquidation
    p.open.iloc[2, 1] = 90
    p.close.iloc[1, 1] = np.nan
    with pytest.raises(ValueError, match="close.*fresh price"):
        backtest(p, targets)
    p.close.iloc[1, 1] = 90
    p.open.iloc[1, 1] = np.nan
    with pytest.raises(ValueError, match="Missing execution quote"):
        backtest(p, targets)  # do not peek at next open to remove an order
    p.open.iloc[1, 1] = 100
    p.eligible.iloc[1:, 1] = False
    backtest(p, targets)  # the prior eligible close's order still executes
    p.eligible.iloc[0, 1] = False
    with pytest.raises(ValueError, match="ineligible"):
        backtest(p, targets)


def test_corporate_actions_are_an_explicit_unsupported_boundary():
    p = small_panel()
    p.open.loc[:, "A"] = [100., 100., 50., 50.]
    p.close.loc[:, "A"] = [100., 100., 50., 50.]
    targets = pd.DataFrame(0., p.open.index, p.open.columns)
    targets["A"] = .5
    result = buy_and_hold(p, targets, TradingCosts(0, 0), 1000, RiskLimits(max_position=1))
    # A 2:1 split needs 5 -> 10 shares. V1 has no action feed; raw-price replay loses 250.
    assert result["ledger"].nav.iloc[-1] == 750
    assert 500 + 10 * 50 == 1000
    # A $1 dividend needs a $5 receivable/cash credit for five shares.
    assert 500 + 5 * 99 + 5 * 1 == 1000
    assert backtest(p, targets, limits=RiskLimits(max_position=1))["execution"]["unsupported"][0] == "corporate actions"


def test_gross_net_position_and_long_only_admission():
    p = small_panel()
    for weights, limits, message in [
        ([.6, .6], RiskLimits(max_position=1), "Gross"),
        ([.2, .2], RiskLimits(max_net=.3), "Net"),
        ([.03, 0.], RiskLimits(max_position=.02), "Position"),
        ([-.1, .2], RiskLimits(), "Long-only"),
    ]:
        targets = pd.DataFrame([weights] * len(p.open), p.open.index, p.open.columns)
        with pytest.raises(ValueError, match=message):
            backtest(p, targets, limits=limits)


def test_full_diagnostic_on_synthetic_panel_and_input_gates(tmp_path, monkeypatch):
    cfg = read_json(CONFIG)
    p = make_synthetic_panel(periods=80, assets=6)
    cfg = {**cfg, "start": p.open.index[30].date().isoformat()}
    report, artifacts = validate_panel_accounts(p, cfg)
    assert set(artifacts) == {"cash", "buy_hold", "equal_weight", "momentum", "symbolic"}
    assert all(row["status"] == "reconciled_adjusted_units" for row in report["portfolios"].values())
    json.dumps(artifacts, allow_nan=False)
    p.close.iloc[20, 0] = np.nan
    assert build_features(p)["momentum"].iloc[20:41, 0].isna().all()
    import research_platform.validation as v
    protocol = {"protocol_id": cfg["source_protocol_id"], "source": {
        "selection_assets": [f"A{i}" for i in range(233)], "training_assets": [f"A{i}" for i in range(233)],
        "holdout_assets": [f"H{i}" for i in range(58)]}}
    monkeypatch.setattr(v, "read_json", lambda _: protocol)
    monkeypatch.setattr(v, "verify_id", lambda *_: None)
    monkeypatch.setattr(v, "iter_long", lambda *a, **k: pytest.fail("Price reader reached before authorization"))
    with pytest.raises(ValueError, match="bounded"):
        approved_panel(tmp_path / "p.json", {**cfg, "end": "2024-01-01"})
    protocol["source"]["holdout_assets"][0] = "A0"
    with pytest.raises(ValueError, match="233/58"):
        approved_panel(tmp_path / "p.json", cfg)
