import json

import numpy as np
import pytest
import torch

from backtest_viz.engine import BacktestEngine
from backtest_viz.metrics import cost_rate_from_percent, performance_metrics


def run(prices, weights, cost=0, **kwargs):
    p = torch.tensor(prices, dtype=torch.float64)
    raw = {key: p.clone() for key in ("open", "high", "low", "close")}
    raw["volume"] = torch.ones_like(p)
    raw["time"] = torch.arange(len(p)) * 86400 + 1704067200
    return BacktestEngine([], cost_rate=cost, periods_per_year=252)._backtest_symbol(
        "TEST", raw, torch.zeros_like(p), target_weights=weights, **kwargs)


def test_hand_calculated_wealth_drawdown_and_trade_dates():
    r = run([99, 100, 110, 88, 96.8], [1] * 5)
    np.testing.assert_allclose(r.equity, [1, 1.1, .88, .968])
    np.testing.assert_allclose(r.pnl, [0, .1, -.2, .1])
    assert r.total_return == pytest.approx(-.032)
    assert r.max_drawdown == pytest.approx(.2)
    assert r.trades[0].entry_time == r.times[0]
    assert r.trades[0].exit_time == r.times[-1]
    assert r.trades[0].entry_price == 100
    assert r.trades[0].exit_price == 96.8
    assert r.trades[0].pnl == pytest.approx(r.total_return)


def test_entry_exit_fees_and_no_double_charge():
    r = run([100] * 5, [1] * 5, cost=.01)
    assert r.equity[-1] == pytest.approx(.99 / 1.01)
    assert r.transaction_costs.sum() == pytest.approx(1 - r.equity[-1])
    assert r.trades[0].pnl == pytest.approx(r.total_return)
    assert r.max_drawdown == pytest.approx(1 - .99 / 1.01)
    assert r.n_trades == 1 and r.win_rate == 0


@pytest.mark.parametrize("weight, expected", [(1, 1.1), (-1, .9), (.5, 1.05), (0, 1)])
def test_long_short_fractional_and_cash(weight, expected):
    r = run([500, 100, 110], [weight] * 3)
    assert r.equity[-1] == pytest.approx(expected)
    assert r.n_trades == (0 if weight == 0 else 1)


def test_reversal_trade_profit_reconciles_to_account():
    r = run([100, 100, 110, 90, 95], [1, -1, 0, 1, -1], cost=.001)
    assert r.n_trades == 2
    assert sum(t.pnl for t in r.trades) == pytest.approx(r.total_return)
    np.testing.assert_allclose(np.cumprod(1 + r.pnl), r.equity)
    assert r.trades[0].exit_time == r.trades[1].entry_time == r.times[1]
    # No trade can be opened from either of the last two unexecutable signals.
    other = run([100, 100, 110, 90, 95], [1, -1, 0, -1, 1], cost=.001)
    np.testing.assert_allclose(r.equity, other.equity)
    np.testing.assert_allclose(r.cash + r.units * r.open, r.equity)
    np.testing.assert_allclose(r.units * r.open / r.equity, r.position)


@pytest.mark.parametrize("weight,expected", [(1, 1.1 * .99 / 1.01), (-1, (.9 - .011) / 1.01)])
def test_hand_calculated_long_short_with_fees(weight, expected):
    r = run([90, 100, 110], [weight] * 3, cost=.01)
    assert r.equity[-1] == pytest.approx(expected)
    assert r.trades[0].pnl == pytest.approx(expected - 1)
    assert r.units[-1] == 0
    assert r.cash[-1] == pytest.approx(expected)


def test_short_rebalances_actual_drifted_notional():
    r = run([100, 100, 110, 99], [-1] * 4)
    np.testing.assert_allclose(r.equity, [1, .9, .99])
    assert r.units[1] == pytest.approx(-.9 / 110)


def test_hand_calculated_risk_ratios():
    m = performance_metrics([.02, -.01, .03, -.02], periods_per_year=252)
    assert m["sharpe"] == pytest.approx(.005 / np.sqrt(.000425) * np.sqrt(252))
    assert m["sortino"] == pytest.approx(.005 / np.sqrt(.000125) * np.sqrt(252))


def test_initial_fee_is_part_of_first_holding_interval():
    from tools.run_backtest import calc_sharpe, calc_sortino, calc_rolling_sharpe
    events = np.array([-.01, .1, -.2, .05])
    times = np.linspace(0, 365.25 * 86400, 4)
    intervals = np.array([.089, -.2, .05])  # .99 * 1.10 - 1 at the first exit open
    expected_sharpe = intervals.mean() / intervals.std() * np.sqrt(3)
    expected_sortino = intervals.mean() / np.sqrt(.2 ** 2 / 3) * np.sqrt(3)
    m = performance_metrics(events, times, 252)
    assert m["sharpe"] == pytest.approx(expected_sharpe)
    assert m["sortino"] == pytest.approx(expected_sortino)
    assert m["total_return"] == pytest.approx(.99 * 1.1 * .8 * 1.05 - 1)
    assert m["cagr"] == pytest.approx(m["total_return"])
    assert calc_sharpe(events, times=times) == pytest.approx(expected_sharpe)
    assert calc_sortino(events, times=times) == pytest.approx(expected_sortino)
    rolling = calc_rolling_sharpe(events, window=3, times=times)
    assert np.isnan(rolling[:3]).all()
    assert rolling[-1] == pytest.approx(expected_sharpe)


def test_no_trade_zero_variance_and_actual_date_cagr():
    r = run([100, 100, 110, 90], [0] * 4, cost=.01)
    assert r.total_return == r.max_drawdown == r.sharpe == r.sortino == r.cagr == 0
    assert r.profit_loss_ratio is None
    m = performance_metrics([0, .1], [0, 365.25 * 86400], 1)
    assert m["cagr"] == pytest.approx(.1)
    assert m["sortino"] == 0
    m = performance_metrics([-.1, -.1], periods_per_year=1)
    assert m["max_drawdown"] == pytest.approx(.19)
    assert m["sortino"] == pytest.approx(-1)
    assert m["sharpe"] == 0


def test_cost_units_and_invalid_inputs():
    assert cost_rate_from_percent(.02, .01) == pytest.approx(.0003)
    for value in (-1, float("nan"), float("inf"), 100):
        with pytest.raises(ValueError):
            cost_rate_from_percent(value, 0)
    with pytest.raises(ValueError):
        run([100, 100, 300], [-1] * 3)
    with pytest.raises(ValueError):
        run([100, 0, 100], [1] * 3)


def test_neutral_band_matches_training():
    p = torch.ones(4) * 100
    raw = {key: p for key in ("open", "high", "low", "close", "volume")}
    r = BacktestEngine([], cost_rate=.01)._backtest_symbol("TEST", raw, p * .0001)
    assert r.n_trades == 0 and r.total_return == 0


def test_baselines_and_json_are_account_equity(tmp_path):
    from tools.run_backtest import export_equity_json
    p = torch.arange(100, 130, dtype=torch.float64).unsqueeze(0)
    raw = {key: p for key in ("open", "high", "low", "close", "volume")}
    raw["time"] = (torch.arange(30) * 86400 + 1704067200).unsqueeze(0)
    baselines = BacktestEngine([], cost_rate=.001).run_baselines(raw, ["TEST"])["TEST"]
    assert baselines["momentum_20"].trades[0].entry_time == int(raw["time"][0, 21])
    assert baselines["zero_position"].total_return == 0
    r = baselines["buy_hold"]
    data = {"TEST": {"pnl": r.pnl, "cum_pnl": r.cum_pnl,
                     "sharpe": r.sharpe, "sortino": r.sortino, "total_return": r.total_return}}
    path = export_equity_json(data, str(tmp_path), r.times)
    output = json.loads(open(path).read())
    assert output["symbols"]["TEST"]["equity"][-1] == pytest.approx(r.equity[-1], abs=1e-6)
    assert output["symbols"]["TEST"]["total_return"] == pytest.approx(r.total_return)
    assert output["symbols"]["TEST"]["max_drawdown"] == pytest.approx(r.max_drawdown)
    assert output["symbols"]["TEST"]["sharpe"] == pytest.approx(r.sharpe)
    assert output["symbols"]["TEST"]["sortino"] == pytest.approx(r.sortino)


def test_web_serves_equity_and_drawdown(tmp_path, monkeypatch):
    import asyncio
    from urllib.parse import urlsplit
    import web.app as web
    monkeypatch.setattr(web, "BACKTEST_OUTPUT_DIR", tmp_path)
    metrics = {"total_return": .1, "max_drawdown": .2, "cagr": .05}
    (tmp_path / "multi_factor_report.json").write_text(json.dumps({"symbols": {"TEST": metrics}}))
    (tmp_path / "equity_curve.json").write_text(json.dumps({"symbols": {"TEST": {"equity": [1, 1.1]}}}))
    async def get(url):
        path = urlsplit(url)
        messages = []
        complete = asyncio.Event()
        request_sent = False
        async def receive():
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await complete.wait()
            return {"type": "http.disconnect"}
        async def send(message):
            messages.append(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                complete.set()
        await web.app({"type": "http", "asgi": {"version": "3.0"},
                       "http_version": "1.1", "scheme": "http", "method": "GET",
                       "path": path.path, "raw_path": path.path.encode(),
                       "query_string": path.query.encode(), "headers": [(b"host", b"127.0.0.1")]}, receive, send)
        assert messages[0]["status"] == 200
        return b"".join(m.get("body", b"") for m in messages)

    index = asyncio.run(get("/"))
    assert b'/static/i18n.js' in index
    assert b'data-chart="drawdown"' in index
    catalog = asyncio.run(get("/static/i18n.js"))
    assert '"metric.drawdown": ["最大回撤", "Max drawdown"]'.encode() in catalog
    result = json.loads(asyncio.run(get("/api/backtest/report?symbol=TEST")))
    assert result["report"]["portfolio"]["max_drawdown"] == .2
    result = json.loads(asyncio.run(get("/api/backtest/equity?symbol=TEST")))
    assert result["data"]["symbols"]["TEST"]["equity"] == [1, 1.1]
