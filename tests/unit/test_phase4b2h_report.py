"""Risk endpoints reproduce the account time series."""
import numpy as np
import pytest

from backtest_viz.metrics import performance_metrics
from legacy.research.phase4b2h_report import risk, time_indices, time_risk


def test_replay_bootstrap_contains_entry_fee_once_and_recomputes_drawdown():
    after_entry = np.log1p(np.array([[.20, -.02, .05, -.06, 0., -.01],
                                     [.00, .01, -.09, .07, 0., .01]]))
    entry = np.log1p(np.array([-.02, -.01]))
    obs = risk(after_entry, entry)
    for trace, fee, values in zip(after_entry, entry, obs, strict=True):
        realized = performance_metrics(np.expm1(np.r_[fee, trace]))
        assert values[2] == pytest.approx(realized["max_drawdown"])
        assert values[0] == pytest.approx(252 * np.log1p(realized["total_return"]) / trace.size)
    indices = time_indices(6, 20, "2022")[:4]
    result = time_risk(after_entry, entry, indices)
    for selectors, row in zip(indices, result, strict=True):
        expected = []
        for trace, fee in zip(after_entry, entry, strict=True):
            daily = np.expm1(trace[selectors])
            daily[0] = (1 + daily[0]) * np.exp(fee) - 1
            expected.append([
                252 * np.log1p(daily).mean(), np.sqrt(252) * daily.mean() / daily.std(),
                performance_metrics(np.expm1(np.r_[fee, trace[selectors]]))["max_drawdown"],
            ])
        assert row == pytest.approx(np.mean(expected, axis=0))
