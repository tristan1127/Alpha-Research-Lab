"""Paired inference keeps correlated assets on the same sampled calendar."""
import numpy as np
import pytest

from legacy.research.phase4b2g_report import paired_delta


def test_synchronous_time_bootstrap_and_paired_seed_bootstrap():
    rng = np.random.default_rng(123)
    delta = rng.normal(0.0001, 0.004, size=(2, 10, 75))

    def accounts(paths):
        return [[{"holding_returns": np.expm1(row).tolist(),
                  "metrics": {"total_return": float(np.expm1(row.sum()))}}
                 for row in asset] for asset in paths]

    cash = accounts(np.zeros_like(delta))
    result = paired_delta(accounts(delta), cash)
    seeds = delta.mean(axis=(0, 2)) * 252
    seed_draws = np.random.default_rng(421).integers(len(seeds), size=(10_000, len(seeds)))
    starts = np.random.default_rng(420).integers(75, size=(2_000, 4))
    time_samples = []
    for draw in starts:
        common_days = [(start + i) % 75 for start in draw for i in range(20)][:75]
        time_samples.append(delta[:, :, common_days].sum(axis=2).mean() * (252 / 75))

    assert result["mean"] == pytest.approx(252 * delta.mean())
    assert result["ci95_seed"] == pytest.approx(np.quantile(seeds[seed_draws].mean(axis=1), [.025, .975]))
    assert result["ci95_time"] == pytest.approx(np.quantile(time_samples, [.025, .975]))
    hedged = paired_delta(accounts(np.stack([delta[0], -delta[0]])), cash)
    assert hedged["ci95_time"] == pytest.approx([0., 0.], abs=1e-14)


def test_probe_report_uses_token_weighted_entropy():
    from legacy.research.phase4b2g_report import probe_summary

    rows = [
        {"status": "const", "formula": [1, 2], "original": -2., "exact": -2.,
         "entropy_by_token": [{"raw_entropy": .1, "max_entropy": .5}, {"raw_entropy": .8, "max_entropy": 1.}]},
        {"status": "const", "formula": [2, 3], "original": -2., "exact": -2.,
         "entropy_by_token": [{"raw_entropy": .9, "max_entropy": 1.5}]},
    ]
    summary = probe_summary(rows)
    assert summary["entropy_fraction"] == pytest.approx(.6)
    assert summary["draws"] == 2
