"""Synthetic causal/support/selection checks for the V1 research contract."""
import json

import numpy as np
import pandas as pd
import pytest

from research_platform.data import Panel, load_csv, make_synthetic_panel, save_csv
from research_platform.cross_section import (
    build_features, evaluate_factor, forward_returns, run_research, symbolic_scores,
)


def test_ingestion_round_trip_and_rejections(tmp_path):
    panel = make_synthetic_panel(periods=90, assets=4)
    path = tmp_path / "synthetic.csv"
    panel.open.iloc[10, 1] = np.nan
    save_csv(panel, path)
    restored = load_csv(path, provenance="synthetic fixture")
    np.testing.assert_allclose(restored.open, panel.open, rtol=1e-14, equal_nan=True)
    np.testing.assert_array_equal(restored.eligible, panel.eligible)
    with pytest.raises(ValueError, match="Eligibility"):
        Panel(panel.open, panel.close, panel.eligible.astype(int))
    with pytest.raises(ValueError, match="axes"):
        Panel(panel.open, panel.close.iloc[::-1], panel.eligible)
    broken = panel.open.copy()
    broken.iloc[0, 0] = -1
    with pytest.raises(ValueError, match="Prices"):
        Panel(broken, panel.close, panel.eligible)
    frame = pd.read_csv(path)
    pd.concat([frame, frame.iloc[:1]]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        load_csv(path, provenance="synthetic fixture")


def test_features_are_prefix_causal_and_missing_windows_stay_missing():
    panel = make_synthetic_panel(periods=100, assets=4)
    expected = build_features(panel)
    shortened = Panel(panel.open.iloc[:65], panel.close.iloc[:65], panel.eligible.iloc[:65])
    for name, value in build_features(shortened).items():
        pd.testing.assert_frame_equal(value, expected[name].iloc[:65])
    panel.close.iloc[45, 0] = np.nan
    panel.eligible.iloc[52, 1] = False
    actual = build_features(panel)
    for name in ("momentum", "low_volatility"):
        assert actual[name].iloc[45:66, 0].isna().all()
        assert actual[name].iloc[52:73, 1].isna().all()
    assert actual["reversal"].iloc[45:51, 0].isna().all()


def test_labels_exact_next_open_and_no_gap_fill():
    panel = make_synthetic_panel(periods=60, assets=3)
    panel.open.iloc[:5, 0] = [100, 110, 121, np.nan, 130]
    label = forward_returns(panel)
    assert label.iloc[0, 0] == pytest.approx(.1)
    assert np.isnan(label.iloc[1, 0]) and np.isnan(label.iloc[2, 0])
    assert label.iloc[-2:].isna().all().all()
    panel.eligible.iloc[0, 0] = False
    assert np.isnan(forward_returns(panel).iloc[0, 0])


def test_rank_ic_ties_quantiles_and_symbolic_support():
    index = pd.bdate_range("2020-01-01", periods=3)
    score = pd.DataFrame([[1, 2, 3, 4], [4, 3, 2, 1], [1, 1, 1, 1]], index=index)
    label = pd.DataFrame([[.1, .2, .3, .4]] * 3, index=index)
    result = evaluate_factor(score, label, quantiles=2)
    assert result["observations"] == 2
    assert result["rank_ic"] == pytest.approx(0)
    assert result["daily"][0]["top_minus_bottom"] == pytest.approx(.2)
    assert result["daily"][2]["rank_ic"] is None
    assert result["daily"][2]["top_minus_bottom"] is None
    score.iloc[1, 0] = np.nan
    symbolic = symbolic_scores(["x", "y", "SUB", "NEG"], {"x": score, "y": label})
    pd.testing.assert_frame_equal(symbolic, label - score)
    with pytest.raises(ValueError, match="Invalid"):
        symbolic_scores(["x", "DIV"], {"x": score})
    json.dumps(result, allow_nan=False)


def test_purged_selection_is_unchanged_by_test_prices():
    panel = make_synthetic_panel(seed=8, periods=180, assets=6)
    train_end, validation_end = panel.open.index[89], panel.open.index[134]
    first = run_research(panel, train_end=train_end, validation_end=validation_end, seed=8)
    assert first["selection"]["purged_train_dates"] == 2
    assert first["selection"]["purged_validation_dates"] == 2
    assert first["selection"]["symbolic_candidates"] == 24
    for score in first["scores"].values():
        assert score.loc[:validation_end].isna().all().all()
        assert score.loc[panel.open.index[135]:].notna().any().any()
    panel.open.iloc[135:] *= np.linspace(.1, 5, 45)[:, None]
    panel.close.iloc[135:] *= np.linspace(5, .1, 45)[:, None]
    second = run_research(panel, train_end=train_end, validation_end=validation_end, seed=8)
    assert first["selection"] == second["selection"]
    json.dumps({"selection": first["selection"], "evaluation": first["evaluation"]}, allow_nan=False)
