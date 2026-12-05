"""Small causal cross-sectional research protocol, separate from frozen AlphaGPT."""
from itertools import permutations

import numpy as np
import pandas as pd

from .data import validate_panel


def _rank(frame):
    """Same-date ranks; ties stay together, unavailable assets stay unavailable."""
    rank = frame.rank(axis=1, method="average", pct=True)
    return rank.sub(rank.mean(axis=1), axis=0)


def build_features(panel):
    validate_panel(panel)
    close = panel.close.where(panel.eligible)
    # The caller supplies the session calendar. An explicit missing row breaks
    # the entire rolling window; there is no pad/backfill or observed-clock jump.
    returns = close.div(close.shift(1)).sub(1)
    momentum = close.div(close.shift(20)).sub(1).where(close.rolling(21).count().eq(21))
    reversal = -close.div(close.shift(5)).sub(1).where(close.rolling(6).count().eq(6))
    volatility = -returns.rolling(20, min_periods=20).std(ddof=0)
    return {name: _rank(value) for name, value in
            (("momentum", momentum), ("reversal", reversal), ("low_volatility", volatility))}


def forward_returns(panel):
    """At signal t, labels mature at t+2; eligibility is known at signal time."""
    validate_panel(panel)
    return panel.open.shift(-2).div(panel.open.shift(-1)).sub(1).where(panel.eligible)


def symbolic_scores(tokens, features):
    """Vetted RPN grammar over named causal features, preserving NaN support.

    Historical StackVM output normalization and NaN-to-zero semantics are not
    suitable here. This independent interface deliberately does not reinterpret
    its token IDs, learned weights or frozen formulas.
    """
    if not isinstance(tokens, (list, tuple)) or not 1 <= len(tokens) <= 7 or not features:
        raise ValueError("A symbolic formula requires 1..7 tokens and named features")
    first = next(iter(features.values()))
    if any(not value.index.equals(first.index) or not value.columns.equals(first.columns)
           for value in features.values()):
        raise ValueError("Symbolic feature axes differ")
    stack = []
    for token in tokens:
        if not isinstance(token, str):
            raise ValueError("Symbolic tokens must be names, not legacy token IDs")
        if token in features:
            stack.append(features[token])
        elif token == "NEG" and stack:
            stack.append(-stack.pop())
        elif token in ("ADD", "SUB", "MUL") and len(stack) >= 2:
            right, left = stack.pop(), stack.pop()
            stack.append({"ADD": lambda: left + right, "SUB": lambda: left - right,
                          "MUL": lambda: left * right}[token]())
        else:
            raise ValueError(f"Invalid symbolic token or stack: {token}")
    if len(stack) != 1:
        raise ValueError("Formula must leave exactly one result")
    return stack[0].where(np.isfinite(stack[0]))


def evaluate_factor(scores, labels, *, min_assets=3, quantiles=3):
    """Daily Spearman IC and equal-weight quantile return diagnostics, no NAV."""
    if (not scores.index.equals(labels.index) or not scores.columns.equals(labels.columns)
            or min_assets < 2 or quantiles < 2):
        raise ValueError("Aligned scores/labels and valid evaluation settings required")
    daily = []
    for date, raw_score in scores.iterrows():
        raw_label = labels.loc[date]
        good = np.isfinite(raw_score) & np.isfinite(raw_label)
        x, y = raw_score[good], raw_label[good]
        ic, buckets, spread = None, [None] * quantiles, None
        if len(x) >= max(min_assets, quantiles):
            rx, ry = x.rank(method="average").to_numpy(), y.rank(method="average").to_numpy()
            rx, ry = rx - rx.mean(), ry - ry.mean()
            denominator = np.linalg.norm(rx) * np.linalg.norm(ry)
            if denominator > 1e-14:
                ic = float(np.clip(rx @ ry / denominator, -1, 1))
            # Equal-score assets stay in the same bucket, even if bins are empty.
            bucket = np.ceil(x.rank(method="average", pct=True) * quantiles).astype(int) - 1
            buckets = [float(y[bucket == k].mean()) if (bucket == k).any() else None
                       for k in range(quantiles)]
            if buckets[0] is not None and buckets[-1] is not None:
                spread = buckets[-1] - buckets[0]
        daily.append({"date": date.isoformat(), "assets": int(good.sum()), "rank_ic": ic,
                      "quantile_returns": buckets, "top_minus_bottom": spread})
    ics = np.array([row["rank_ic"] for row in daily if row["rank_ic"] is not None])
    spread = [row["top_minus_bottom"] for row in daily if row["top_minus_bottom"] is not None]
    sd = float(ics.std(ddof=1)) if len(ics) > 1 else 0.
    return {"status": "ok" if len(ics) else "unavailable_support_or_constant",
            "rank_ic": float(ics.mean()) if len(ics) else None,
            "icir": float(ics.mean() / sd) if sd > 1e-14 else None,
            "icir_convention": "mean daily Rank IC / sample standard deviation; not annualized",
            "observations": len(ics), "calendar_dates": len(scores),
            "quantile_mean_returns": [float(np.mean(v)) if (v := [r["quantile_returns"][k]
                for r in daily if r["quantile_returns"][k] is not None]) else None for k in range(quantiles)],
            "top_minus_bottom": float(np.mean(spread)) if spread else None,
            "scope": "Predictive diagnostics; uncosted quantile returns are not portfolio performance",
            "daily": daily}


def _fit_ridge(x, y, mask, alpha):
    rows = mask[:, None] & np.isfinite(y) & np.isfinite(x).all(axis=-1)
    features, labels = x[rows], y[rows]
    if len(labels) < max(10, 2 * x.shape[-1]):
        raise ValueError("Insufficient purged training observations for Ridge")
    mean_x, mean_y = features.mean(axis=0), float(labels.mean())
    centered = features - mean_x
    coefficient = np.linalg.solve(centered.T @ centered + alpha * np.eye(x.shape[-1]),
                                  centered.T @ (labels - mean_y))
    return coefficient, mean_y - mean_x @ coefficient, int(len(labels))


def _predict(x, coefficient, intercept, template):
    return pd.DataFrame(x @ coefficient + intercept, template.index, template.columns)


def run_research(panel, *, train_end, validation_end, seed=42):
    """Train/choose/refit on purged past labels, then report untouched test dates.

    Every returned score frame has the full input axes, with all pre-test rows
    NaN so an integrating backtest cannot accidentally trade in-sample scores.
    """
    validate_panel(panel)
    dates = panel.open.index
    train_end, validation_end = pd.Timestamp(train_end), pd.Timestamp(validation_end)
    if not dates[0] < train_end < validation_end < dates[-3]:
        raise ValueError("Ordered train/validation boundaries and at least three test dates required")
    features, labels = build_features(panel), forward_returns(panel)
    maturity = pd.Series(dates, index=dates).shift(-2)
    train = np.asarray((dates <= train_end) & (maturity <= train_end))
    validation = np.asarray((dates > train_end) & (dates <= validation_end) & (maturity <= validation_end))
    test = np.asarray(dates > validation_end)
    if train.sum() < 25 or validation.sum() < 5 or test.sum() < 5:
        raise ValueError("Need at least 25 train, 5 validation and 5 test signal dates after purging")
    names = list(features)
    x = np.stack([features[name].to_numpy() for name in names], axis=-1)
    y = labels.to_numpy()
    ridge_choices = []
    for alpha in (0.1, 1., 10.):
        coefficient, intercept, _ = _fit_ridge(x, y, train, alpha)
        score = _predict(x, coefficient, intercept, labels)
        evaluated = evaluate_factor(score.loc[validation], labels.loc[validation])
        if evaluated["rank_ic"] is not None:
            ridge_choices.append((evaluated["rank_ic"], alpha))
    if not ridge_choices:
        raise ValueError("No validation support for Ridge selection")
    _, alpha = max(ridge_choices, key=lambda item: (item[0], -item[1]))
    refit = np.asarray(maturity <= validation_end)
    coefficient, intercept, training_observations = _fit_ridge(x, y, refit, alpha)
    scores = {**features, "ridge": _predict(x, coefficient, intercept, labels)}

    candidates = [[name] for name in names] + [[name, "NEG"] for name in names]
    candidates += [[a, b, operation] for a, b in permutations(names, 2) for operation in ("ADD", "SUB", "MUL")]
    # ponytail: bounded 24-formula search for an engineering demo; use an explicit
    # metered source interface before scaling the proposal budget.
    rng = np.random.default_rng(seed)
    rng.shuffle(candidates)
    ranked = []
    for tokens in candidates:
        value = symbolic_scores(tokens, features)
        metric = evaluate_factor(value.loc[train], labels.loc[train])["rank_ic"]
        if metric is not None:
            ranked.append((metric, tokens, value))
    finalists = sorted(ranked, key=lambda row: row[0], reverse=True)[:6]
    validated = []
    for train_ic, tokens, value in finalists:
        validation_ic = evaluate_factor(value.loc[validation], labels.loc[validation])["rank_ic"]
        if validation_ic is not None:
            validated.append((validation_ic, train_ic, tokens, value))
    if not validated:
        raise ValueError("No train/validation support for symbolic discovery")
    validation_ic, train_ic, formula, scores["symbolic"] = max(validated, key=lambda row: row[0])
    scores = {name: value.where(pd.Series(test, index=dates), axis=0) for name, value in scores.items()}
    return {"scores": scores,
            "evaluation": {name: evaluate_factor(value.loc[test], labels.loc[test]) for name, value in scores.items()},
            "selection": {"train_end": train_end.isoformat(), "validation_end": validation_end.isoformat(),
                "test_start": dates[test][0].isoformat(), "seed": int(seed),
                "label": "next-open to following-open simple return; maturity t+2",
                "purged_train_dates": int(((dates <= train_end) & ~train).sum()),
                "purged_validation_dates": int(((dates > train_end) & (dates <= validation_end) & ~validation).sum()),
                "training_observations": training_observations, "feature_names": names,
                "ridge_alpha": alpha, "ridge_coefficients": coefficient.tolist(), "ridge_intercept": float(intercept),
                "ridge_refit": "all labels matured by validation_end; no test labels",
                "symbolic_formula": formula, "symbolic_candidates": len(candidates), "symbolic_finalists": len(finalists),
                "symbolic_train_rank_ic": float(train_ic), "symbolic_validation_rank_ic": float(validation_ic),
                "scope": "Synthetic engineering demonstration, not established economic superiority"}}
