"""Fixed candidate selection and Long/Cash ensemble settlement for Phase 4B-2H."""
from collections import Counter
from itertools import combinations

import numpy as np
import torch

from studies import alphagpt_pilot as pilot
from studies import baseline_research as baseline
from backtest_viz.engine import BacktestEngine
from model_core.vocab import FORMULA_VOCAB
from model_core.vm import StackVM
from studies.phase4b2g import strategy_weights
from studies.spy_reward_alignment import RATE, RATES, account_record, evaluation_inputs

SIZES = (1, 5, 20)
MAX_CORRELATION = .8
CLASSICAL = ("cash", "buy_and_hold", "momentum_20", "mean_reversion_sma_20", "weight_25", "weight_50")
MATCHES = ("A.orig1", "A.orig20", "A.rob20", "A.div20")
COMMUTATIVE = {"ADD", "MUL", "MIN", "MAX", "AND", "OR"}


def net_log_many(weights, opens, rate=RATE):
    """Cash/units ledger log terminal wealth, vectorized across price-only accounts.

    At each open, wealth first grows at the previous target; the current
    trade then solves the same post-cost target equation as BacktestEngine.
    The first open enters and the last open liquidates.
    """
    w = np.asarray(weights, dtype=np.float64)
    p = np.asarray(opens, dtype=np.float64)
    if (w.ndim != 2 or p.ndim != 1 or p.size != w.shape[1] + 1 or p.size < 2
            or not np.isfinite(w).all() or not np.isfinite(p).all() or (p <= 0).any()
            or (w < 0).any() or (w > 1).any() or not 0 <= rate < 1):
        raise ValueError("Invalid aligned open prices, Long/Cash targets or rate")
    px = p[1:] / p[:-1]
    gain = 1 + w * (px - 1)
    before_target = np.column_stack((np.zeros(len(w)), w * px / gain))
    target = np.column_stack((w, np.zeros(len(w))))
    side = np.sign(target - before_target)
    logs = np.log(gain).sum(axis=1) + (
        np.log1p(rate * side * before_target) - np.log1p(rate * side * target)
    ).sum(axis=1)
    if not np.isfinite(logs).all():
        raise ValueError("Nonfinite vectorized ledger")
    return logs


def signature(tokens, vm):
    stack = []
    for token in tokens:
        if token < vm.feat_offset:
            stack.append((token,))
            continue
        arity = vm.arity_map[token]
        children = stack[-arity:]
        del stack[-arity:]
        if FORMULA_VOCAB.operator_names[token - vm.feat_offset] in COMMUTATIVE:
            children.sort()
        stack.append((token, *children))
    value, = stack
    return value


def normalized_paths(weights):
    values = np.asarray(weights, dtype=np.float64)
    centered = values - values.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    varies = np.ptp(values, axis=1) > 1e-12
    return np.divide(centered, norms[:, None], where=varies[:, None], out=np.zeros_like(centered)), ~varies


def correlation_rows(unit, constant, index, other):
    values = np.clip(unit[other] @ unit[index], -1, 1)
    # Two constant allocations share the same timing. A constant has no
    # timing variation to correlate with a varying path.
    return np.where(constant[index] & constant[other], 1., values)


def diversity(order, tokens, paths, vm):
    unit, constant = normalized_paths(paths)
    chosen, seen_syntax, seen_paths, counts = [], set(), set(), Counter()
    for i in order:
        syntax = signature(tokens[i], vm)
        path = paths[i].tobytes()
        if syntax in seen_syntax or path in seen_paths:
            counts["duplicate"] += 1
            continue
        seen_syntax.add(syntax)
        seen_paths.add(path)
        if chosen and (np.abs(correlation_rows(unit, constant, i, chosen)) > MAX_CORRELATION).any():
            counts["correlated"] += 1
            continue
        chosen.append(i)
        if len(chosen) == 20:
            break
    return chosen, dict(counts)


def member_stats(paths):
    unit, constant = normalized_paths(paths)
    pairs = [float(correlation_rows(unit, constant, i, [j])[0]) for i, j in combinations(range(len(unit)), 2)]
    absolute = float(np.mean(np.abs(pairs))) if pairs else 0.
    return {"members": len(unit), "unique_paths": len({row.tobytes() for row in paths}),
            "mean_corr": float(np.mean(pairs)) if pairs else 0., "mean_abs_corr": absolute,
            "max_abs_corr": max(map(abs, pairs), default=0.),
            "effective_members": len(unit) / (1 + (len(unit) - 1) * absolute)}


def select(raw, window, pools, *, legacy=None, cache=None):
    series, features = evaluation_inputs(raw)
    vm = StackVM()
    lo, hi = window["signal_start"], window["signal_stop"]
    price = series["open"].numpy()[lo + 1:hi + 2]
    unique = {} if cache is None else cache
    for tokens in dict.fromkeys(tuple(row["formula"]) for rows in pools.values() for row in rows):
        if tokens not in unique:
            unique[tokens] = strategy_weights(vm, features, tokens)[lo:hi].copy()
    blocks = [block for block in np.array_split(np.arange(hi - lo), 3)]
    variants, summaries = {}, {}
    for arm, rows in pools.items():
        tokens = [tuple(row["formula"]) for row in rows]
        paths = np.stack([unique[t] for t in tokens])
        exposure = np.asarray([row["scores"]["exposure"] for row in rows])
        attempts = np.asarray([row["attempt"] for row in rows])
        gross = net_log_many(paths, price)
        excess = np.stack([
            (net_log_many(paths[:, block], price[block[0]:block[-1] + 2])
             - net_log_many(np.broadcast_to(exposure[:, None], (len(rows), len(block))),
                            price[block[0]:block[-1] + 2])) * 252 / len(block)
            for block in blocks
        ], axis=1)
        robust = excess.mean(axis=1) - excess.std(axis=1)
        ordinary_order = np.lexsort((attempts, -gross)).tolist()
        if legacy and arm in legacy:
            saved = legacy[arm]
            lookup = {t: i for i, t in enumerate(tokens)}
            original = [lookup[tuple(row["formula"])] for row in saved[:20]]
            expected = [row["metrics"]["total_return"] for row in saved[:20]]
            if not np.allclose(np.expm1(gross[original]), expected, atol=5e-12, rtol=1e-10):
                raise ValueError("Selection ledger does not reproduce the historical ranking scores")
            if not np.allclose(gross[ordinary_order[:20]], gross[original], atol=5e-12, rtol=1e-10):
                raise ValueError("Historical Top-20 disagrees with exact Selection ledger")
            ordinary_order = original
        robust_order = np.lexsort((attempts, -robust)).tolist()
        diverse, skipped = diversity(robust_order, tokens, paths, vm)
        selected = {f"{method}{size}": order[:size]
                    for method, order in (("orig", ordinary_order), ("rob", robust_order))
                    for size in SIZES}
        if any(len(order) < int(key.removeprefix("orig").removeprefix("rob")) for key, order in selected.items()):
            raise ValueError("Insufficient successful candidates for registered Top-K")
        selected["div20"] = diverse
        summaries[arm] = {"successful": len(rows), "diversity_skips": skipped,
                          "training_attempts": [int(attempt) for attempt in attempts]}
        for method, picked in selected.items():
            members = [{"formula": tokens[i], "attempt": int(attempts[i]),
                        "training_reward": rows[i]["training_reward"], "training_exposure": float(exposure[i]),
                        "selection_net_log": float(gross[i]), "robust_score": float(robust[i]),
                        "block_excess_annual_log": excess[i].tolist()} for i in picked]
            variants[f"{arm}.{method}"] = {
                "members": members, "weight": 1 / len(members),
                "training_exposure": float(exposure[picked].mean()), "selection_diversity": member_stats(paths[picked]),
                "selection_net_log": float(net_log_many(
                    paths[picked].mean(axis=0, dtype=np.float64)[None], price,
                )[0]),
            }
    return {"variants": variants, "candidate_counts": summaries,
            "blocks": [[int(lo + b[0]), int(lo + b[-1] + 1)] for b in blocks]}


def classical(close):
    paths = baseline.classical_weights(close)
    paths.update(weight_25=np.full(len(close), .25), weight_50=np.full(len(close), .50))
    return paths


def positions(raw, variants):
    series, features = evaluation_inputs(raw)
    vm = StackVM()
    tokens = dict.fromkeys(tuple(member["formula"]) for variant in variants.values() for member in variant["members"])
    for key in tokens:
        tokens[key] = strategy_weights(vm, features, key)
    return series, {name: np.stack([tokens[tuple(m["formula"])] for m in row["members"]])
                    for name, row in variants.items()}


def target_training_exposure(raw, window, variants):
    _, path = positions(raw, variants)
    lo, hi = window["signal_start"], window["signal_stop"]
    return {name: float(weights[:, lo:hi].mean(dtype=np.float64)) for name, weights in path.items()}


def evaluate(raw, window, variants, symbol, *, include_classical, matching=None):
    series, paths = positions(raw, variants)
    lo, hi = window["signal_start"], window["signal_stop"]
    times = series["time"][lo + 1:hi + 2].tolist()
    target = {key: weights.mean(axis=0, dtype=np.float64) for key, weights in paths.items()}
    members = {key: member_stats(weights[:, lo:hi]) for key, weights in paths.items()}
    for key in MATCHES:
        exposure = variants[key]["training_exposure"] if matching is None else matching[key]
        target[f"match.{key}"] = np.full(len(series["close"]), exposure)
    # Diagnostic only: lever neither strategy. Set both realized average weights
    # to their smaller value to isolate differences in target timing.
    a, b = (target[key][lo:hi].mean() for key in ("A.orig1", "A.orig20"))
    for key, weight in zip(("A.orig1", "A.orig20"), (a, b), strict=True):
        target[f"equal.{key}"] = target[key] * (min(a, b) / weight if weight else 0.)
    if include_classical:
        target.update(classical(series["close"].numpy()))

    def account(engine, weights):
        raw_account = pilot._ledger_result(engine, series, window, torch.zeros_like(series["close"]),
                                           weights=weights, symbol=symbol)
        record = account_record(raw_account)
        return {"metrics": record["metrics"], "holding_returns": record["holding_returns"],
                "entry_log": float(np.log(raw_account.equity[0]))}

    result = {}
    for rate in RATES:
        ledger = BacktestEngine([], rate)
        result[str(rate)] = {key: account(ledger, weights) for key, weights in target.items()
                             if rate == RATE or not key.startswith("equal.")}
    return {"open_times": times, "members": members, "accounts": result}
