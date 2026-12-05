"""Masked signal anatomy, frozen ensembles and exploratory return attribution."""
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
import torch

from joint_research.features import FEATURE_IDS, MaskedStackVM
from joint_research.scoring import aggregate, INVALID_REWARD

LAYERS = ("raw", "normalized", "position", "net")


@torch.no_grad()
def layers(tokens, panel):
    # Observe the last operator on this VM instance; production execution and
    # normalization are unchanged. Raw values use the SAME final common support.
    vm, captured = MaskedStackVM(), []
    if tokens[-1] in FEATURE_IDS:
        captured.append(panel.values[:, FEATURE_IDS.index(tokens[-1])])
    else:
        operation = vm.op_map[tokens[-1]]
        def capture(*args):
            value = operation(*args)
            captured[:] = [value]
            return value
        vm.op_map[tokens[-1]] = capture
    normalized, valid = vm.execute(tokens, panel)
    mask = valid & panel.score_mask
    return {"raw": captured[0].masked_fill(~mask, float("nan")).numpy(),
            "normalized": normalized.masked_fill(~mask, float("nan")).numpy(),
            "position": torch.tanh(normalized).masked_fill(~mask, float("nan")).numpy()}


@dataclass
class Grid:
    symbols: list
    dates: np.ndarray
    eligible: np.ndarray
    labels: np.ndarray
    previous: np.ndarray
    exit: np.ndarray
    signal_dates: np.ndarray
    entry_dates: np.ndarray

    def subset(self, symbols):
        idx = [self.symbols.index(s) for s in symbols]
        return Grid(list(symbols), self.dates, *(getattr(self, k)[idx] for k in
                    ("eligible", "labels", "previous", "exit", "signal_dates", "entry_dates")))


def grid(panels):
    records = [(p, i, torch.where(p.score_mask[i])[0].numpy()) for p in panels for i in range(len(p.symbols))]
    dates = np.unique(np.concatenate([p.dates[i, idx + 2] for p, i, idx in records]))
    if not len(dates) or (dates >= "2024-01-01").any():
        raise ValueError("Empty or sealed scoring calendar")
    shape = (len(records), len(dates))
    out = Grid([p.symbols[i] for p, i, _ in records], dates, np.zeros(shape, bool),
               np.full(shape, np.nan), np.full(shape, -1, int), np.zeros(shape, bool),
               np.full(shape, "", dtype="U10"), np.full(shape, "", dtype="U10"))
    for a, (p, i, idx) in enumerate(records):
        cols = np.searchsorted(dates, p.dates[i, idx + 2])
        out.eligible[a, cols] = True
        out.labels[a, cols] = np.expm1(p.labels[i, idx].double().numpy())
        out.signal_dates[a, cols], out.entry_dates[a, cols] = p.dates[i, idx], p.dates[i, idx + 1]
        mask = p.score_mask[i].numpy()
        has_prior = (idx > 0) & mask[np.maximum(idx - 1, 0)]
        out.previous[a, cols[has_prior]] = np.searchsorted(dates, p.dates[i, idx[has_prior] + 1])
        out.exit[a, cols] = ~np.r_[mask[1:], False][idx]
    return out


def corr(x, y, minimum=2, rank=False):
    good = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[good].astype(float), np.asarray(y)[good].astype(float)
    n = len(x)
    if n < minimum:
        return None, n
    if rank:
        x, y = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    x, y = x - x.mean(), y - y.mean()
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    return (float(np.clip(x @ y / denominator, -1, 1)) if denominator > 1e-14 else None), n


def account(q, g, config):
    """Exact legacy common-mask/cost convention, including flat run boundaries."""
    q = np.asarray(q)
    if q.shape != g.labels.shape:
        raise ValueError("Position/grid axes differ")
    safe = np.where(g.eligible, q, 0.).astype(float)
    prior = np.take_along_axis(safe, g.previous.clip(min=0), axis=1)
    prior = np.where(g.previous >= 0, prior, 0.)
    turnover = np.abs(safe - prior) + np.where(g.exit, np.abs(safe), 0.)
    gross = safe * g.labels
    cost = config["cost_bps"] * 1e-4 * turnover
    net = gross - cost
    rows = []
    for a, symbol in enumerate(g.symbols):
        valid = g.eligible[a]
        n = int(valid.sum())
        status = "insufficient_data" if n < config["min_observations"] else (
            "ok" if np.isfinite(q[a, valid]).all() else "invalid_formula_on_common_panel")
        row = {"symbol": symbol, "observations": n, "status": status, "score": INVALID_REWARD}
        if status == "ok":
            r, pos, turn = net[a, valid], safe[a, valid], turnover[a, valid]
            row.update(score=float(np.clip(math.sqrt(252) * r.mean() / max(r.std(), 1e-6), -5, 5)),
                mean_net=float(r.mean()), mean_gross=float(gross[a, valid].mean()),
                mean_cost=float(cost[a, valid].mean()), mean_turnover=float(turn.mean()),
                mean_exposure=float(pos.mean()), mean_abs_exposure=float(np.abs(pos).mean()),
                long_fraction=float((pos > 0).mean()), short_fraction=float((pos < 0).mean()),
                flat_fraction=float((pos == 0).mean()),
                pearson_ic=corr(pos, g.labels[a, valid])[0], spearman_ic=corr(pos, g.labels[a, valid], rank=True)[0])
        else:
            net[a] = gross[a] = cost[a] = turnover[a] = np.nan
        rows.append(row)
    for x in (net, gross, cost, turnover):
        x[~g.eligible] = np.nan
    return {"rows": rows, "reward": aggregate(rows, config["stability_penalty"]),
            "net": net, "gross": gross, "cost": cost, "turnover": turnover}


def collect(formulas, panels, config):
    g = grid(panels)
    arrays = {k: np.full((len(formulas), *g.labels.shape), np.nan,
                         dtype=np.float64 if k == "net" else np.float32) for k in LAYERS}
    for f, formula in enumerate(formulas):
        offset = 0
        for p in panels:
            values = layers(formula, p)
            for i in range(len(p.symbols)):
                idx = torch.where(p.score_mask[i])[0].numpy()
                cols = np.searchsorted(g.dates, p.dates[i, idx + 2])
                for name, x in values.items():
                    arrays[name][f, offset + i, cols] = x[i, idx]
            offset += len(p.symbols)
        arrays["net"][f] = account(arrays["position"][f], g, config)["net"]
    return g, arrays


def clusters(matrix, threshold):
    """Connected components of |rho| >= threshold; includes chaining explicitly."""
    remaining, groups = set(range(len(matrix))), []
    while remaining:
        todo, component = [min(remaining)], []
        while todo:
            i = todo.pop()
            if i not in remaining:
                continue
            remaining.remove(i)
            component.append(i)
            todo.extend(j for j in sorted(remaining) if np.isfinite(matrix[i, j]) and abs(matrix[i, j]) >= threshold)
        groups.append(sorted(component))
    return groups


def spectrum(matrix):
    eigen = np.linalg.eigvalsh(matrix)
    if eigen.min(initial=0) < -1e-7:
        raise ValueError("Effective rank requires a PSD common-support matrix")
    eigen = eigen.clip(min=0)
    positive = eigen[eigen > 1e-12]
    weights = positive / positive.sum() if len(positive) else positive
    return {"eigenvalues": eigen.tolist(),
            "effective_rank": float(np.exp(-(weights * np.log(weights)).sum())) if len(weights) else 0.,
            "participation_rank": float(eigen.sum()**2 / (eigen @ eigen)) if eigen @ eigen > 0 else 0.}


def diversity(values, minimum=128, threshold=.9):
    x = np.asarray(values, float).reshape(len(values), -1)
    matrices, overlaps = {}, np.zeros((len(x), len(x)), int)
    identical = bool((np.isfinite(x) == np.isfinite(x[:1])).all())
    complete = np.isfinite(x).all(0)
    for method in ("pearson", "spearman"):
        matrix = np.full(overlaps.shape, np.nan)
        if identical:
            overlaps[:] = int(complete.sum())
            if complete.sum() >= minimum:
                z = x[:, complete]
                if method == 'spearman':
                    z = pd.DataFrame(z.T).rank().to_numpy().T
                z = z-z.mean(1, keepdims=True)
                norms = np.linalg.norm(z, axis=1)
                unit = np.divide(z, norms[:, None], out=np.zeros_like(z), where=norms[:, None] > 1e-14)
                matrix = (unit @ unit.T).clip(-1, 1)
                matrix[norms <= 1e-14, :] = np.nan
                matrix[:, norms <= 1e-14] = np.nan
        else:
            for i in range(len(x)):
                for j in range(i, len(x)):
                    value, n = corr(x[i], x[j], minimum, method == "spearman")
                    overlaps[i, j] = overlaps[j, i] = n
                    if value is not None:
                        matrix[i, j] = matrix[j, i] = value
        triangle = matrix[np.triu_indices(len(x), 1)]
        finite = triangle[np.isfinite(triangle)]
        z = x[:, complete]
        spec = {"status": "unavailable_insufficient_joint_support", "effective_rank": None,
                "joint_observations": int(complete.sum())}
        if complete.sum() >= minimum:
            if identical:
                spec.update(status="ok", constant_factors=int((~np.isfinite(np.diag(matrix))).sum()),
                            **spectrum(np.nan_to_num(matrix)))
            elif method == "spearman":
                z = pd.DataFrame(z.T).rank().to_numpy().T
            if not identical:
                centered = z - z.mean(1, keepdims=True)
                norms = np.linalg.norm(centered, axis=1)
                standardized = np.divide(centered, norms[:, None], out=np.zeros_like(centered), where=norms[:, None] > 1e-14)
                spec.update(status="ok", constant_factors=int((norms <= 1e-14).sum()),
                            **spectrum(standardized @ standardized.T))
        matrices[method] = {"matrix": matrix.tolist(), "mean_absolute_correlation": float(np.abs(finite).mean()) if len(finite) else None,
            "finite_pairs": len(finite), "expected_pairs": len(triangle), "spectrum": spec,
            "clusters": clusters(matrix, threshold), "undefined_pairs_are_not_independence": True}
    return {"overlaps": overlaps.tolist(), "identical_support": identical,
            "pooled_observation": "asset × label-end date on frozen mask; no fill",
            "spectral_support": "joint complete observations, constants contribute zero eigenvalues; never repair pairwise matrix",
            **matrices}


def subset_diversity(full, values, indices, minimum=128, threshold=.9):
    if not full['identical_support']:
        return diversity(values[indices], minimum, threshold)
    result = {k:v for k,v in full.items() if k not in ('pearson','spearman','overlaps')}
    result['overlaps'] = np.asarray(full['overlaps'])[np.ix_(indices,indices)].tolist()
    for method in ('pearson','spearman'):
        matrix = np.asarray(full[method]['matrix'], float)[np.ix_(indices,indices)]
        triangle = matrix[np.triu_indices(len(indices), 1)]
        finite = triangle[np.isfinite(triangle)]
        spec = dict(full[method]['spectrum'])
        if spec['status'] == 'ok':
            spec.update(constant_factors=int((~np.isfinite(np.diag(matrix))).sum()), **spectrum(np.nan_to_num(matrix)))
        result[method] = {'matrix':matrix.tolist(), 'mean_absolute_correlation':float(np.abs(finite).mean()) if len(finite) else None,
                          'finite_pairs':len(finite), 'expected_pairs':len(triangle), 'spectrum':spec,
                          'clusters':clusters(matrix,threshold), 'undefined_pairs_are_not_independence':True}
    return result


def choose(matrix, k, method):
    matrix = np.asarray(matrix, float)
    if method == "equal":
        chosen = list(range(min(k, len(matrix))))
        excluded = []
    else:
        valid = [i for i in range(len(matrix)) if np.isfinite(matrix[i, i])]
        excluded = [i for i in range(len(matrix)) if i not in valid]
        if method == "deduplicated":
            chosen = []
            for i in valid:
                if all(np.isfinite(matrix[i, j]) and abs(matrix[i, j]) < .9 for j in chosen):
                    chosen.append(i)
                    if len(chosen) == k:
                        break
        elif method == "cluster":
            sub = matrix[np.ix_(valid, valid)]
            if not np.isfinite(sub).all():
                return {"status": "unavailable_undefined_correlation", "indices": [], "required": k}
            chosen = sorted(min(valid[i] for i in group) for group in clusters(sub, .9))[:k]
        else:
            raise ValueError("Unknown ensemble method")
    return {"status": "ok" if len(chosen) == k else "unavailable_insufficient_candidates",
            "indices": chosen, "available": len(chosen), "required": k, "excluded_constant_or_unsupported": excluded,
            "weights": [1 / k] * k if len(chosen) == k else []}


def combine(values, indices):
    q = np.zeros_like(values[0])
    for i in indices:
        q += values[i] / len(indices)  # Match legacy float32 addition order.
    return q


def portfolio(values, g):
    # ponytail: strict fixed-roster complete dates; no invented cash returns or
    # dynamic reweighting. Add an execution calendar only with certified evidence.
    same_interval = (g.entry_dates == g.entry_dates[:1]).all(0) & (g.signal_dates == g.signal_dates[:1]).all(0)
    valid = np.isfinite(values).all(0) & g.eligible.all(0) & same_interval
    out = np.full(len(g.dates), np.nan)
    out[valid] = values[:, valid].mean(0)
    return out


def market_proxy(panels):
    g = grid(panels)
    values = portfolio(g.labels, g)
    return {"dates": g.dates, "values": values, "entry": g.entry_dates[0], "signal": g.signal_dates[0],
            "symbols": g.symbols, "complete_dates": int(np.isfinite(values).sum())}


def align_market(market, g):
    lookup = {d: i for i, d in enumerate(market["dates"])}
    result = np.full(g.labels.shape, np.nan)
    for j, day in enumerate(g.dates):
        i = lookup.get(day)
        if i is not None:
            valid = (g.entry_dates[:, j] == market["entry"][i]) & (g.signal_dates[:, j] == market["signal"][i])
            result[valid, j] = market["values"][i]
    return result


def beta_fit(values, market, minimum):
    good = np.isfinite(values) & np.isfinite(market)
    x, y = market[good], values[good]
    result = {"observations": len(x), "status": "unavailable", "beta": None, "intercept_daily": None, "r_squared": None}
    if len(x) >= minimum and x.var() > 1e-16:
        beta = float(((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean())**2).sum())
        residual = y - beta * x
        result.update(status="ok", beta=beta, intercept_daily=float(residual.mean()),
                      r_squared=float(1 - residual.var() / y.var()) if y.var() > 1e-16 else None)
    return result


def cross_section_ic(q, g, minimum_assets=5):
    records = []
    for j, day in enumerate(g.dates):
        good = g.eligible[:, j] & np.isfinite(q[:, j]) & np.isfinite(g.labels[:, j])
        intervals = set(zip(g.signal_dates[good, j], g.entry_dates[good, j]))
        value, n = corr(q[good, j], g.labels[good, j], minimum_assets, rank=True)
        status = "ok" if value is not None and len(intervals) == 1 else "unavailable_interval_or_support"
        records.append({"date": day, "assets": n, "rank_ic": value if status == "ok" else None, "status": status})
    finite = [r["rank_ic"] for r in records if r["status"] == "ok"]
    return {"mean_rank_ic": float(np.mean(finite)) if finite else None, "available_days": len(finite),
            "total_days": len(records), "daily": records, "diagnostic_only": True}


def regime_state(market, g, threshold=None, *, fit=True):
    series = pd.Series(market["values"], index=market["dates"])
    vol = series.rolling(20, min_periods=20).std(ddof=0)
    trend = series.rolling(20, min_periods=20).sum()
    v, t = np.full(len(g.dates), np.nan), np.full(len(g.dates), np.nan)
    for j in range(len(g.dates)):
        signals = g.signal_dates[:, j][g.eligible[:, j]]
        if len(signals) and len(set(signals)) == 1:
            i = np.searchsorted(market["dates"], signals[0], side="right") - 1
            if i >= 0:
                v[j], t[j] = vol.iloc[i], trend.iloc[i]
    if threshold is None and fit:
        threshold = float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else None
    labels = np.full(len(v), "unavailable", dtype="U16")
    if threshold is not None:
        valid = np.isfinite(v) & np.isfinite(t)
        for bull in (False, True):
            for high in (False, True):
                labels[valid & ((t >= 0) == bull) & ((v >= threshold) == high)] = (
                    ("bull" if bull else "bear") + ("_high" if high else "_low"))
    return threshold, labels


def return_summary(series):
    x = series[np.isfinite(series)]
    if not len(x):
        return {"observations": 0, "mean_daily": None, "annualized_mean": None, "sharpe": None, "compound_return": None}
    wealth = np.cumprod(1 + x)
    peaks = np.maximum.accumulate(np.r_[1., wealth])[1:]
    return {"observations": len(x), "mean_daily": float(x.mean()), "annualized_mean": float(252*x.mean()),
            "sharpe": float(np.sqrt(252)*x.mean()/x.std()) if x.std() > 1e-12 else None,
            "compound_return": float(wealth[-1]-1), "max_drawdown": float(np.min(wealth/peaks-1)),
            "path_scope": "complete observed dates only; gaps omitted, not an investable NAV"}


def attribution(q, g, config, market, fit=None, regime_threshold=None, *, freeze_regime=False, minimum_cross_section=5):
    result = account(q, g, config)
    m = align_market(market, g)
    proxy = portfolio(result["net"], g)
    mp = portfolio(m, g)
    current_fit = beta_fit(proxy, mp, config["min_observations"])
    fixed = fit if fit is not None else current_fit
    adjusted = proxy - fixed["beta"] * mp if fixed.get("beta") is not None else np.full_like(proxy, np.nan)
    threshold, regimes = regime_state(market, g, regime_threshold, fit=not freeze_regime)
    for a, row in enumerate(result["rows"]):
        row["ex_post_beta"] = beta_fit(result["net"][a], m[a], config["min_observations"])
    summary = {"reward": result["reward"], "assets": result["rows"], "portfolio": return_summary(proxy),
               "gross_portfolio": return_summary(portfolio(result["gross"], g)), "beta_fit": current_fit,
               "frozen_beta_fit": fixed, "market_adjusted": return_summary(adjusted),
               "cross_section_ic": cross_section_ic(q, g, minimum_cross_section), "regime_threshold": threshold,
               "regimes": {s: return_summary(np.where(regimes == s, proxy, np.nan))
                           for s in ("bull_low", "bull_high", "bear_low", "bear_high", "unavailable")}}
    return summary, {"net": proxy, "adjusted": adjusted}, result


def contributions(positions, indices, g, accounting):
    gross = positions[indices].astype(float) * g.labels[None] / len(indices)
    # Equal allocation of the net-position cost is an accounting convention,
    # not a marginal trading-cost estimate; components sum to portfolio net.
    components = gross - accounting["cost"][None] / len(indices)
    paths = np.array([portfolio(x, g) for x in components])
    total = portfolio(accounting["net"], g)
    good = np.isfinite(paths).all(0) & np.isfinite(total)
    result = {"cost_allocation": "equal among selected formulas after netting", "observations": int(good.sum()),
              "factor_mean_contributions": None, "factor_risk_contributions": None, "asset_risk_contributions": None}
    if good.sum() < 2:
        return result
    if total[good].var() <= 1e-16:
        result.update(status='unavailable_zero_portfolio_variance',
                      factor_mean_contributions=paths[:,good].mean(1).tolist())
        return result
    def risk(x, y):
        variance = y.var()
        return (x-x.mean(1, keepdims=True)) @ (y-y.mean()) / len(y) / variance
    factor_risk = risk(paths[:, good], total[good])
    asset_risk = risk(accounting["net"][:, good] / len(g.symbols), total[good])
    absolute = np.abs(factor_risk)
    asset_absolute = np.abs(asset_risk)
    result.update(factor_mean_contributions=paths[:, good].mean(1).tolist(),
                  factor_risk_contributions=factor_risk.tolist(), asset_risk_contributions=dict(zip(g.symbols, asset_risk.tolist())),
                  asset_mean_contributions=dict(zip(g.symbols,(accounting['net'][:,good].mean(1)/len(g.symbols)).tolist())),
                  asset_abs_risk_hhi=float((asset_absolute**2).sum()/asset_absolute.sum()**2) if asset_absolute.sum() else None,
                  factor_abs_risk_hhi=float((absolute**2).sum()/absolute.sum()**2) if absolute.sum() else None,
                  additivity_max_error=float(np.max(np.abs(paths[:, good].sum(0)-total[good]))))
    return result


def rank_moments(values):
    """Per-date sufficient statistics preserve all assets for Pearson rank bootstrap."""
    x = np.asarray(values, float)
    valid = np.isfinite(x).all(0)
    safe = np.where(valid[None], x, 0.)
    return {"n": valid.sum(0).astype(float), "sums": safe.sum(1),
            "cross": np.einsum('iat,jat->ijt', safe, safe, optimize=True)}
