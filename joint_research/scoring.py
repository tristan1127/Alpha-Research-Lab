"""Equal-asset exploratory reward. No prices, shares, dividends or account ledger."""
from __future__ import annotations

import math

import numpy as np
import torch

from .features import MaskedStackVM

INVALID_REWARD = -5.
REWARD_DEFAULTS = {"cost_bps": 3., "stability_penalty": 0., "min_observations": 128}


def aggregate(asset_rows, stability_penalty=0.):
    """Every roster member has exactly one vote, including unscorable members."""
    scores = np.array([r["score"] for r in asset_rows], dtype=float)
    if not len(scores) or not np.isfinite(scores).all() or stability_penalty < 0:
        raise ValueError("Finite scores on a nonempty frozen roster required")
    return float(scores.mean() - stability_penalty * scores.std(ddof=0))


def score_positions(position, valid, panel, config, *, series=None):
    """q[t] targets the next observed open; y[t] already ends at open[t+2].

    r[t] = q[t]*expm1(y[t]) - cost*|q[t]-q[t-1]|. Disjoint eligible runs
    start/end flat, charging entry and exit. This is a relative-return proxy:
    adjusted opens are not fills, costs are hypothetical, dividends are NOT added.
    """
    rows = []
    for i, symbol in enumerate(panel.symbols):
        eligible = panel.score_mask[i]
        n = int(eligible.sum())
        good = valid[i] & torch.isfinite(position[i])
        row = {"symbol": symbol, "observations": n, "score": INVALID_REWARD, "status": "insufficient_data"}
        if series is not None:
            # Align statistics by the actual label end date, not asset-local offsets.
            indices = torch.where(eligible)[0].numpy() + 2
            series[symbol] = {"dates": panel.dates[i, indices], "net": np.full(n, np.nan)}
        if n < config["min_observations"]:
            rows.append(row)
            continue
        if not bool(good[eligible].all()):
            row["status"] = "invalid_formula_on_common_panel"
            rows.append(row)
            continue
        # All candidates use the same eligible labels. No candidate-specific
        # dropping of bad dates and no reward-dependent deletion of assets.
        q = torch.where(eligible, position[i], 0.).double()
        prior = torch.nn.functional.pad(q[:-1], (1, 0))
        following = torch.nn.functional.pad(eligible[1:], (0, 1), value=False)
        turnover = (q - prior).abs()
        turnover += torch.where(eligible & ~following, q.abs(), 0.)
        y = torch.expm1(panel.labels[i][eligible].double())
        net = q[eligible] * y - config["cost_bps"] * 1e-4 * turnover[eligible]
        if series is not None:
            series[symbol]["net"] = net.numpy()
        vol = float(net.std(unbiased=False))
        # Saturation and a fixed volatility floor keep degenerate formulas finite.
        score = float(np.clip(math.sqrt(252) * float(net.mean()) / max(vol, 1e-6), -5., 5.))
        f = position[i][eligible].double()
        centered_f, centered_y = f - f.mean(), y - y.mean()
        denominator = float(centered_f.square().sum().sqrt() * centered_y.square().sum().sqrt())
        row.update(status="ok", score=score, mean_proxy_return=float(net.mean()),
                   proxy_volatility=vol, mean_exposure=float(q[eligible].mean()),
                   mean_abs_exposure=float(q[eligible].abs().mean()),
                   mean_turnover=float(turnover[eligible].mean()),
                   pearson_ic=float((centered_f * centered_y).sum()) / denominator if denominator > 1e-12 else 0.)
        rows.append(row)
    return rows


class JointScorer:
    def __init__(self, panels, config=None, *, cache=None, counters=None, retain_assets=True):
        self.panels = panels
        self.config = {**REWARD_DEFAULTS, **(config or {})}
        if set(self.config) != set(REWARD_DEFAULTS) or any(not math.isfinite(float(x)) for x in self.config.values()):
            raise ValueError("Unknown/nonfinite reward configuration")
        if self.config["cost_bps"] < 0 or self.config["stability_penalty"] < 0 or self.config["min_observations"] < 2:
            raise ValueError("Invalid cost, stability penalty or minimum observations")
        if not panels or len({p.stage for p in panels}) != 1:
            raise ValueError("Scorer cache must refer to one fixed stage/panel")
        self.vm = MaskedStackVM()
        self.retain_assets = retain_assets
        self.cache = cache if cache is not None else {}
        self.counters = counters if counters is not None else {}
        for name in ("scorer_calls", "cache_hits", "formula_asset_time", "token_asset_time", "valid_label_cells"):
            self.counters.setdefault(name, 0)

    @property
    def cells(self):
        return sum(p.cells for p in self.panels)

    @torch.no_grad()
    def score(self, formula):
        key = ",".join(map(str, formula))
        if key in self.cache:
            self.counters["cache_hits"] += 1
            return self.cache[key]
        self.counters["scorer_calls"] += 1
        rows = []
        for panel in self.panels:
            factor, valid = self.vm.execute(formula, panel)
            rows.extend(score_positions(torch.tanh(factor), valid, panel, self.config))
            self.counters["formula_asset_time"] += panel.cells
            self.counters["token_asset_time"] += len(formula) * panel.cells
            self.counters["valid_label_cells"] += int(panel.score_mask.sum())
        result = {"formula": list(formula), "reward": aggregate(rows, self.config["stability_penalty"]),
                  "scorer_call_index": self.counters["scorer_calls"],
                  "status": "ok" if all(r["status"] == "ok" for r in rows) else "partial_or_invalid",
                  "asset_count": len(rows), "scorable_assets": sum(r["status"] == "ok" for r in rows),
                  "exploratory_only": True}
        if self.retain_assets:
            result["assets"] = rows
        self.cache[key] = result
        return result

    @torch.no_grad()
    def ensemble(self, formulas):
        """Equal weights on bounded signals, then cost on the net position."""
        if not formulas or len({tuple(f) for f in formulas}) != len(formulas):
            raise ValueError("An ensemble requires distinct, nonempty formulas")
        rows, series = [], {}
        for panel in self.panels:
            position = torch.zeros_like(panel.labels)
            valid = torch.ones_like(panel.score_mask)
            for formula in formulas:
                factor, good = self.vm.execute(formula, panel)
                position += torch.tanh(factor) / len(formulas)
                valid &= good
                for key, value in (("ensemble_vm_calls", 1), ("ensemble_formula_asset_time", panel.cells),
                                   ("ensemble_token_asset_time", len(formula) * panel.cells)):
                    self.counters[key] = self.counters.get(key, 0) + value
            rows.extend(score_positions(position, valid, panel, self.config, series=series))
        return rows, series

    @torch.no_grad()
    def baselines(self, selected_formula=None):
        outputs = {n: [] for n in ("momentum20", "mean_reversion20", "fixed_long", "fixed_short", "flat")}
        if selected_formula is not None:
            outputs["equal_exposure"] = []
        for key in ("baseline_scorer_calls", "baseline_asset_time", "diagnostic_vm_calls", "diagnostic_formula_asset_time", "diagnostic_token_asset_time"):
            self.counters.setdefault(key, 0)
        self.counters["baseline_scorer_calls"] += len(outputs)
        for p in self.panels:
            self.counters["baseline_asset_time"] += len(outputs) * p.cells
            positions = {"momentum20": torch.sign(p.raw_returns), "mean_reversion20": -torch.sign(p.raw_returns),
                         "fixed_long": torch.ones_like(p.labels), "fixed_short": -torch.ones_like(p.labels),
                         "flat": torch.zeros_like(p.labels)}
            if selected_formula is not None:
                f, valid = self.vm.execute(selected_formula, p)
                self.counters["diagnostic_vm_calls"] += 1
                self.counters["diagnostic_formula_asset_time"] += p.cells
                self.counters["diagnostic_token_asset_time"] += len(selected_formula) * p.cells
                # Ex-post exposure-matched diagnostic, never selectable/tradable.
                q = torch.tanh(f)
                exposure = torch.where(p.score_mask & valid, q, 0.).sum(1) / p.score_mask.sum(1).clamp(min=1)
                exposure = exposure.masked_fill((p.score_mask & ~valid).any(1), float("nan"))
                positions["equal_exposure"] = exposure[:, None].expand_as(q)
            for name, q in positions.items():
                outputs[name].extend(score_positions(q, torch.isfinite(q), p, self.config))
        return {name: {"reward": aggregate(rows, self.config["stability_penalty"]), "assets": rows,
                       "diagnostic_only": name == "equal_exposure", "exploratory_only": True}
                for name, rows in outputs.items()}
