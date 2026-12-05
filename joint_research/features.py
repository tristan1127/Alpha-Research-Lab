"""Explicit relative Panel → masked StackVM bridge, independent of asset batches."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from data_pipeline.sources.datasets import checked_manifest, load_panel
from model_core.features import _FEATURE_DEFS
from model_core.vm import StackVM
from model_core.vocab import FORMULA_VOCAB

FEATURE_VERSION = "joint_relative_ohlc_v1"
FEATURES = ("RET", "RET5", "RET20", "RVOL", "HL_RANGE", "PRESSURE", "GK_VOL", "PARKINSON_VOL")
FEATURE_IDS = tuple(FORMULA_VOCAB.feature_names.index(n) for n in FEATURES)
FEATURE_WINDOW, FEATURE_MIN = 200, 160
OUTPUT_WINDOW, OUTPUT_MIN = 500, 250
STAGE_END = {"training": "2017-12-31", "selection": "2020-12-31", "development": "2023-12-31"}
STAGE_START = {"training": "1600-01-01", "selection": "2018-01-01", "development": "2021-01-01"}

# Explicit review of every old feature. A registry addition fails closed.
_REVIEW_GROUPS = {
    "absolute scale or non-linear transform of dimensional input": "ATR MACD_HIST AMIHUD_ILLIQ KYLE_LAMBDA SAR_DIST",
    "cross-sectional membership/calendar semantics deferred to Phase 5B": "REL_RET5 REL_RET20 REL_VOL CS_RANK_RET5 CS_ZSCORE_RET20",
    "adjusted volume interpretation and missing-window audit pending": "VOL_RATIO VOL_Z PV_CORR VWAP_DEV OBV_SLOPE MFI14 CMF_20 AD_LINE_SLOPE",
    "recursive state/reset/context audit pending": "EMA_RATIO_12_26 TRIX_15 PPO TRIX_SIGNAL KELTNER_POS_20 SUPERTREND_DIR",
    "relative candidate; legacy zero-fill/epsilon/window semantics not certified": "MA_DIFF SLOPE20 VOL_REGIME DEV DEV60 RSI14 AC1 BOLL_POS BOLL_WIDTH CCI_14 ROC_12 TYPICAL_DEV TREND_STRENGTH_50 PRICE_POS_50 ULT_OSC RET_ACCEL RS_VOL STOCH_K_14 STOCH_D_3 AROON_OSC_25 DMI_ADX_14 DMI_DIFF_14 DONCHIAN_POS_20 ICHIMOKU_KIJUN_DEV ICHIMOKU_TENKAN_DEV ROLL_SKEW_20 ROLL_KURT_20 HURST_50 FRACTAL_DIM_30 AC2 RET_ENTROPY_20",
    "legacy Williams R sign/clipping requires separate repair": "WILLR_14",
    "legacy approximation is not the named Yang-Zhang estimator": "YANG_ZHANG_VOL",
}
FEATURE_REVIEW = {n: {"allowed": False, "reason": reason}
                  for reason, names in _REVIEW_GROUPS.items() for n in names.split()}
FEATURE_REVIEW.update({n: {"allowed": True, "reason": FEATURE_VERSION} for n in FEATURES})
if set(FEATURE_REVIEW) != {n for n, _, _ in _FEATURE_DEFS}:
    raise ValueError("Review every legacy feature before changing the joint vocabulary")

# Maximum backward dependency, in the asset's observed sessions. Reuse the actual
# StackVM operators; no new operator IDs or silent normalization changes in legacy VM.
OP_HISTORY = {n: 0 for n in "ADD SUB MUL DIV NEG ABS SIGN GATE SIGNED_POWER_2 MIN MAX POWER SIGNED_LOG SQRT CLIP SIGMOID TANH_SQUASH IF_GT".split()}
OP_HISTORY.update({n: 1 for n in ("DELAY1", "DELTA")})
OP_HISTORY.update({n: 2 for n in ("DECAY", "MAX3", "WMA")})
OP_HISTORY.update({"DELAY4": 4, "DELTA_5": 5, "MOMENTUM_5": 19, "MOMENTUM_10": 19, "WINSORIZE": 19})
for _prefix, _windows in {"TS_MEAN": (5, 10, 20), "TS_STD": (5, 10, 20), "TS_RANK": (5, 10, 20),
                          "TS_CORR": (10,), "TS_MAX": (10, 20), "TS_MIN": (10, 20),
                          "TS_QUANTILE": (10,), "TS_SKEW": (10,), "TS_ARG_MAX": (5,), "TS_ARG_MIN": (5,),
                          "DECAY_LINEAR": (5,), "COVARIANCE": (10,), "PRODUCT": (5,),
                          "TS_DECAY_EXP": (5,), "TS_SUM": (5, 10, 20), "TS_ZSCORE": (10, 20)}.items():
    OP_HISTORY.update({f"{_prefix}_{w}": w - 1 for w in _windows})
BLOCKED_OPS = {n: "unbounded historical state; no finite rolling context" for n in ("JUMP", "SCALE", "EMA_5", "EMA_20")}
BLOCKED_OPS.update({n: "cross-sectional batch dependence; Phase 5B deferred" for n in ("CS_RANK", "CS_SCALE", "CS_NEUTRALIZE")})
if set(OP_HISTORY) | set(BLOCKED_OPS) != set(FORMULA_VOCAB.operator_names):
    raise ValueError("Review every operator before changing the joint vocabulary")
ALLOWED_IDS = FEATURE_IDS + tuple(FORMULA_VOCAB.token_names.index(n) for n in OP_HISTORY)


def rolling_sum(x, window):
    s = torch.nn.functional.pad(x.cumsum(-1), (1, 0))
    out = s[..., 1:].clone()
    out[..., window:] -= s[..., 1:-window]
    return out


def rolling_all(mask, window):
    return rolling_sum(mask.to(torch.int64), window) == window


def normalize(x, mask, window=OUTPUT_WINDOW, minimum=OUTPUT_MIN, clip=3.):
    """Causal masked population z-score. Arithmetic zeros never enter the count."""
    mask = mask & torch.isfinite(x)
    safe = torch.where(mask, x, 0.).double()
    count = rolling_sum(mask.double(), window)
    mean = rolling_sum(safe, window) / count.clamp(min=1)
    variance = (rolling_sum(safe.square(), window) / count.clamp(min=1) - mean.square()).clamp(min=0)
    valid = mask & (count >= minimum)
    valid[..., :window - 1] = False
    out = ((safe - mean) / variance.sqrt().clamp(min=1e-8)).clamp(-clip, clip).float()
    return out.masked_fill(~valid, float("nan")), valid


@dataclass
class JointPanel:
    symbols: tuple[str, ...]
    dates: np.ndarray                 # [Asset, observed Time]; empty at trailing padding
    values: torch.Tensor              # [Asset, approved Feature, observed Time]
    valid: torch.Tensor
    score_mask: torch.Tensor          # fixed across candidates, not chosen by their outputs
    labels: torch.Tensor              # already-forward log(O[t+2]/O[t+1])
    raw_returns: torch.Tensor         # unnormalized 20-observation momentum baseline
    stage: str

    @property
    def cells(self):
        return self.values.shape[0] * self.values.shape[2]


def bridge(panel, *, stage, formula_length=8):
    """Phase 4C A×T×5 → A×8×T, retaining each asset's own observed clock.

    Missing union-calendar dates remain absent, never forward-filled. Gaps >7 days
    break relative features/labels; shorter gaps are an uncertified observed-session
    proxy. Padding at the END is invalid. This makes asset batch boundaries irrelevant.
    """
    if stage not in STAGE_END or not 1 <= formula_length <= 8:
        raise ValueError("Explicit historical stage and formula length 1..8 required")
    if panel["features"] != [f"{n}_relative" for n in ("open", "high", "low", "close", "volume")]:
        raise ValueError("Bridge requires Phase 4C relative OHLCV, never absolute/native prices")
    dates = np.asarray(panel["dates"])
    if len(dates) == 0 or np.any(dates[1:] <= dates[:-1]) or dates[-1] > STAGE_END[stage]:
        raise ValueError("Unordered dates, wrong stage or sealed data")
    a, t, f = panel["values"].shape
    if (a, t, f) != (len(panel["symbols"]), len(dates), 5):
        raise ValueError("Panel axes must be Asset, Time, OHLCV")
    size = max(int(m.sum()) for m in panel["calendar_mask"])
    if not size:
        raise ValueError("No observed sessions")
    values = np.full((a, len(FEATURES), size), np.nan, np.float32)
    local_dates = np.full((a, size), "", dtype="U10")
    labels = np.full((a, size), np.nan, np.float32)
    masks = np.zeros((a, size), bool)
    momentum = np.full((a, size), np.nan, np.float32)
    for i in range(a):
        loc = np.flatnonzero(panel["calendar_mask"][i])
        n = len(loc)
        if not n:
            continue
        d = dates[loc]
        rel = panel["values"][i, loc].astype(np.float64).copy()
        valid = panel["valid_mask"][i, loc] & np.isfinite(rel)
        member = panel["membership_mask"][i, loc].astype(bool)
        # Earlier pre-membership observations may supply context; observations
        # after an explicit exit cannot leak into a later re-entry's features.
        exited = np.maximum.accumulate(member) & ~member
        gaps = np.r_[False, np.diff(d.astype("datetime64[D]")).astype(int) > 7]
        # The first re-entry ratio still references the preceding inactive close.
        # Exclude that dependency too; initial pre-membership context is allowed.
        valid[exited | np.r_[False, exited[:-1]] | gaps] = False
        rel[~valid] = np.nan
        o, h, l, c = (pd.Series(rel[:, j] + 1) for j in range(4))
        domain = (o > 0) & (l > 0) & (c > 0) & (h >= np.maximum(o, c)) & (l <= np.minimum(o, c))
        o, h, l, c = (x.where(domain) for x in (o, h, l, c))
        ret = np.log(c)
        pressure = ((c - o) / (h - l)).where(h != l, 0.).where(domain)
        raw = [ret, ret.rolling(5).sum(), ret.rolling(20).sum(), ret.rolling(20).std(ddof=0),
               (h - l) / c, pressure,
               (0.5 * np.log(h / l)**2 - (2 * np.log(2) - 1) * np.log(c / o)**2).clip(lower=0).rolling(20).mean().pow(.5),
               (np.log(h / l)**2 / (4 * np.log(2))).rolling(20).mean().pow(.5)]
        x = torch.from_numpy(np.stack([s.to_numpy() for s in raw])).float()
        normalized, _ = normalize(x, torch.isfinite(x), FEATURE_WINDOW, FEATURE_MIN, 5.)
        values[i, :, :n] = normalized.numpy()
        local_dates[i, :n] = d
        momentum[i, :n] = raw[2].to_numpy()
        labels[i, :n] = panel["labels"][i, loc]
        maturity = panel["label_maturity_time"][i, loc]
        seconds = d.astype("datetime64[s]").astype(np.int64)
        mature = np.zeros(n, bool)
        if n > 2:
            mature[:-2] = ((maturity[:-2] == seconds[2:]) & member[1:-1] & member[2:]
                           & ~gaps[1:-1] & ~gaps[2:])
        masks[i, :n] = (panel["signal_mask"][i, loc] & member & mature & np.isfinite(labels[i, :n])
                         & (d >= STAGE_START[stage]) & (np.arange(n) >= 698)
                         & (np.arange(n) < n - (2 if stage == "development" else 20)))
    tensor = torch.from_numpy(values)
    valid = torch.isfinite(tensor)
    # A fixed conservative support covers EVERY legal formula's finite lookback.
    support = rolling_all(valid.all(1), 1 + max(OP_HISTORY.values()) * (formula_length - 1))
    _, common = normalize(torch.zeros_like(support, dtype=torch.float32), support)
    score_mask = torch.from_numpy(masks) & common
    return JointPanel(tuple(panel["symbols"]), local_dates, tensor, valid, score_mask,
                      torch.from_numpy(labels), torch.from_numpy(momentum), stage)


def load_panels(manifest, symbols, stage, *, asset_batch_size=20, formula_length=8):
    """Read partitions once per stage, keep compact approved features in memory.

    No stochastic asset/time sampling: every candidate sees all designated assets.
    No future stage or held-out asset is opened implicitly.
    """
    path, meta = checked_manifest(manifest)
    if meta["provider"] != "stooq" or not meta["capabilities"]["exploratory_only"]:
        raise ValueError("Joint v1 accepts exploratory Stooq only; no CRSP account substitution")
    if stage not in STAGE_END or asset_batch_size < 1 or not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("Invalid stage, asset batch or roster")
    if not set(symbols) <= meta["assets"].keys() or any(meta["assets"][s]["asset_class"] not in {"equity", "etf"} for s in symbols):
        raise ValueError("Only reviewed equities/ETFs have this return proxy")
    out = []
    for begin in range(0, len(symbols), asset_batch_size):
        p = load_panel(path, symbols=symbols[begin:begin + asset_batch_size],
                       start=meta["configuration"]["start"], end=STAGE_END[stage], stage=stage)
        out.append(bridge(p, stage=stage, formula_length=formula_length))
    return out


class MaskedStackVM(StackVM):
    """Existing RPN/arity/operator functions with explicit validity propagation."""
    def execute(self, formula_tokens, panel):
        FORMULA_VOCAB.verify_token_ids(formula_tokens)
        stack = []
        for token in formula_tokens:
            if token in FEATURE_IDS:
                j = FEATURE_IDS.index(token)
                stack.append((panel.values[:, j], panel.valid[:, j]))
                continue
            name = FORMULA_VOCAB.token_names[token]
            if name not in OP_HISTORY or len(stack) < self.arity_map[token]:
                raise ValueError("Unapproved token or invalid stack")
            args = stack[-self.arity_map[token]:]
            del stack[-self.arity_map[token]:]
            mask = torch.stack([m for _, m in args]).all(0)
            mask = rolling_all(mask, OP_HISTORY[name] + 1)
            # Numeric placeholders are internal only; the dependency mask travels
            # through every operator, including legacy nan_to_num operators.
            inputs = [torch.where(m, x, 0.) for x, m in args]
            result = self.op_map[token](*inputs)
            mask &= torch.isfinite(result)
            if name == "DIV":
                mask &= (inputs[1] + 1e-6).abs() > 1e-12
            stack.append((result.masked_fill(~mask, float("nan")), mask))
        if len(stack) != 1:
            raise ValueError("Formula must leave exactly one stack value")
        return normalize(*stack[0])
