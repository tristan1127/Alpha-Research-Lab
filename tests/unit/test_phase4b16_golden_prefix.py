"""Independent prefix references fixed before changing the EMA and JUMP implementations."""
import math
from fractions import Fraction

import pytest
import torch

from model_core.features import MT5FeatureEngineer
from model_core.ops import OPS_CONFIG


@pytest.mark.parametrize("length", [1, 4, 359, 360, 361, 800])
def test_ema_span_26_golden_and_prefix_at_former_cutoff(length):
    x = torch.tensor([[3., 1., 6., 2.] + [7.] * 796], dtype=torch.float64)
    # alpha=2/27, previous weight=25/27. Values are exact rational hand steps.
    head = (Fraction(3), Fraction(77, 27), Fraction(2249, 729), Fraction(59141, 19683))
    tail = (7 + (head[-1] - 7) * Fraction(25, 27) ** k for k in range(1, 797))
    golden = torch.tensor([[float(v) for v in (*head, *tail)]], dtype=torch.float64)
    ema = MT5FeatureEngineer._ema_simple
    partial = ema(x[:, :length], 26)
    assert partial.shape == (1, length)
    torch.testing.assert_close(partial, golden[:, :length], rtol=0, atol=1e-14)
    torch.testing.assert_close(partial, ema(x, 26)[:, :length], rtol=0, atol=0)


@pytest.mark.parametrize("length", range(1, 9))
def test_jump_golden_short_warmup_and_prefix(length):
    x = torch.arange(8, dtype=torch.float64).unsqueeze(0)
    jump = next(fn for name, fn, _ in OPS_CONFIG if name == "JUMP")
    # For x[t]=t, prefix mean is t/2 and variance is t*(t+2)/12.
    golden = [0.] * 5 + [math.tanh((t / 2) / (math.sqrt(t * (t + 2) / 12) + 1e-6) - 1.5)
                          for t in range(5, 8)]
    partial = jump(x[:, :length])
    assert partial.shape == (1, length)
    torch.testing.assert_close(partial, torch.tensor([golden[:length]], dtype=x.dtype),
                               rtol=0, atol=1e-14)
    torch.testing.assert_close(partial, jump(x)[:, :length], rtol=0, atol=0)
