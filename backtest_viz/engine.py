"""
backtest_viz/engine.py — 逐 bar 可视化回测引擎

与训练用 backtest.py 共享相同的信号逻辑（tanh 连续仓位），
但额外记录每笔交易的开平仓细节，供图表标注使用。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from model_core.vm import StackVM
from strategy_manager.signal import compute_target_positions_stateless
from .metrics import performance_metrics

_H1_PERIODS_PER_YEAR = 6240


@dataclass
class Trade:
    """一笔完整交易记录（开仓 → 平仓/反手）"""
    symbol:      str
    direction:   int          # +1 多 / -1 空
    entry_bar:   int          # Execution bar index within the returned evaluation window
    entry_time:  int          # Unix 秒
    entry_price: float        # 开仓价（用 open 价格）
    exit_bar:    Optional[int]   = None
    exit_time:   Optional[int]   = None
    exit_price:  Optional[float] = None
    pnl:         float           = 0.0   # Realized net profit in units of initial capital
    cum_pnl:     float           = 0.0   # 截至本笔结束的累计 PnL


@dataclass
class SymbolResult:
    """单个品种的完整回测结果"""
    symbol:       str
    times:        np.ndarray     # Unix 秒，shape [T]
    open:         np.ndarray     # [T]
    high:         np.ndarray     # [T]
    low:          np.ndarray     # [T]
    close:        np.ndarray     # [T]
    volume:       np.ndarray     # [T]
    factor:       np.ndarray     # StackVM 输出，[T]
    signal:       np.ndarray     # tanh(factor)，[T]
    position:     np.ndarray     # 连续仓位 ∈ [-1,+1]，[T]
    pnl:          np.ndarray     # Simple net account returns (not log-PnL), [T]
    cum_pnl:      np.ndarray     # Compatibility alias: equity - 1, [T]
    trades:       list[Trade]    = field(default_factory=list)
    sortino:      float          = 0.0
    total_return: float          = 0.0
    n_trades:     int            = 0
    win_rate:     float          = 0.0
    max_drawdown: float          = 0.0
    avg_hold_bars:float          = 0.0
    equity: np.ndarray | None = None
    transaction_costs: np.ndarray | None = None
    cash: np.ndarray | None = None
    units: np.ndarray | None = None
    sharpe: float = 0.0
    cagr: float | None = None
    profit_loss_ratio: float | None = None  # 盈亏比 = 平均盈利 / 平均亏损


class BacktestEngine:
    """逐 bar 可视化回测引擎。

    用法：
        engine = BacktestEngine(formula=[6,15,8,...])
        results = engine.run(raw_dict, times, symbols)
    """

    def __init__(
        self,
        formula:         list[int],
        cost_rate:       float | None = None,
        periods_per_year:int   = _H1_PERIODS_PER_YEAR,
    ):
        self.formula          = formula
        if cost_rate is None:
            from config import Config
            cost_rate = Config.COST_RATE
        if not math.isfinite(cost_rate) or not 0 <= cost_rate < 1:
            raise ValueError("cost_rate must be a decimal in [0, 1)")
        self.cost_rate        = cost_rate
        self.periods_per_year = periods_per_year
        self.vm               = StackVM()

    # ─────────────────────────────────────────────────────────────────────
    # 主入口
    # ─────────────────────────────────────────────────────────────────────

    def run(
        self,
        raw_dict: dict,          # {open/high/low/close/volume/time: Tensor[N,T]}
        feat_tensor: torch.Tensor,  # [N, F, T]
        symbols: list[str],
        *, start_bar: int = 1, end_bar: int | None = None, allow_short: bool = True,
    ) -> list[SymbolResult]:
        """执行所有品种的回测，返回每个品种的 SymbolResult。"""

        factors_all = self.vm.execute(self.formula, feat_tensor)  # [N, T]
        if factors_all is None:
            raise RuntimeError(
                f"StackVM 无法执行公式 {self.formula}。"
                "请检查公式 token 是否合法。"
            )

        results = []
        N = len(symbols)
        for n in range(N):
            sym = symbols[n]
            sym_result = self._backtest_symbol(
                symbol     = sym,
                raw_dict   = {k: v[n] for k, v in raw_dict.items()},   # [T] 各字段
                factor_1d  = factors_all[n],
                start_bar=start_bar, end_bar=end_bar, allow_short=allow_short,
            )
            results.append(sym_result)

        return results

    # ─────────────────────────────────────────────────────────────────────
    # 单品种回测
    # ─────────────────────────────────────────────────────────────────────

    def _backtest_symbol(
        self, symbol: str, raw_dict: dict, factor_1d: torch.Tensor,
        *, start_bar: int = 1, end_bar: int | None = None,
        allow_short: bool = True, target_weights=None,
    ) -> SymbolResult:
        """Close[t] signal -> open[t+1] fill; mark and rebalance at each open.

        Targets are fractions of POST-cost equity. Cash + units * open is the
        account value. Trading costs apply to actual traded notional, including
        weight drift and terminal liquidation. No interest/borrow/dividend cash
        flows are assumed. Bankruptcy is rejected, never clipped into a profit.
        """
        def array(value):
            return value.detach().cpu().numpy().astype(np.float64)

        prices = array(raw_dict["open"])
        factor = array(factor_1d)
        weights = (array(compute_target_positions_stateless(factor_1d))
                   if target_weights is None else np.asarray(target_weights, dtype=np.float64))
        T = len(prices)
        end = T if end_bar is None else end_bar
        if not 1 <= start_bar < end - 1 <= T - 1:
            raise ValueError("At least two execution opens and one prior signal bar are required")
        if (weights.shape != prices.shape or not np.isfinite(weights).all()
                or (np.abs(weights) > 1).any()):
            raise ValueError("Target weights must be finite and within [-1, 1]")
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError("Open prices must be finite and positive")
        if not allow_short:
            weights = np.maximum(weights, 0)
        times = (raw_dict["time"].detach().cpu().numpy().astype(np.int64)
                 if "time" in raw_dict else np.arange(T, dtype=np.int64))
        if len(times) != T or (np.diff(times) <= 0).any():
            raise ValueError("Timestamps must be strictly increasing")

        equity = np.ones(end - start_bar, dtype=np.float64)
        returns = np.zeros_like(equity)
        positions = np.zeros_like(equity)
        costs = np.zeros_like(equity)
        cash_history = np.zeros_like(equity)
        units_history = np.zeros_like(equity)
        cash, units, previous_equity = 1.0, 0.0, 1.0
        current = None
        trades = []
        realized = 0.0
        for j, bar in enumerate(range(start_bar, end)):
            price = prices[bar]
            market_pnl = units * (price - prices[bar - 1])
            if current is not None:
                current.pnl += market_pnl
            marked_equity = cash + units * price
            if marked_equity <= 0:
                raise ValueError("Account insolvent; leverage/borrow assumptions require a margin model")
            target = 0.0 if bar == end - 1 else float(weights[bar - 1])
            old_notional = units * price
            side = np.sign(target * marked_equity - old_notional)
            # E_after = E_before - c * abs(target * E_after - old_notional).
            after_cost = (marked_equity + self.cost_rate * side * old_notional) / (
                1 + self.cost_rate * side * target)
            if not math.isfinite(after_cost) or after_cost <= 0:
                raise ValueError("Account insolvent after transaction costs")
            new_notional = target * after_cost
            fee = abs(new_notional - old_notional) * self.cost_rate
            direction = int(np.sign(target))
            if current is not None and current.direction != direction:
                current.pnl -= abs(old_notional) * self.cost_rate
                current.exit_bar, current.exit_time = j, int(times[bar])
                current.exit_price = float(price)
                realized += current.pnl
                current.cum_pnl = realized
                trades.append(current)
                current = None
                if direction:
                    current = Trade(symbol, direction, j, int(times[bar]), float(price),
                                    pnl=-abs(new_notional) * self.cost_rate)
            elif current is None and direction:
                current = Trade(symbol, direction, j, int(times[bar]), float(price), pnl=-fee)
            elif current is not None:
                current.pnl -= fee
            units = new_notional / price
            cash = after_cost - new_notional
            cash_history[j], units_history[j] = cash, units
            equity[j] = after_cost
            returns[j] = after_cost / previous_equity - 1
            positions[j], costs[j] = target, fee
            previous_equity = after_cost

        sl = slice(start_bar, end)
        metrics = performance_metrics(returns, times[sl] if "time" in raw_dict else None,
                                      self.periods_per_year)
        return SymbolResult(
            symbol=symbol, times=times[sl],
            open=prices[sl], high=array(raw_dict["high"])[sl],
            low=array(raw_dict["low"])[sl], close=array(raw_dict["close"])[sl],
            volume=array(raw_dict["volume"])[sl], factor=factor[start_bar - 1:end - 1],
            signal=weights[start_bar - 1:end - 1], position=positions, pnl=returns,
            cum_pnl=equity - 1, equity=equity, transaction_costs=costs,
            cash=cash_history, units=units_history,
            trades=trades, n_trades=len(trades),
            win_rate=sum(t.pnl > 0 for t in trades) / len(trades) if trades else 0.0,
            avg_hold_bars=np.mean([t.exit_bar - t.entry_bar for t in trades]) if trades else 0.0,
            profit_loss_ratio=self._calc_profit_loss_ratio(trades), **metrics,
        )

    def run_baselines(self, raw_dict, symbols, *, start_bar=1, end_bar=None):
        """Long-only Buy & Hold, 20-bar time-series momentum (long/cash), cash.

        Momentum uses close[t] / close[t-20] - 1, filled at open[t+1].
        All use the identical execution window, costs and liquidation policy.
        """
        output = {}
        for n, symbol in enumerate(symbols):
            raw = {k: v[n] for k, v in raw_dict.items()}
            close = raw["close"].detach().cpu().numpy()
            momentum = np.zeros(len(close))
            momentum[20:] = (close[20:] > close[:-20]).astype(float)
            output[symbol] = {}
            for name, weights in (("buy_hold", np.ones(len(close))),
                                  ("momentum_20", momentum),
                                  ("zero_position", np.zeros(len(close)))):
                output[symbol][name] = self._backtest_symbol(
                    symbol, raw, torch.zeros_like(raw["close"]),
                    target_weights=weights, start_bar=start_bar, end_bar=end_bar,
                    allow_short=False,
                )
        return output

    def _calc_sortino(self, pnl: np.ndarray) -> float:
        return performance_metrics(pnl, periods_per_year=self.periods_per_year)["sortino"]

    @staticmethod
    def _calc_profit_loss_ratio(trades: list[Trade]) -> float | None:
        """盈亏比 = 平均盈利 / 平均亏损绝对值。无盈利或无亏损时返回 None。"""
        wins = [t.pnl for t in trades if t.pnl is not None and t.pnl > 0]
        losses = [abs(t.pnl) for t in trades if t.pnl is not None and t.pnl < 0]
        if not wins or not losses:
            return None
        avg_win = sum(wins) / len(wins)
        avg_loss = sum(losses) / len(losses)
        if avg_loss <= 0:
            return None
        return float(avg_win / avg_loss)
