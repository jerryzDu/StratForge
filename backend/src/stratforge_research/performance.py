"""Deterministic daily performance, version 1. See ARCHITECTURE.md for conventions."""

from dataclasses import dataclass, replace
from math import expm1, isfinite, log, sqrt
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .backtesting import (
    DEFAULT_BACKTEST_LIMITS, BacktestLimits, BacktestResult, EquityFraction,
    ExecutionStatus, OrderSide, TradeStatus, _bounded_calculation, _open_order_terms,
    _subset_consumed_data, backtest_config_fingerprint, market_data_fingerprint,
)
from .models import DailyMarketData


@dataclass(frozen=True)
class Performance:
    session_returns: tuple[float | None, ...]
    total_return: float
    annualized_return: float | None
    volatility: float | None
    sharpe: float | None
    sortino: float | None
    maximum_drawdown: float
    closed_trades: int
    win_rate: float | None
    profit_factor: float | None
    exposure: float
    fees: float
    slippage: float
    unavailable: dict[str, str]

    @property
    def transaction_costs(self) -> float:
        return self.fees + self.slippage


@dataclass(frozen=True)
class PerformanceReport:
    experiment_fingerprint: str
    sessions: pd.DatetimeIndex
    missing_sessions: int
    strategy: Performance
    buy_and_hold: Performance
    cash: Performance
    entry_status: ExecutionStatus
    benchmark_shares: int
    formula_version: int = 1
    sessions_per_year: int = 252
    cash_yield: float = 0.0
    risk_free_rate: float = 0.0
    entry_policy: str = "second_observed_open_once"

    @property
    def excess_percentage_points(self) -> dict[str, float]:
        return {
            "buy_and_hold": 100 * (self.strategy.total_return - self.buy_and_hold.total_return),
            "cash": 100 * (self.strategy.total_return - self.cash.total_return),
        }


def _measure(
    capital: float,
    equity: np.ndarray | Sequence[float],
    shares: np.ndarray,
    profits: Sequence[float],
    fees: float,
    slippage: float,
    gaps: int,
) -> Performance:
    """Use starting capital as the initial peak and first return denominator."""
    path = np.concatenate(([capital], equity), dtype=float)
    pnl = np.asarray(profits, dtype=float)
    if not np.isfinite(path).all() or not np.isfinite(pnl).all():
        raise ValueError("Nonfinite equity or trade profit")
    n = len(equity)
    unavailable = {}
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        returns = np.divide(path[1:], path[:-1], where=path[:-1] > 0,
                            out=np.full(n, np.nan)) - 1
        drawdown = 1 - path / np.maximum.accumulate(path)
    annual = volatility = sharpe = sortino = None
    if gaps or np.any(path <= 0) or not np.isfinite(returns).all():
        reason = "missing evaluation sessions" if gaps else "nonpositive equity or invalid return"
        for key in ("annualized_return", "volatility", "sharpe", "sortino"):
            unavailable[key] = reason
        if not np.isfinite(returns).all():
            unavailable["session_returns"] = "nonpositive prior equity or overflow"
    else:
        try:
            annual = expm1(log(path[-1] / capital) * 252 / n)
        except (OverflowError, ValueError):
            unavailable["annualized_return"] = "outside numerical range"
        if n < 2:
            for key in ("volatility", "sharpe", "sortino"):
                unavailable[key] = "fewer than two returns"
        else:
            deviation = float(np.std(returns, ddof=1))
            volatility = deviation * sqrt(252)
            downside = float(np.sqrt(np.mean(np.minimum(returns, 0) ** 2)))
            numerator = sqrt(252) * float(returns.mean())
            if deviation:
                sharpe = numerator / deviation
            else:
                unavailable["sharpe"] = "zero volatility"
            if downside:
                sortino = numerator / downside
            else:
                unavailable["sortino"] = "no downside"
    losses = -float(pnl[pnl < 0].sum())
    if not len(pnl):
        unavailable["win_rate"] = "no closed trades"
    if not losses:
        unavailable["profit_factor"] = "no realized losses"
    return Performance(
        tuple(float(r) if isfinite(r) else None for r in returns),
        float(path[-1] / capital - 1), annual, volatility, sharpe, sortino,
        float(drawdown.max()), len(pnl),
        float(np.mean(pnl > 0)) if len(pnl) else None,
        float(pnl[pnl > 0].sum()) / losses if losses else None,
        float(np.mean(shares > 0)), fees, slippage, unavailable,
    )


def evaluate_performance(
    result: BacktestResult, data: DailyMarketData, *,
    limits: BacktestLimits = DEFAULT_BACKTEST_LIMITS,
) -> PerformanceReport:
    """Compare one engine result with cash and a single buy attempt, without retries."""
    config = result.config
    capital = config.initial_capital
    consumed = _subset_consumed_data(data, config, limits)
    if (market_data_fingerprint(consumed, limits=limits) != result.market_data_fingerprint
            or backtest_config_fingerprint(config, limits=limits) != result.config_fingerprint):
        raise ValueError("Data or configuration fingerprint mismatch")
    frame = consumed.frame.loc[consumed.frame.index >= config.evaluation_start]
    curve = result.equity_curve
    if frame.empty or not frame.index.equals(curve.index) or len(frame) != result.evaluation_rows:
        raise ValueError("Evaluation session mismatch")
    accounting = [
        "cash", "shares", "equity", "realized_pnl", "unrealized_pnl",
        "cumulative_fees", "cumulative_slippage_cost",
    ]
    if not np.isfinite(curve[accounting].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite accounting record")
    close = frame["close"].to_numpy()
    shares = curve["shares"].to_numpy()
    equity = curve["equity"].to_numpy()
    if (np.any(shares < 0) or np.any(shares != np.floor(shares))
            or not np.array_equal(close, curve["observed_close"])
            or not np.allclose(equity, curve["cash"] + shares * close, rtol=1e-10)
            or not np.allclose(equity, capital + curve["realized_pnl"] + curve["unrealized_pnl"],
                               rtol=1e-10)):
        raise ValueError("Inconsistent portfolio accounting")
    fills = [e for e in result.executions if e.status is ExecutionStatus.FILLED]
    fees = sum(e.fee for e in fills)
    slip = sum(e.slippage_cost for e in fills)
    if (fees != curve["cumulative_fees"].iloc[-1]
            or slip != curve["cumulative_slippage_cost"].iloc[-1]):
        raise ValueError("Execution costs disagree with ledger")
    # Flat rows have undefined position returns, so only ledger fields are checked.
    gaps = result.diagnostics.missing_expected_evaluation_sessions
    profits = [t.realized_pnl for t in result.trades if t.status is TradeStatus.CLOSED]
    if not np.isclose(sum(profits), curve["realized_pnl"].iloc[-1], rtol=1e-10):
        raise ValueError("Closed trades disagree with realized profit")
    strategy = _measure(capital, equity, shares, profits, fees, slip, gaps)
    flat = np.full(len(frame), capital, dtype=float)
    cash = _measure(capital, flat, np.zeros(len(frame)), [], 0, 0, gaps)
    hold = cash
    quantity = 0
    status = ExecutionStatus.EXPIRED_END_OF_EVALUATION
    if len(frame) >= 2:
        opening = float(frame["open"].iloc[1])
        price, requested, gross, fee, rejection = _open_order_terms(
            OrderSide.BUY, opening, float(frame["volume"].iloc[1]), capital, 0,
            replace(config, position_sizing=EquityFraction(1.0)), limits,
        )
        status = rejection or ExecutionStatus.FILLED
        if rejection is None:
            quantity = requested
            residual = capital - gross - fee
            marked = flat.copy()
            marked[1:] = residual + quantity * close[1:]
            _bounded_calculation(float(marked.max()), "benchmark equity", limits)
            hold = _measure(capital, marked, np.arange(len(frame)) >= 1, [], fee,
                            quantity * abs(price - opening), gaps)
    return PerformanceReport(result.experiment_fingerprint, frame.index.copy(), gaps,
                             strategy, hold, cash, status, quantity)
