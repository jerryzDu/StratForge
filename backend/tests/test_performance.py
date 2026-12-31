from math import sqrt

import numpy as np
import pytest

from stratforge_research import (
    EquityFraction, ExecutionStatus, SlippageModel, TransactionFeeModel,
    evaluate_performance, run_backtest,
)
from stratforge_research.performance import _measure
from test_backtesting import config_for, market_data, strategy


def measure(path, profits=()):
    return _measure(100, path, np.zeros(len(path)), profits, 0, 0, 0)


def test_return_denominators_and_compounding():
    # +10%, -5%: deviations +/-0.075, one downside across TWO sessions.
    m = measure([110, 104.5])
    assert m.session_returns == pytest.approx([0.10, -0.05])
    assert m.total_return == pytest.approx(0.045)
    assert m.annualized_return == pytest.approx(1.045 ** 126 - 1)
    assert m.volatility == pytest.approx(sqrt(252 * 0.01125))
    assert m.sharpe == pytest.approx(sqrt(252) * 0.025 / sqrt(0.01125))
    assert m.sortino == pytest.approx(sqrt(252) * 0.025 / sqrt(0.00125))


def test_initial_peak_and_flat_trade_denominator():
    # First loss of 20% exceeds the later 18/120 loss.
    m = measure([80, 120, 102], [12, -4, 0])
    assert m.maximum_drawdown == pytest.approx(0.2)
    assert m.win_rate == pytest.approx(1 / 3)
    assert m.profit_factor == 3
    assert measure([110, 120], [1]).profit_factor is None
    assert measure([110, 120]).sortino is None
    assert measure([0, -1]).session_returns == (-1, None)
    assert measure([0, -1]).sharpe is None


DAYS = ["2024-01-08", "2024-01-09", "2024-01-10"]


def test_second_open_single_purchase_and_mark_without_exit():
    data = market_data(DAYS, opens=[50, 100, 105], closes=[60, 105, 110])
    config = config_for(data, fees=TransactionFeeModel(fixed_per_order=1),
                        slippage=SlippageModel(100))
    result = run_backtest(strategy(), data, config)
    report = evaluate_performance(result, data)
    # Nine shares at 101 plus $1 leaves 90. Marks are 1035 and 1080.
    hold = report.buy_and_hold
    assert report.entry_status is ExecutionStatus.FILLED
    assert report.benchmark_shares == 9
    assert hold.session_returns == pytest.approx([0, 0.035, 45 / 1035])
    assert hold.fees == 1 and hold.slippage == 9
    assert hold.transaction_costs == 10
    assert hold.exposure == pytest.approx(2 / 3)
    assert hold.win_rate is None and hold.closed_trades == 0
    # Strategy holds one share: 898 cash plus 110, vs 1080 and 1000.
    assert report.excess_percentage_points == pytest.approx({"buy_and_hold": -7.2, "cash": 0.8})
    assert report.cash.total_return == report.cash.volatility == 0
    assert report.cash.sharpe is None
    assert report.strategy.closed_trades == 0
    assert report.strategy.win_rate is None
    assert report.strategy.transaction_costs == 2
    assert report.strategy.exposure == pytest.approx(2 / 3)
    data.frame.iloc[0, data.frame.columns.get_loc("volume")] += 1
    with pytest.raises(ValueError, match="fingerprint"):
        evaluate_performance(result, data)


@pytest.mark.parametrize("volume,capital,status", [
    (0, 1000, ExecutionStatus.REJECTED_ZERO_VOLUME),
    (100, 101, ExecutionStatus.REJECTED_INSUFFICIENT_CAPITAL),
])
def test_no_retry_or_cost_on_rejection(volume, capital, status):
    # One share costs 101 plus 1. Day three would be affordable and liquid.
    data = market_data(DAYS, opens=[90, 100, 50], closes=[90, 100, 55],
                       volumes=[100, volume, 100])
    config = config_for(data, initial_capital=capital, fees=TransactionFeeModel(1),
                        slippage=SlippageModel(100))
    result = run_backtest(strategy(), data, config)
    report = evaluate_performance(result, data)
    assert report.entry_status is result.executions[0].status is status
    assert report.buy_and_hold == report.cash
    assert report.benchmark_shares == 0


def test_one_session_and_gap():
    data = market_data(DAYS[:1], opens=[100], closes=[100])
    result = run_backtest(strategy(), data, config_for(data))
    report = evaluate_performance(result, data)
    assert report.entry_status is ExecutionStatus.EXPIRED_END_OF_EVALUATION
    assert report.strategy.volatility is None
    assert report.strategy.win_rate is None
    data = market_data(DAYS[::2], opens=[100, 100], closes=[100, 110])
    result = run_backtest(strategy(), data, config_for(data))
    report = evaluate_performance(result, data)
    assert report.missing_sessions == 1
    assert report.buy_and_hold.total_return == pytest.approx(0.1)
    assert report.buy_and_hold.annualized_return is None
    assert report.strategy.volatility is None


def test_reconcile_two_trades_and_reject_corrupted_cash():
    data = market_data(DAYS + ["2024-01-11", "2024-01-12"],
                       opens=[95, 100, 80, 100, 120], closes=[95, 110, 95, 110, 85])
    config = config_for(data, sizing=EquityFraction(1.0), fees=TransactionFeeModel(1),
                        slippage=SlippageModel(100))
    result = run_backtest(strategy(entry_threshold=90, exit_threshold=105), data, config)
    m = evaluate_performance(result, data).strategy
    # Nine shares lose 9*(101-79.2)+2. Seven earn 7*(118.8-101)-2.
    assert m.profit_factor == pytest.approx(122.6 / 198.2)
    assert m.win_rate == 0.5
    assert m.total_return == pytest.approx(-0.0756)
    assert m.transaction_costs == pytest.approx(4 + 9 + 7.2 + 7 + 8.4)
    result.equity_curve.loc[data.frame.index[2], "cash"] += 1
    with pytest.raises(ValueError, match="accounting"):
        evaluate_performance(result, data)


def test_proportional_fee_reduces_affordable_quantity():
    # Ten at 100 would leave nothing for the 1% fee. Nine cost 909,
    # leaving 91 plus shares worth 900, for a 0.9% loss.
    data = market_data(DAYS, opens=[100] * 3, closes=[100] * 3)
    config = config_for(data, sizing=EquityFraction(1.0),
                        fees=TransactionFeeModel(proportional_rate=0.01))
    result = run_backtest(strategy(), data, config)
    report = evaluate_performance(result, data)
    assert report.benchmark_shares == 9
    assert report.buy_and_hold == report.strategy
    assert report.buy_and_hold.total_return == pytest.approx(-0.009)
    assert report.buy_and_hold.fees == 9


def test_reject_reordered_or_nonfinite_ledger():
    data = market_data(DAYS, opens=[100] * 3, closes=[100] * 3)
    result = run_backtest(strategy(), data, config_for(data))
    result.equity_curve.iloc[0, result.equity_curve.columns.get_loc("cash")] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        evaluate_performance(result, data)
    result.equity_curve.index = result.equity_curve.index[::-1]
    with pytest.raises(ValueError, match="session"):
        evaluate_performance(result, data)
