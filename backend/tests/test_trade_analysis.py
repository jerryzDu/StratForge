from dataclasses import replace

import pytest

from stratforge_research import RiskExitRules, analyze_trades, run_backtest
from test_backtesting import (
    FixedShares, SlippageModel, TransactionFeeModel, config_for, market_data, strategy,
)


def test_reference_range_costs_and_exit_close():
    data = market_data(
        ["2024-01-10", "2024-01-11", "2024-01-12", "2024-01-16"],
        opens=[95, 100, 108, 105], closes=[95, 110, 105, 118.8],
        highs=[96, 120, 150, 120], lows=[94, 90, 80, 99],
    )
    config = config_for(data, sizing=FixedShares(2), fees=TransactionFeeModel(1),
                        slippage=SlippageModel(100))
    result = run_backtest(strategy(entry_threshold=90, exit_threshold=109), data, config)
    report = analyze_trades(result, data, horizons=(1, 2))
    row = report.rows[0]
    # Buy 2 at 101 plus $1. Sell 2 at 106.92 less $1. Friday's
    # 150 and 80 occur outside the held range after the opening sale.
    assert row.trade.realized_return == pytest.approx(9.84 / 203)
    assert row.trade.maximum_favorable_excursion == pytest.approx(19 / 101)
    assert row.trade.maximum_adverse_excursion == pytest.approx(-11 / 101)
    assert row.entry_efficiency == pytest.approx(20 / 30)
    assert row.exit_efficiency == pytest.approx(18 / 30)
    assert row.giveback == pytest.approx(12 / 101)
    assert row.entry_move == pytest.approx(5 / 95)
    assert row.exit_move == pytest.approx(-2 / 110)
    assert row.elapsed_sessions == row.trade.holding_bars == 1
    assert row.high_offset == row.low_offset == 0
    assert row.entry_followup[0].post_position is False
    assert row.entry_followup[1].post_position is True
    assert report.groups[0].post_position_entry_counts == {0: 0, 1: 1, 2: 1}
    assert row.exit_followup[0].post_position is True
    assert row.exit_followup[0].price_return == pytest.approx(-3 / 108)
    # Monday is MLK Day. Tuesday is horizon one, with a new position.
    one = row.exit_followup[1]
    assert one.target_session.date().isoformat() == "2024-01-16"
    assert one.price_return == pytest.approx(0.10)
    assert one.reentered
    assert row.exit_followup[2].unavailable == "outside_evaluation"
    assert report.rows[1].outcome == "open"
    assert report.rows[1].exit_followup == ()
    assert report.groups[0].count == 1
    assert report.groups[0].common_exit_returns[1].eligible == 0


def test_same_day_stop_is_censored_and_close_is_post_position():
    data = market_data(["2024-01-02", "2024-01-03"], opens=[90, 100],
                       highs=[101, 130], lows=[89, 90], closes=[95, 120])
    candidate = strategy(risk=RiskExitRules(stop_loss_fraction=0.05, take_profit_fraction=0.05))
    result = run_backtest(candidate, data, config_for(data))
    report = analyze_trades(result, data)
    row = report.rows[0]
    assert row.trade.excursion_censored
    assert row.trade.highest_observed_price == 100
    assert row.trade.lowest_observed_price == pytest.approx(95)
    assert row.trade.holding_bars == 1
    assert row.elapsed_sessions == 0
    assert row.exit_move is row.exit_decision_close is None
    assert row.entry_followup[0].post_position
    assert row.exit_followup[0].post_position
    assert row.exit_followup[0].price_return == pytest.approx(25 / 95)
    assert report.groups[0].metrics["exit_efficiency"].exclusions == (("censored", 1),)
    assert sum(g.count for g in report.groups if g.primary_reason) == 1


def test_missing_tuesday_never_shifts_to_wednesday():
    data = market_data(["2024-01-10", "2024-01-11", "2024-01-12", "2024-01-17"],
                       opens=[95, 100, 100, 105], closes=[95, 110, 105, 108])
    result = run_backtest(strategy(exit_threshold=109), data, config_for(data))
    report = analyze_trades(result, data, horizons=(1, 2))
    _, one, two = report.rows[0].exit_followup
    assert one.unavailable == "missing_target_session"
    assert one.price_return is None
    assert two.price_return == pytest.approx(0.08)
    assert two.intervening_gap
    assert report.groups[0].exit_returns[1].eligible == 0


def test_flat_range_and_no_trades():
    data = market_data(["2024-01-02", "2024-01-03", "2024-01-04"],
                       opens=[100]*3, closes=[100]*3, highs=[100]*3, lows=[100]*3)
    result = run_backtest(strategy(exit_threshold=99), data, config_for(data))
    row = analyze_trades(result, data).rows[0]
    assert row.outcome == "flat"
    assert row.exit_efficiency is row.entry_efficiency is None
    assert row.giveback == 0
    empty = run_backtest(strategy(entry_threshold=101), data, config_for(data))
    assert analyze_trades(empty, data).groups[0].exit_returns[1].mean is None
    for invalid in ([], [0], [True], [1.0], [1, 1], [2521], list(range(1, 34))):
        with pytest.raises(ValueError, match="horizon"):
            analyze_trades(result, data, horizons=invalid)
    with pytest.raises(ValueError, match="limit"):
        analyze_trades(replace(result, trades=result.trades * 50001), data, horizons=(1,))


def test_overlaps_eligible_denominator_and_common_sample():
    # Sell at 100 on days 2, 4, 6. Next closes 110, 96, unavailable.
    # The first two windows of length two reach another opening sale.
    data = market_data(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
         "2024-01-08", "2024-01-09", "2024-01-10"],
        opens=[95, 88, 100, 104, 100, 100, 100],
        closes=[95, 100, 100, 110, 100, 96, 100],
    )
    result = run_backtest(strategy(exit_threshold=90), data, config_for(data))
    report = analyze_trades(result, data, horizons=(1, 2, 3))
    closed = report.groups[0]
    assert closed.realized_pnl == 8
    assert [g.count for g in report.groups if g.primary_reason] == [1, 1, 1]
    assert closed.exit_returns[1].eligible == 2
    assert closed.exit_returns[1].mean == pytest.approx(0.03)
    assert closed.exit_returns[1].positive_fraction == 0.5
    assert closed.exit_returns[1].quartiles == pytest.approx((-0.005, 0.03, 0.065))
    assert closed.overlapping_windows[2] == 2
    assert closed.common_exit_returns[1].eligible == 1
    assert closed.common_exit_returns[1].mean == pytest.approx(0.10)


def test_window_boundary_and_path_gap():
    data = market_data(["2024-01-02", "2024-01-03", "2024-01-05", "2024-01-08"],
                       opens=[95, 100, 108, 110], closes=[95, 110, 105, 115])
    config = config_for(data, end_after_index=2)
    result = run_backtest(strategy(exit_threshold=109), data, config)
    report = analyze_trades(result, data, horizons=(1,))
    row = report.rows[0]
    assert row.path_gap and row.elapsed_sessions == 2
    assert report.groups[0].metrics["giveback"].exclusions == (("path_gap", 1),)
    assert row.exit_followup[1].unavailable == "outside_evaluation"
    data.frame.loc[data.frame.index[-1], "volume"] = 500
    assert analyze_trades(result, data, horizons=(1,)) == report
    data.frame.loc[data.frame.index[0], "volume"] = 500
    with pytest.raises(ValueError, match="fingerprint"):
        analyze_trades(result, data)


def test_future_price_changes_followup_only_for_completed_trade():
    def evaluate(final):
        data = market_data(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
                           opens=[95, 100, 108, 105], closes=[95, 110, 105, final])
        result = run_backtest(strategy(exit_threshold=109), data, config_for(data))
        return analyze_trades(result, data, horizons=(1,)).rows[0]

    first = evaluate(108)
    second = evaluate(216)
    assert first.trade == second.trade
    assert first.exit_followup[1].price_return == 0
    assert second.exit_followup[1].price_return == 1


def test_common_sample_changes_mean_without_imputation():
    # Two sales at 100. Both have next closes (110 and 96), only
    # the first has three sessions of follow-up. Compare 3% with 10%.
    data = market_data(
        ["2024-01-02", "2024-01-03", "2024-01-04",
         "2024-01-05", "2024-01-08", "2024-01-09"],
        opens=[95, 88, 100, 104, 100, 100], closes=[95, 100, 100, 110, 100, 96],
    )
    result = run_backtest(strategy(exit_threshold=90), data, config_for(data))
    closed = analyze_trades(result, data, horizons=(1, 3)).groups[0]
    assert closed.exit_returns[1].mean == pytest.approx(0.03)
    assert closed.common_exit_returns[1].mean == pytest.approx(0.10)


def test_protective_gap_sale_includes_open_only():
    data = market_data(["2024-01-02", "2024-01-03", "2024-01-04"],
                       opens=[90, 100, 90], closes=[101, 100, 98],
                       highs=[102, 102, 120], lows=[89, 99, 80])
    candidate = strategy(risk=RiskExitRules(stop_loss_fraction=0.05))
    result = run_backtest(candidate, data, config_for(data))
    row = analyze_trades(result, data).rows[0]
    assert not row.trade.excursion_censored
    assert row.trade.highest_observed_price == 102
    assert row.trade.lowest_observed_price == 90
    assert row.exit_efficiency == 0
    assert row.exit_followup[0].post_position
    assert row.exit_followup[0].price_return == pytest.approx(8 / 90)
    invalid = replace(row.trade, highest_observed_bar_end=data.frame.index[0])
    with pytest.raises(ValueError, match="chronology"):
        analyze_trades(replace(result, trades=(invalid,)), data)
