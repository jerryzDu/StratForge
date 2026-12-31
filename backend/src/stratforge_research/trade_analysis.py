"""Retrospective daily price observations. Never use these as decision inputs."""

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import isfinite

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from .backtesting import BacktestResult, ExecutionReason, TradeRecord, TradeStatus
from .models import DailyMarketData
from .performance import evaluate_performance


@dataclass(frozen=True, slots=True)
class Observation:
    horizon: int
    target_session: pd.Timestamp | None
    observed_bar_end: pd.Timestamp | None
    price_return: float | None
    unavailable: str | None
    post_position: bool | None
    intervening_gap: bool
    reentered: bool
    overlaps_next_window: bool


@dataclass(frozen=True, slots=True)
class TradeDiagnostic:
    trade: TradeRecord
    outcome: str
    signal_close: float
    signal_to_entry_sessions: int
    entry_move: float
    elapsed_sessions: int
    high_offset: int
    low_offset: int
    path_gap: bool
    exit_decision_close: float | None
    exit_move: float | None
    entry_efficiency: float | None
    exit_efficiency: float | None
    giveback: float | None
    entry_followup: tuple[Observation, ...]
    exit_followup: tuple[Observation, ...]


@dataclass(frozen=True, slots=True)
class Summary:
    eligible: int
    exclusions: tuple[tuple[str, int], ...]
    mean: float | None
    quartiles: tuple[float, float, float] | None
    positive_fraction: float | None


@dataclass(frozen=True, slots=True)
class TradeGroup:
    outcome: str
    primary_reason: ExecutionReason | None
    count: int
    realized_pnl: float | None
    metrics: dict[str, Summary]
    entry_returns: dict[int, Summary]
    post_position_entry_counts: dict[int, int]
    exit_returns: dict[int, Summary]
    common_exit_returns: dict[int, Summary]
    overlapping_windows: dict[int, int]
    reentries: dict[int, int]


@dataclass(frozen=True, slots=True)
class TradeAnalysis:
    experiment_fingerprint: str
    horizons: tuple[int, ...]
    rows: tuple[TradeDiagnostic, ...]
    groups: tuple[TradeGroup, ...]
    formula_version: int = 1
    retrospective_only: bool = True


def _summary(items: Iterable[tuple[float | None, str | None]]) -> Summary:
    values = []
    reasons = Counter()
    for value, reason in items:
        if reason:
            reasons[reason] += 1
        else:
            values.append(value)
    excluded = tuple(sorted(reasons.items()))
    if not values:
        return Summary(0, excluded, None, None, None)
    quartiles = np.quantile(values, [0.25, 0.5, 0.75], method="linear")
    return Summary(len(values), excluded, float(np.mean(values)),
                   tuple(map(float, quartiles)), sum(v > 0 for v in values) / len(values))


def _metric(row: TradeDiagnostic, name: str) -> tuple[float | None, str | None]:
    if name == "holding_bars":
        return row.trade.holding_bars, None
    if name in ("elapsed_sessions", "entry_move"):
        return getattr(row, name), None
    if name == "exit_move":
        return row.exit_move, "same_session_trigger" if row.exit_move is None else None
    if row.trade.excursion_censored:
        return None, "censored"
    if row.path_gap:
        return None, "path_gap"
    if name in ("maximum_favorable_excursion", "maximum_adverse_excursion"):
        return getattr(row.trade, name), None
    value = getattr(row, name)
    return value, "flat_range" if value is None else None


def _group(
    outcome: str,
    reason: ExecutionReason | None,
    rows: list[TradeDiagnostic],
    horizons: tuple[int, ...],
) -> TradeGroup:
    metrics = {
        name: _summary(_metric(row, name) for row in rows)
        for name in ("holding_bars", "elapsed_sessions", "entry_move", "high_offset", "low_offset", "maximum_favorable_excursion",
                     "maximum_adverse_excursion", "entry_efficiency")
    }
    entries = {
        h: _summary((r.entry_followup[i].price_return, r.entry_followup[i].unavailable)
                    for r in rows)
        for i, h in enumerate((0, *horizons))
    }
    post_counts = {
        h: sum(r.entry_followup[i].post_position is True for r in rows)
        for i, h in enumerate((0, *horizons))
    }
    if outcome == "open":
        return TradeGroup(outcome, reason, len(rows), None, metrics, entries, post_counts,
                          {}, {}, {}, {})
    for name in ("exit_efficiency", "giveback", "exit_move"):
        metrics[name] = _summary(_metric(row, name) for row in rows)
    exits = {}
    common = {}
    overlaps = {}
    reentries = {}
    complete = [all(o.unavailable is None for o in r.exit_followup) for r in rows]
    for i, h in enumerate((0, *horizons)):
        observations = [r.exit_followup[i] for r in rows]
        exits[h] = _summary((o.price_return, o.unavailable) for o in observations)
        common[h] = _summary((o.price_return, None if ok else "incomplete_followup")
                             for o, ok in zip(observations, complete, strict=True))
        overlaps[h] = sum(o.overlaps_next_window for o in observations)
        reentries[h] = sum(o.reentered for o in observations)
    return TradeGroup(outcome, reason, len(rows), sum(r.trade.realized_pnl for r in rows),
                      metrics, entries, post_counts, exits, common, overlaps, reentries)


def analyze_trades(
    result: BacktestResult,
    data: DailyMarketData,
    *,
    horizons: Sequence[int] = (1, 5, 10, 20),
) -> TradeAnalysis:
    """Describe realized paths within the evaluation window, including exit-day closes."""
    if (not isinstance(horizons, (tuple, list)) or not 1 <= len(horizons) <= 32
            or any(type(h) is not int or not 1 <= h <= 2520 for h in horizons)
            or len(set(horizons)) != len(horizons)):
        raise ValueError("Expected 1..32 distinct integer horizons in 1..2520")
    horizons = tuple(sorted(horizons))
    if len(result.trades) * (1 + len(horizons)) * 2 > 200_000:
        raise ValueError("Trade observation limit exceeded")
    performance = evaluate_performance(result, data)
    index = performance.sessions
    calendar = xcals.get_calendar(data.metadata.exchange_calendar)
    # Calendar labels identify sessions. UTC closes identify actual observations.
    labels = calendar.sessions
    closes = pd.DatetimeIndex(calendar.closes)
    locations = closes.get_indexer(index)
    if np.any(locations < 0) or np.any(np.diff(locations) <= 0):
        raise ValueError("Invalid exchange close sequence")
    positions = dict(zip(index, map(int, locations), strict=True))
    prices = dict(zip(locations, data.frame.loc[index, "close"], strict=True))
    last = int(locations[-1])
    end = result.config.evaluation_end

    def locate(timestamp: pd.Timestamp | None) -> int:
        if timestamp not in positions:
            raise ValueError("Trade timestamp outside observed evaluation sessions")
        return positions[timestamp]

    def has_gap(start: int, stop: int) -> bool:
        # Both endpoints are observed. Compare session distance with row distance.
        return stop - start != observed_rows[stop] - observed_rows[start]

    observed_rows = {int(pos): i for i, pos in enumerate(locations)}
    rows: list[TradeDiagnostic] = []
    previous_exit = -1
    for i, trade in enumerate(result.trades):
        signal = locate(trade.entry_signal_bar_end)
        entry = locate(trade.entry_bar_end)
        closed = trade.status is TradeStatus.CLOSED
        exit_pos = locate(trade.exit_bar_end) if closed else None
        stop = exit_pos if closed else last
        high = locate(trade.highest_observed_bar_end)
        low = locate(trade.lowest_observed_bar_end)
        if not (signal < entry <= stop and previous_exit < entry
                and entry <= high <= stop and entry <= low <= stop):
            raise ValueError("Inconsistent trade chronology")
        previous_exit = stop
        following = result.trades[i + 1] if i + 1 < len(result.trades) else None
        next_entry = locate(following.entry_bar_end) if following else None
        next_exit = locate(following.exit_bar_end) if following and following.exit_bar_end else None

        def observe(start: int, reference: float, h: int) -> Observation:
            target = start + h
            label = labels[target] if target < len(labels) else None
            if label is None:
                return Observation(h, None, None, None, "outside_calendar", None,
                                   False, False, False)
            if closes[target] >= end:
                return Observation(h, label, None, None, "outside_evaluation", None,
                                   False, False, False)
            if target not in prices:
                return Observation(h, label, None, None, "missing_target_session", None,
                                   False, False, False)
            value = float(prices[target]) / reference - 1
            if not isfinite(value):
                raise ValueError("Nonfinite follow-up return")
            return Observation(
                h, label, closes[target], value, None,
                exit_pos is not None and target >= exit_pos,
                has_gap(start, target),
                next_entry is not None and next_entry <= target,
                next_exit is not None and next_exit <= target,
            )

        if not closed and (following or trade.exit_bar_end is not None):
            raise ValueError("Only a terminal position may be open")
        buy = trade.entry_reference_price
        sell = trade.exit_reference_price
        peak = trade.highest_observed_price
        trough = trade.lowest_observed_price
        if not 0 < trough <= buy <= peak or (closed and not trough <= sell <= peak):
            raise ValueError("Reference price outside observed range")
        width = peak - trough
        decision_close = exit_move = exit_efficiency = giveback = None
        outcome = "open"
        if closed:
            decision = locate(trade.exit_decision_bar_end)
            if not entry <= decision <= stop:
                raise ValueError("Invalid exit decision timestamp")
            if decision < stop:
                decision_close = float(prices[decision])
                exit_move = sell / decision_close - 1
            exit_efficiency = (sell - trough) / width if width else None
            giveback = (peak - sell) / trade.entry_execution_price
            if trade.realized_pnl > 0:
                outcome = "profit"
            elif trade.realized_pnl < 0:
                outcome = "loss"
            else:
                outcome = "flat"
        rows.append(TradeDiagnostic(
            trade, outcome, float(prices[signal]), entry - signal, buy / prices[signal] - 1,
            stop - entry, high - entry, low - entry, has_gap(entry, stop),
            decision_close, exit_move, (peak - buy) / width if width else None,
            exit_efficiency, giveback,
            tuple(observe(entry, buy, h) for h in (0, *horizons)),
            tuple(observe(stop, sell, h) for h in (0, *horizons)) if closed else (),
        ))

    closed_rows = [row for row in rows if row.outcome != "open"]
    if len(closed_rows) != performance.strategy.closed_trades:
        raise ValueError("Trade count disagrees with performance")
    groups = [_group("closed", None, closed_rows, horizons)]
    for outcome in ("profit", "loss", "flat", "open"):
        subset = [r for r in rows if r.outcome == outcome]
        groups.append(_group(outcome, None, subset, horizons))
        if outcome != "open":
            for reason in dict.fromkeys(r.trade.exit_reason for r in subset):
                groups.append(_group(outcome, reason,
                                     [r for r in subset if r.trade.exit_reason == reason], horizons))
    return TradeAnalysis(result.experiment_fingerprint, horizons, tuple(rows), tuple(groups))
