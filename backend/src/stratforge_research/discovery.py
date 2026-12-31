"""Bounded discovery expressions, paired descriptions and owner-only snapshots."""

from datetime import date, timedelta
import json
from math import isfinite
import re

import exchange_calendars as xcals
import pandas as pd

from .exploratory import conditional_expectation
from .features import call, column, constant
from .outcomes import forward_simple_returns
from .strategies import all_of, any_of, compare, not_
from .strategy_signals import evaluate_market_condition


class InvalidRequest(ValueError):
    """A recoverable rejection of model arguments."""


def fetch_snapshot(memory, ticker: str, start: date, end: date, *, authorized: bool) -> str:
    """Trusted CLI operation. Reserve the requested inclusive date span before network I/O."""
    if authorized is not True:
        raise PermissionError("Explicit fetch authorization required")
    if not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,14}", ticker) or not 0 < (end-start).days <= 3500:
        raise ValueError("Invalid symbol or date interval (maximum 3500 days)")
    memory.reserve_fetch(ticker, start, end - timedelta(days=1))
    from .historical import fetch_daily_history
    data = fetch_daily_history(ticker, start, end)
    dates = data.frame.index.tz_convert(data.metadata.exchange_timezone)
    if (data.metadata.symbol != ticker or dates[0].date() < start
            or dates[-1].date() >= end or len(dates) > 2500):
        raise ValueError("Unexpected historical response")
    return memory.freeze_discovery(data)


# The model-facing syntax is small. All math and tree normalization belong to
# the existing feature/strategy constructors. No expression strings are executed.
OPERATIONS = {
    "simple_returns": "periods", "rolling_mean": "window", "rolling_std": "window",
    "relative_volume": "window", "ema": "span", "wilders_rsi": "window",
    "subtract": None,
}
COMPARISONS = {"gt": "greater_than", "lt": "less_than",
               "ge": "greater_than_or_equal", "le": "less_than_or_equal"}


def condition(tree):
    """A bounded JSON array language. Roots must produce causal market conditions."""
    def parse(node, depth, predicate):
        if depth > 8 or type(node) is not list or not node or type(node[0]) is not str:
            raise InvalidRequest("Expected a bounded expression")
        op, *args = node
        if predicate:
            if op in ("and", "or") and 2 <= len(args) <= 4:
                combine = all_of if op == "and" else any_of
                return combine(*(parse(a, depth+1, True) for a in args))
            if op == "not" and len(args) == 1:
                return not_(parse(args[0], depth+1, True))
            if op in COMPARISONS and len(args) == 2:
                return compare(parse(args[0], depth+1, False), COMPARISONS[op],
                               parse(args[1], depth+1, False))
        elif len(args) == 1 and op == "column" and args[0] in ("open","high","low","close","volume"):
            return column(args[0])
        elif (op == "constant" and len(args) == 1 and type(args[0]) in (int, float)
              and abs(args[0]) <= 1e9 and isfinite(args[0])):
            return constant(float(args[0]))
        elif op in OPERATIONS and len(args) == 2:
            key = OPERATIONS[op]
            left = parse(args[0], depth+1, False)
            if key is None:
                return call(op, left, parse(args[1], depth+1, False))
            if type(args[1]) is int and 1 <= args[1] <= 252:
                return call(op, left, **{key: args[1]})
        raise InvalidRequest("Unsupported expression")

    try:
        if len(json.dumps(tree, allow_nan=False)) > 4096:
            raise InvalidRequest("Expression too large")
        return parse(tree, 1, True)
    except (ValueError, TypeError, RecursionError) as exc:
        raise InvalidRequest("Invalid expression") from exc


def compare_groups(data, base, modifier, horizon: int) -> dict:
    """Compare complementary cohorts within a base, on one shared observation grid."""
    frame = data.frame
    eligible = evaluate_market_condition(base, data)
    split = evaluate_market_condition(modifier, data)
    # Labels are retrospective. Mask windows spanning missing exchange sessions.
    returns = forward_simple_returns(frame["close"], horizon).values
    calendar = xcals.get_calendar(data.metadata.exchange_calendar)
    locations = pd.Series(pd.DatetimeIndex(calendar.closes).get_indexer(frame.index),
                          index=frame.index)
    if (locations < 0).any():
        raise ValueError("Unrecognized close")
    intact = locations.shift(-horizon) - locations == horizon
    labels = returns.where(intact)
    selected = conditional_expectation(labels, eligible & split)
    control = conditional_expectation(labels, eligible & ~split)
    # Timing diagnostic only: no position sizing, order rejection or fees.
    after_open = (frame["close"].shift(-horizon) / frame["open"].shift(-1) - 1).where(intact)
    selected_open = conditional_expectation(after_open, eligible & split)
    control_open = conditional_expectation(after_open, eligible & ~split)
    gap = None
    if selected.expectation is not None and control.expectation is not None:
        gap = selected.expectation - control.expectation
    return {
        "exploratory": True, "outcome": "close_to_close", "horizon": horizon,
        "selected_count": selected.valid_value_count, "control_count": control.valid_value_count,
        "selected_mean": selected.expectation, "control_mean": control.expectation,
        "selected_next_open_to_close": selected_open.expectation,
        "control_next_open_to_close": control_open.expectation,
        "difference": gap, "missing_labels": int(labels.isna().sum()),
        "unknown_group": int((eligible & split.isna()).fillna(False).sum()),
    }
