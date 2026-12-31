"""Small conditional-return fixtures. Mechanisms and scoring stay outside requests."""

from datetime import datetime, timezone
from random import Random

import exchange_calendars as xcals
import pandas as pd

from .data import validate_daily_ohlcv
from .models import DailyMarketData, MarketDataMetadata, PriceAdjustment


def blinded_daily(case: int, seed: int = 17) -> DailyMarketData:
    """Eight blocks of reset, decline, response. Identical coverage and metadata."""
    if type(case) is not int or case not in (0, 1, 2):
        raise ValueError("Unknown fixture")
    pairs = [(high, sign) for high in (False, True) for sign in (-1, 1)] * 2
    Random(seed).shuffle(pairs)
    closes, volumes = [], []
    for high, sign in pairs:
        move = (sign, 2 if high else -2, -2 if high else 2)[case]
        closes.extend([110., 100., 100. + move])
        volumes.extend([100., 300. if high else 100., 100.])
    calendar = xcals.get_calendar("XNYS")
    dates = calendar.sessions_in_range("2024-01-02", "2024-02-29")[:len(closes)]
    # Rebound completes at the response open. The following reset opens at
    # that same price, so a next-open purchase and a one-bar exit earn zero.
    opens = list(closes)
    for reset in range(3, len(opens), 3):
        opens[reset] = closes[reset - 1]
    frame = pd.DataFrame(
        {"open": opens, "close": closes, "high": [x+1 for x in closes],
         "low": [min(o, c) - 1 for o, c in zip(opens, closes, strict=True)], "volume": volumes},
        index=pd.DatetimeIndex(calendar.closes.reindex(dates).tolist(), name="bar_end"),
    )
    metadata = MarketDataMetadata(
        symbol="BLIND", currency="USD", exchange_timezone="America/New_York",
        exchange_calendar="XNYS", source="synthetic-blind",
        retrieved_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
        price_adjustment=PriceAdjustment.SPLIT_ADJUSTED,
    )
    return validate_daily_ohlcv(frame, metadata)


class ComparisonModel:
    """Shared baseline with no case ID, hidden parameters, prices or expected answer."""

    def next_action(self, context, tools):
        def request(name, **args):
            return {"tool": name, "arguments": args}

        events = context["events"]
        if not events:
            close = ["column", "close"]
            return request(
                "compare_groups", base=["lt", ["simple_returns", close, 1], ["constant", -0.05]],
                modifier=["gt", ["relative_volume", ["column", "volume"], 1], ["constant", 2]],
                horizon=1, claim="High-volume declines rebound more than other declines.",
                alternative="A rebound could follow all declines equally.",
            )
        last = events[-1]["result"]
        if "difference" in last:
            gap = last["difference"]
            if gap is None or gap <= 0:
                return request("finish", reason="unsupported")
            return request("propose_rules", entry=["and", events[0]["result"]["spec"]["base"],
                                                    events[0]["result"]["spec"]["modifier"]],
                           exit=None, holding=1, claim="A signal-close effect survives next-open timing.",
                           rationale="The opening gap could absorb the entire rebound.",
                           parent=None, comparison=last["comparison"])
        if "proposal" in last:
            return request("run_discovery", proposal=last["proposal"])
        if "exposure" in last and last["exposure"] > 0 and last["total_return"] <= 0:
            return request("record_lesson", attempt=last["attempt"],
                           lesson="The selected close effect did not produce a positive account return. "
                                  "Inspect the entry gap before revising the rule.")
        if "lesson" in last:
            return request("finish", reason="unsupported")
        return request("finish", reason="review_required")
