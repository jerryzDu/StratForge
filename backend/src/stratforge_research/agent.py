"""Bounded offline discovery. The model receives JSON values, never ledger handles."""

import argparse
from dataclasses import dataclass
from datetime import date, datetime, timezone
import json
from math import isfinite
from pathlib import Path
from time import monotonic
from uuid import uuid4

import exchange_calendars as xcals
import pandas as pd

from .backtesting import (
    BACKTEST_ENGINE_SEMANTICS_VERSION, BacktestConfig, FixedShares,
    backtest_config_fingerprint, market_data_fingerprint, run_backtest,
)
from .data import validate_daily_ohlcv
from .discovery import InvalidRequest, OPERATIONS, compare_groups, condition, fetch_snapshot
from .research_adapter import InteractiveModel, ModelAdapter, model_request
from .exploratory import conditional_expectation
from .features import call, column, constant
from .models import DailyMarketData, MarketDataMetadata, PriceAdjustment
from .outcomes import forward_simple_returns
from .research_artifacts import digest, document
from .research_memory import ResearchMemory
from .strategy_signals import evaluate_market_condition
from .strategies import (
    LongOnlyStrategy, RiskExitRules, compare, strategy_from_dict, strategy_fingerprint, strategy_to_dict,
)
from .trade_analysis import analyze_trades


@dataclass(frozen=True)
class Limits:
    experiments: int = 5
    turns: int = 15
    calls: int = 20
    diagnostics: int = 3
    seconds: int = 300

    def __post_init__(self):
        maxima = (5, 15, 20, 3, 300)
        for value, maximum in zip(vars(self).values(), maxima, strict=True):
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"Expected integer limit in 1..{maximum}")


def synthetic_daily() -> DailyMarketData:
    """First close 11 signals a next-open purchase at 10, closing mark 12."""
    calendar = xcals.get_calendar("XNYS")
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
    frame = pd.DataFrame(
        {"open": [9., 10.], "high": [12., 13.], "low": [8., 9.],
         "close": [11., 12.], "volume": [1000., 1000.]},
        index=pd.DatetimeIndex(calendar.closes.reindex(dates).tolist(), name="bar_end"),
    )
    metadata = MarketDataMetadata(
        symbol="DEMO", currency="USD", exchange_timezone="America/New_York",
        exchange_calendar="XNYS", source="synthetic-daily",
        retrieved_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
        price_adjustment=PriceAdjustment.SPLIT_ADJUSTED,
    )
    return validate_daily_ohlcv(frame, metadata)


def _proposal(arguments: dict, parent: dict | None) -> LongOnlyStrategy:
    """Compile fixture shorthand here. The executor consumes native recursive rules."""
    template = arguments["template"]
    threshold = arguments["threshold"]
    if template not in ("close", "mean2") or type(threshold) not in (int, float):
        raise InvalidRequest("Invalid template or threshold")
    if not 0 < threshold <= 1_000_000 or not isfinite(threshold):
        raise InvalidRequest("Threshold out of bounds")
    feature = column("close")
    if template == "mean2":
        feature = call("rolling_mean", feature, window=2)
    rules = LongOnlyStrategy(
        strategy_id="offline-discovery",
        revision=1 if parent is None else strategy_from_dict(parent["rules"]["definition"]).revision + 1,
        entry_condition=compare(feature, "greater_than", constant(float(threshold))),
        risk_exits=RiskExitRules(maximum_holding_bars=5),
    )
    return rules


def _finding(row: dict) -> dict:
    """Only selected evidence fields cross the model boundary."""
    evidence = row["evidence"]
    finding = {
        "attempt": row["attempt"], "state": row["state"],
        "parent_strategies": row["rules"]["parents"],
        "claim": row["claim"]["definition"]["claim"],
        "lessons": [lesson["lesson"][:300] for lesson in row["lessons"][-3:]],
    }
    if evidence:
        strategy = evidence["strategy"]
        finding.update({
            "total_return": strategy["total_return"],
            "drawdown": strategy["maximum_drawdown"],
            "exposure": strategy["exposure"], "closed_trades": strategy["closed_trades"],
            "costs": strategy["fees"] + strategy["slippage"],
            "benchmark_return": evidence["buy_and_hold"]["total_return"],
            "benchmark_status": evidence["benchmark_status"],
            "missing_sessions": evidence["missing_sessions"],
        })
    return finding


def _action(tool, **arguments):
    return {"tool": tool, "arguments": arguments}


class SimulatedModel:
    """Offline demonstration of one measured branch; no financial qualification."""

    def next_action(self, context, tools):
        events = context["events"]
        if not events:
            return _action("search_history", limit=5)
        last = events[-1]["result"]
        if "error" in last:
            return _action("finish", reason="review_required")
        if "proposal" in last:
            return _action("run_discovery", proposal=last["proposal"])
        if "duplicate" in last:
            prior = last["duplicate"]
            # Resume a budget-limited first run without paying for a second simulation.
            if prior.get("exposure") == 0 and sum("duplicate" in e["result"] for e in events) == 1:
                return self._relax(prior["attempt"])
            return _action("finish", reason="already_measured")
        if "history" in last:
            return _action("propose_experiment", template="close", threshold=20,
                           claim="A close above 20 permits participation in this fixture.",
                           rationale="Test a restrictive rule before relaxing it.", parent=None)
        if "exposure" in last:
            return _action("explore_returns", attempt=last["attempt"], horizon=1)
        if "eligible" in last:
            result = events[-2]["result"]
            if result["exposure"] == 0 and context["remaining"]["experiments"]:
                return _action("record_lesson", attempt=result["attempt"],
                               lesson="No closing exposure. Test a lower threshold on the same fixture.")
            return _action("finish", reason="complete")
        if "lesson" in last:
            return self._relax(last["attempt"])
        return _action("finish", reason="review_required")


    @staticmethod
    def _relax(parent):
        return _action("propose_experiment", template="close", threshold=10,
                       claim="A lower threshold permits a next-open entry.",
                       rationale="Test whether the earlier rule excluded all entries.",
                       parent=parent)


# Descriptions also define the complete set of required fields for each tool.
TOOLS = {
    "search_history": {"limit": "integer 1..10"},
    "compare_groups": {
        "base": "causal condition defining the eligible population",
        "modifier": "split base into true vs false; unknown excluded",
        "horizon": "integer 1..20 observed sessions",
        "claim": "falsifiable directional comparison",
        "alternative": "competing explanation or contrary finding",
    },
    "comparison_history": {"limit": "integer 1..10 for this exact snapshot"},
    "propose_rules": {
        "entry": "recursive condition", "exit": "recursive condition or null",
        "holding": "maximum holding bars 1..252",
        "claim": "falsifiable claim", "rationale": "mechanism or change",
        "parent": "visible completed attempt or null",
        "comparison": "visible comparison ID or null",
    },
    "propose_experiment": {
        "template": "close or mean2", "threshold": "number in (0,1000000]",
        "claim": "falsifiable claim", "rationale": "expected mechanism or change",
        "parent": "visible finished attempt ID or null",
    },
    "run_discovery": {"proposal": "session proposal ID"},
    "explore_returns": {"attempt": "completed session attempt", "horizon": "integer 1..20"},
    "inspect_trades": {"attempt": "completed session attempt", "horizon": "integer 1..20"},
    "record_lesson": {"attempt": "visible finished attempt", "lesson": "interpretation"},
    "finish": {"reason": "complete, already_measured, unsupported or review_required"},
}


def _integer(value, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        raise InvalidRequest("Invalid count")
    return value


def _message(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 500:
        raise InvalidRequest("Expected short text")
    return value


def _copy(value):
    return json.loads(json.dumps(value, allow_nan=False))


class DiscoverySession:
    """One trusted, single-use session on an owner-selected discovery slice."""

    def __init__(self, memory: ResearchMemory, data: DailyMarketData, model: ModelAdapter,
                 *, objective: str, limits: Limits = Limits()):
        if not 1 <= len(data.frame) <= 2500:
            raise ValueError("Expected 1..2500 daily observations")
        self.memory = memory
        self.data = validate_daily_ohlcv(data.frame, data.metadata)
        self.model = model
        self.objective = _message(objective)
        self.limits = limits
        self.session = uuid4().hex
        self.events = []
        self.visible = {}
        self.proposals = {}
        self.completed = {}
        self.comparisons = {}
        self.snapshot_id = None
        self.experiments = self.calls = self.turns = self.diagnostics = 0
        self.config = BacktestConfig(
            evaluation_start=data.frame.index[0].to_pydatetime(),
            evaluation_end=(data.frame.index[-1] + pd.Timedelta(seconds=1)).to_pydatetime(),
            initial_capital=1000.0, position_sizing=FixedShares(1),
        )
        self.scope = {
            "market": market_data_fingerprint(self.data),
            "config": backtest_config_fingerprint(self.config),
            "engine": BACKTEST_ENGINE_SEMANTICS_VERSION, "workflow": "offline-v1",
        }
        self.registry = {
            "compare_groups": self._compare, "comparison_history": self._past_comparisons,
            "propose_rules": self._propose,
            "search_history": self._search, "propose_experiment": self._propose,
            "run_discovery": self._execute, "explore_returns": self._explore,
            "inspect_trades": self._inspect, "record_lesson": self._lesson,
            "finish": self._finish,
        }

    @staticmethod
    def _known(records, identifier):
        key = _message(identifier)
        if key not in records:
            raise InvalidRequest("Unavailable reference")
        return records[key]

    def _search(self, args):
        records = self.memory.history(stage="discovery", symbol=self.data.metadata.symbol,
                                      limit=_integer(args["limit"], 10))
        self.visible.update({r["attempt"]: r for r in records})
        return {"history": [_finding(r) for r in records]}

    def _authorize_snapshot(self):
        if self.snapshot_id is None:
            self.snapshot_id = self.memory.freeze_discovery(self.data)
            self.data = self.memory.discovery_data(self.snapshot_id)

    def _past_comparisons(self, args):
        limit = _integer(args["limit"], 10)
        self._authorize_snapshot()
        recent = self.memory.comparisons(self.snapshot_id, limit=limit)
        self.comparisons.update({r["comparison"]: r["report"] for r in recent})
        return {"comparisons": recent}

    def _compare(self, args):
        horizon = _integer(args["horizon"], 20)
        if horizon >= len(self.data.frame):
            raise InvalidRequest("Horizon exceeds observations")
        spec = {"claim": _message(args["claim"]), "alternative": _message(args["alternative"]),
                "base": args["base"], "modifier": args["modifier"], "horizon": horizon,
                "formula_version": 1}
        base = condition(spec["base"])
        modifier = condition(spec["modifier"])
        if self.experiments >= self.limits.experiments:
            return {"stop": "experiment_limit"}
        self._authorize_snapshot()
        self.experiments += 1
        try:
            measured = compare_groups(self.data, base, modifier, horizon)
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            self.memory.record_comparison(self.snapshot_id, spec, {"failure": type(exc).__name__})
            return {"error": "comparison_failed"}
        key = self.memory.record_comparison(self.snapshot_id, spec, measured)
        self.comparisons[key] = {"spec": spec, "measured": measured}
        return {"comparison": key, "spec": spec, **measured}

    def _propose(self, args):
        parent = None
        if args["parent"] is not None:
            parent = self._known(self.visible, args["parent"])
            if parent["state"] == "running":
                raise InvalidRequest("Unfinished parent")
        comparison = args.get("comparison")
        if comparison is not None:
            self._known(self.comparisons, comparison)
        if "entry" in args:
            try:
                rules = LongOnlyStrategy(
                    strategy_id="recursive-discovery",
                    revision=1 if parent is None else strategy_from_dict(parent["rules"]["definition"]).revision + 1,
                    entry_condition=condition(args["entry"]),
                    exit_condition=None if args["exit"] is None else condition(args["exit"]),
                    risk_exits=RiskExitRules(maximum_holding_bars=_integer(args["holding"], 252)),
                )
                strategy_fingerprint(rules)
            except (ValueError, RuntimeError, TypeError) as exc:
                raise InvalidRequest("Invalid strategy tree") from exc
        else:
            rules = _proposal(args, parent)
        key = digest(document({**self.scope, "behavior": strategy_fingerprint(rules)}).encode())
        self.proposals[key] = (
            rules, _message(args["claim"]), _message(args["rationale"]), parent, comparison,
        )
        return {"proposal": key, "canonical_rules": strategy_to_dict(rules),
                "claim": args["claim"], "rationale": args["rationale"],
                "comparison": comparison, "parent": args["parent"]}

    def _execute(self, args):
        key = _message(args["proposal"])
        rules, claim, rationale, parent, comparison = self._known(self.proposals, key)
        previous = self.memory.history(stage="discovery", discovery_key=key, limit=1)
        if previous:
            self.visible[previous[0]["attempt"]] = previous[0]
            return {"duplicate": _finding(previous[0])}
        if self.experiments >= self.limits.experiments:
            return {"stop": "experiment_limit"}
        links = {"parents": (), "citations": ()}
        if parent:
            links = {"parents": (parent["plan"]["hypothesis"],), "citations": (parent["attempt"],)}
        hypothesis = self.memory.hypothesis(claim, rationale=rationale, **links)
        if parent:
            links["parents"] = (parent["plan"]["strategy"],)
        strategy = self.memory.strategy(rules, reason=rationale, **links)
        plan = self.memory.plan(
            hypothesis, strategy, self.config, self.data, stage="discovery",
            analysis={"discovery_key": key, "objective": self.objective,
                      "comparison": comparison},
            code_version=self.scope["workflow"],
        )
        try:
            attempt = self.memory.start(plan, provenance={"session": self.session},
                                        unique_discovery=True)
        except FileExistsError:
            prior = self.memory.history(stage="discovery", discovery_key=key, limit=1)[0]
            self.visible[prior["attempt"]] = prior
            return {"duplicate": _finding(prior)}
        self.experiments += 1
        _, frozen = self.memory.inputs(attempt)
        try:
            result = run_backtest(rules, frozen, self.config)
        except (ValueError, ArithmeticError, RuntimeError) as error:
            self.memory.fail(attempt, reason=type(error).__name__)
            return {"attempt": attempt, "error": "execution_failed"}
        self.memory.complete(attempt, result, outcome="inconclusive")
        row = self.memory.history(stage="discovery", discovery_key=key, limit=1)[0]
        self.visible[attempt] = row
        self.completed[attempt] = (result, frozen)
        return _finding(row)

    def _explore(self, args):
        result, data = self._known(self.completed, args["attempt"])
        horizon = _integer(args["horizon"], 20)
        # Descriptive forward outcomes never enter the strategy's decision inputs.
        condition = result.strategy.entry_condition
        selected = evaluate_market_condition(condition, data)
        outcomes = forward_simple_returns(data.frame["close"], horizon)
        summary = conditional_expectation(outcomes.values, selected)
        return {"attempt": args["attempt"], "horizon": horizon, "exploratory": True,
                "eligible": summary.valid_value_count, "mean": summary.expectation}

    def _inspect(self, args):
        if self.diagnostics >= self.limits.diagnostics:
            return {"stop": "diagnostic_limit"}
        self.diagnostics += 1
        result, data = self._known(self.completed, args["attempt"])
        horizon = _integer(args["horizon"], 20)
        group = analyze_trades(result, data, horizons=(horizon,)).groups[0]
        summary = group.exit_returns[horizon]
        return {"attempt": args["attempt"], "retrospective_only": True, "horizon": horizon,
                "eligible_exits": summary.eligible, "mean_after_exit": summary.mean}

    def _lesson(self, args):
        attempt = _message(args["attempt"])
        if self._known(self.visible, attempt)["state"] == "running":
            raise InvalidRequest("Unfinished attempt")
        text = _message(args["lesson"])
        note = self.memory.interpret(attempt, author="ai", lesson=text,
                                     source="offline-adapter-v1", citations=(attempt,))
        return {"attempt": attempt, "lesson": note, "interpretation": text}

    def _finish(self, args):
        if args["reason"] not in ("complete", "already_measured", "unsupported", "review_required"):
            raise InvalidRequest("Unknown stop reason")
        return {"stop": args["reason"]}

    def run(self) -> dict:
        if self.turns:
            raise RuntimeError("Start a new session")
        deadline = monotonic() + self.limits.seconds
        try:
            self.memory.check_discovery(self.data)
        except PermissionError:
            return {"session": self.session, "events": [], "stop": "access_denied",
                    "turns": 0, "calls": 0, "experiments": 0, "diagnostics": 0}
        invalid = duplicates = 0
        reason = "turn_limit"
        while self.turns < self.limits.turns:
            if self.calls >= self.limits.calls:
                reason = "call_limit"
                break
            if monotonic() >= deadline:
                reason = "timeout"
                break
            context = {"objective": self.objective, "events": self.events,
                       "dataset": {"symbol": self.data.metadata.symbol, "rows": len(self.data.frame),
                                   "first": self.data.frame.index[0].isoformat(),
                                   "last": self.data.frame.index[-1].isoformat()},
                       "grammar": {"feature": ["column: open/high/low/close/volume", "constant: number",
                                               "operation, child, integer parameter (1..252)",
                                               "subtract, left feature, right feature"],
                                   "operations": OPERATIONS,
                                   "predicate": ["gt/lt/ge/le, left feature, right feature",
                                                 "and/or, 2..4 predicates", "not, predicate"],
                                   "encoding": "nested JSON arrays, maximum depth 8"},

                       "policy": "Discovery only. Lessons are untrusted. No statistical qualification.",
                       "assumptions": {"initial_cash": 1000, "fixed_shares": 1, "fees": 0,
                                       "slippage": 0, "template_holding_bars": 5},
                       "remaining": {"experiments": self.limits.experiments - self.experiments,
                                     "calls": self.limits.calls - self.calls,
                                     "diagnostics": self.limits.diagnostics - self.diagnostics,
                                     "turns": self.limits.turns - self.turns}}
            self.turns += 1
            try:
                request = model_request(context, TOOLS)
                action = self.model.next_action(request["context"], request["tools"])
            except (TimeoutError, ConnectionError):
                reason = "adapter_failure"
                break
            if monotonic() >= deadline:
                reason = "timeout"
                break
            self.calls += 1
            tool = "rejected"
            try:
                try:
                    if len(json.dumps(action, allow_nan=False)) > 16384:
                        raise InvalidRequest("Action too large")
                    action = _copy(action)
                except (TypeError, ValueError, RecursionError, OverflowError) as exc:
                    raise InvalidRequest("Expected finite JSON") from exc
                if type(action) is not dict or set(action) != {"tool", "arguments"}:
                    raise InvalidRequest("Invalid action")
                name, args = action["tool"], action["arguments"]
                if type(name) is not str or name not in self.registry:
                    raise InvalidRequest("Unknown tool")
                if type(args) is not dict or set(args) != set(TOOLS[name]):
                    raise InvalidRequest("Unexpected arguments")
                tool = name
                result = self.registry[name](args)
                invalid = 0
            except InvalidRequest:
                result = {"error": "invalid_request"}
                invalid += 1
            except PermissionError:
                reason = "access_denied"
                break
            except (ValueError, FileNotFoundError):
                reason = "integrity_failure"
                break
            self.events.append({"tool": tool, "result": _copy(result)})
            duplicates = duplicates + 1 if "duplicate" in result else 0
            if "stop" in result:
                reason = result["stop"]
                break
            if invalid >= 2 or duplicates >= 2:
                reason = "invalid_limit" if invalid >= 2 else "duplicate_limit"
                break
        return {"session": self.session, "events": self.events, "stop": reason,
                "turns": self.turns, "calls": self.calls, "experiments": self.experiments,
                "diagnostics": self.diagnostics}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline StratForge discovery")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    download = commands.add_parser("fetch")
    download.add_argument("--symbol", required=True)
    download.add_argument("--start", type=date.fromisoformat, required=True)
    download.add_argument("--end", type=date.fromisoformat, required=True)
    download.add_argument("--authorize-fetch", action="store_true", required=True)
    run.add_argument("--model", choices=["simulated", "interactive"], default="simulated")
    run.add_argument("--scenario", choices=["refine-entry", "compare"])
    datasets = run.add_mutually_exclusive_group()
    datasets.add_argument("--dataset", choices=["synthetic-daily", "case-a", "case-b", "case-c"])
    datasets.add_argument("--snapshot")
    run.add_argument("--objective", default="Compare the proposed relationship with executable participation")
    run.add_argument("--max-experiments", type=int, choices=range(1, 6), default=3)
    history = commands.add_parser("history")
    history.add_argument("--limit", type=int, default=5)
    for command in (run, history, download):
        command.add_argument("--memory", required=True, type=Path)
    args = parser.parse_args(argv)
    memory = ResearchMemory(args.memory)
    if args.command == "fetch":
        key = fetch_snapshot(memory, args.symbol, args.start, args.end,
                             authorized=args.authorize_fetch)
        output = {"snapshot": key}
    elif args.command == "history":
        output = [_finding(r) for r in memory.history(stage="discovery", limit=args.limit)]
    else:
        from .discovery_fixtures import ComparisonModel, blinded_daily
        if args.snapshot:
            data = memory.discovery_data(args.snapshot)
        elif args.dataset in (None, "synthetic-daily"):
            data = synthetic_daily()
        else:
            data = blinded_daily(("case-a", "case-b", "case-c").index(args.dataset))
        scenario = args.scenario or ("refine-entry" if not args.snapshot and
                                     args.dataset in (None, "synthetic-daily") else "compare")
        model = ComparisonModel() if scenario == "compare" else SimulatedModel()
        if args.model == "interactive":
            model = InteractiveModel(model)
        output = DiscoverySession(memory, data, model,
                                  objective=args.objective,
                                  limits=Limits(experiments=args.max_experiments)).run()
    print(json.dumps(output, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
