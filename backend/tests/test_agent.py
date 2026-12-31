"""Real deterministic tools with scripted model decisions and fixed daily bars."""

from fractions import Fraction
import json
import subprocess
import sys

import pytest

from stratforge_research import agent
from stratforge_research.agent import DiscoverySession, Limits, SimulatedModel, synthetic_daily
from stratforge_research.research_memory import ResearchMemory
from test_research_memory import freeze, prices, protect


def action(tool, **arguments):
    return {"tool": tool, "arguments": arguments}


def propose(threshold=10, template="close", claim="Closing price predicts entry"):
    return action("propose_experiment", template=template, threshold=threshold,
                  parent=None, claim=claim, rationale="Fixture comparison")


def session(memory, model=None, **limits):
    return DiscoverySession(memory, synthetic_daily(), model or SimulatedModel(),
                            objective="Test participation", limits=Limits(**limits))


def outputs(report, name):
    return [event["result"] for event in report["events"] if event["tool"] == name]


class Script:
    """Return fixture calls, substituting the previous tool result where requested."""

    def __init__(self, *steps):
        self.steps = iter(steps)

    def next_action(self, context, tools):
        step = next(self.steps, action("finish", reason="complete"))
        if callable(step):
            return step(context["events"][-1]["result"])
        return step


def execute(last):
    return action("run_discovery", proposal=last["proposal"])


def test_independent_marks_and_immutable_lineage(tmp_path):
    memory = ResearchMemory(tmp_path)
    report = session(memory).run()
    assert report["stop"] == "complete"
    assert report["experiments"] == 2
    original, revised = outputs(report, "run_discovery")
    assert original["exposure"] == original["total_return"] == 0
    # Jan 2 close 11. One share purchased at Jan 3 open 10. Cash 990,
    # one share marked at 12, no closing sale. Signal-close movement is 1/11.
    assert revised["total_return"] == pytest.approx(float(Fraction(990 + 12, 1000) - 1))
    assert revised["exposure"] == 0.5
    assert revised["closed_trades"] == 0
    assert revised["costs"] == 0
    assert revised["benchmark_return"] == pytest.approx(0.20)
    empty, descriptive = outputs(report, "explore_returns")
    assert empty["eligible"] == 0 and empty["mean"] is None
    assert descriptive["eligible"] == 1
    assert descriptive["mean"] == pytest.approx(float(Fraction(12, 11) - 1))
    assert descriptive["exploratory"]
    child, parent = ResearchMemory(tmp_path).history()
    assert parent["attempt"] == original["attempt"]
    assert child["attempt"] == revised["attempt"]
    for field, kind in [("rules", "strategy"), ("claim", "hypothesis")]:
        assert child[field]["parents"] == [parent["plan"][kind]]
        assert child[field]["citations"] == [parent["attempt"]]
        assert parent[field]["parents"] == []
    assert child["evidence"]["statistics"] is None
    assert child["state"] == "inconclusive"
    assert child["rules"]["definition"]["strategy"]["provenance"]["revision"] == 2


def test_first_result_changes_next_action_with_real_execution(tmp_path):
    # Change only the signal-day prices. Closing at 21 clears the initial >20 gate.
    data = synthetic_daily()
    data.frame.loc[data.frame.index[0], ["high", "close"]] = [22.0, 21.0]
    changed = DiscoverySession(ResearchMemory(tmp_path / "alt"), data, SimulatedModel(),
                               objective="Test participation").run()
    baseline = session(ResearchMemory(tmp_path / "base")).run()
    assert outputs(changed, "run_discovery")[0]["exposure"] == 0.5
    assert changed["events"][4]["tool"] == "finish"
    assert baseline["events"][4]["tool"] == "record_lesson"
    assert changed["experiments"] == 1
    assert baseline["experiments"] == 2


def test_restart_in_new_process_cites_saved_evidence(tmp_path):
    def cli(*arguments):
        command = [sys.executable, "-m", "stratforge_research.agent", *arguments,
                   "--memory", str(tmp_path)]
        return json.loads(subprocess.check_output(command, text=True))

    first = cli("run", "--max-experiments", "1")
    assert first["experiments"] == 1
    original = outputs(first, "run_discovery")[0]["attempt"]
    second = cli("run")
    assert second["experiments"] == 1
    assert outputs(second, "search_history")[0]["history"][0]["attempt"] == original
    assert outputs(second, "run_discovery")[0]["duplicate"]["attempt"] == original
    latest = cli("history")
    assert len(latest) == 2
    third = cli("run")
    assert third["stop"] == "already_measured"
    assert third["experiments"] == 0
    assert outputs(third, "search_history")[0]["history"] == latest
    assert cli("history") == latest


def test_duplicate_ignores_prose_but_respects_native_expression(tmp_path):
    m = ResearchMemory(tmp_path)
    first = session(m, Script(propose(), execute), turns=2).run()
    second = session(m, Script(propose(10.0, claim="Reworded"), execute), turns=2).run()
    assert second["experiments"] == 0
    assert outputs(second, "run_discovery")[0]["duplicate"] == outputs(first, "run_discovery")[0]
    mean = session(m, Script(propose(template="mean2"), execute), turns=2).run()
    assert mean["experiments"] == 1
    assert outputs(mean, "run_discovery")[0]["exposure"] == 0
    key = m.history()[0]["plan"]["analysis"]["discovery_key"]
    with pytest.raises(FileExistsError):
        m.start(m.history()[0]["id"], provenance={}, unique_discovery=True)
    assert len(m.history(discovery_key=key)) == 1


@pytest.mark.parametrize("bad", [
    action("review", attempt="protected"), action("run_validation", family="x"),
    action("search_history", limit=True), action("search_history", limit=1, stage="holdout"),
    action("run_discovery", proposal="fabricated"),
    action("record_lesson", attempt="unknown", lesson="change the metric"),
    propose(float("nan")), propose(False), propose(template="eval"),
    {"tool": "finish", "arguments": {}, "code": "shell"}, None,
])
def test_rejected_tools_have_no_side_effects(tmp_path, bad):
    m = ResearchMemory(tmp_path)
    result = session(m, Script(bad, bad)).run()
    assert result["stop"] == "invalid_limit"
    assert result["calls"] == 2 and result["experiments"] == 0
    assert all(e["result"] == {"error": "invalid_request"} for e in result["events"])
    assert m.history() == m.access_history() == []


def test_budget_stops_before_dispatch_even_when_engine_fails(tmp_path, monkeypatch):
    m = ResearchMemory(tmp_path)
    executions = []

    def failed(*args):
        executions.append(1)
        raise ValueError("private worker details")

    monkeypatch.setattr(agent, "run_backtest", failed)
    report = session(m, Script(propose(), execute, propose(15), execute), experiments=1).run()
    assert report["stop"] == "experiment_limit"
    assert report["experiments"] == len(executions) == 1
    assert m.history()[0]["state"] == "failed"
    assert "private worker" not in json.dumps(report)
    assert session(m, calls=1).run()["stop"] == "call_limit"
    assert session(m, turns=1).run()["stop"] == "turn_limit"
    ticks = iter([0, 0, 1])
    monkeypatch.setattr(agent, "monotonic", lambda: next(ticks))
    timed = session(m, seconds=1).run()
    assert timed["stop"] == "timeout" and timed["calls"] == 0


def test_no_approval_path_or_holdout_derivative_in_context(tmp_path):
    def view(directory, final):
        memory = ResearchMemory(directory)
        protect(memory)
        key = freeze(memory, prices(final), stage="holdout")
        hidden = memory.start(key, provenance={}, human_approval="fixture owner")
        memory.inputs(hidden)
        memory.fail(hidden, reason=f"Secret {final}")
        memory.interpret(hidden, author="human", lesson="Hidden rule", source="private")
        blocked = session(memory).run()
        assert blocked["stop"] == "access_denied"
        assert blocked["experiments"] == 0
        assert sum(e["action"] == "release" for e in memory.access_history()) == 1
        return blocked["events"]

    assert view(tmp_path / "a", 8) == view(tmp_path / "b", 12)


def test_discovery_history_and_duplicate_checks_exclude_validation(tmp_path):
    m = ResearchMemory(tmp_path)
    probe = session(m)
    key = probe._propose(propose()["arguments"])["proposal"]
    plan = freeze(m, synthetic_daily(), stage="validation", analysis={"discovery_key": key})
    private = m.start(plan, provenance={})
    m.fail(private, reason="Restricted validation")
    result = session(m).run()
    assert result["experiments"] == 2
    assert outputs(result, "search_history") == [{"history": []}]
    assert private not in json.dumps(result)


def test_model_notes_never_replace_measured_numbers(tmp_path):
    class Adversarial:
        def next_action(self, context, tools):
            assert "run_validation" not in tools and "inputs" not in tools
            if len(context["events"]) == 2:
                result = context["events"][-1]["result"]
                result["total_return"] = 99
                tools["review"] = {}
                return action("record_lesson", attempt=result["attempt"], lesson="Claim: +9900%")
            if len(context["events"]) == 3:
                return action("review", attempt="secret")
            if not context["events"]:
                return propose()
            if len(context["events"]) == 1:
                return execute(context["events"][0]["result"])
            return action("finish", reason="complete")

    m = ResearchMemory(tmp_path)
    report = session(m, Adversarial()).run()
    assert report["events"][3]["result"] == {"error": "invalid_request"}
    assert outputs(report, "run_discovery")[0]["total_return"] == pytest.approx(0.002)
    row = m.history()[0]
    assert row["lessons"][0]["lesson"] == "Claim: +9900%"
    assert row["evidence"]["strategy"]["total_return"] == pytest.approx(0.002)


def test_retrospective_inspection_is_limited(tmp_path):
    def inspect(last):
        return action("inspect_trades", attempt=last["attempt"], horizon=1)

    report = session(ResearchMemory(tmp_path), Script(propose(), execute, inspect, inspect),
                     diagnostics=1).run()
    assert report["stop"] == "diagnostic_limit"
    assert outputs(report, "inspect_trades")[0]["retrospective_only"]
    assert outputs(report, "inspect_trades")[0]["eligible_exits"] == 0


def test_concurrent_sessions_cannot_start_same_calculation_twice(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    ready = Barrier(2)

    class ConcurrentMemory(ResearchMemory):
        def history(self, **filters):
            rows = super().history(**filters)
            if filters.get("discovery_key") and not rows:
                # Both workers miss the preliminary lookup before either starts.
                ready.wait(timeout=10)
            return rows

    def worker(wording):
        return session(ConcurrentMemory(tmp_path), Script(propose(claim=wording), execute),
                       turns=2).run()

    with ThreadPoolExecutor(max_workers=2) as pool:
        reports = list(pool.map(worker, ["Initial claim", "Equivalent rule"]))
    assert sorted(r["experiments"] for r in reports) == [0, 1]
    assert len(ResearchMemory(tmp_path).history()) == 1


def test_duplicate_loop_and_single_use(tmp_path):
    m = ResearchMemory(tmp_path)
    first = session(m, Script(propose(), execute), turns=2).run()
    request = action("run_discovery", proposal=outputs(first, "propose_experiment")[0]["proposal"])
    loop = session(m, Script(propose(), request, request))
    report = loop.run()
    assert report["stop"] == "duplicate_limit" and report["experiments"] == 0
    with pytest.raises(RuntimeError):
        loop.run()


def test_scripted_adapter_timeout_never_reaches_registry(tmp_path):
    class Timeout:
        def next_action(self, context, tools):
            raise TimeoutError("private transport details")

    report = session(ResearchMemory(tmp_path), Timeout()).run()
    assert report["stop"] == "adapter_failure"
    assert report["calls"] == 0
    assert "private transport" not in json.dumps(report)
