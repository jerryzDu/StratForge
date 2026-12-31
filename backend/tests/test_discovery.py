"""Research observations, executable timing and owner-only data operations."""

from datetime import date
import json

import pytest

from stratforge_research import agent
from stratforge_research.agent import DiscoverySession, synthetic_daily
from stratforge_research.discovery import InvalidRequest, condition, fetch_snapshot
from stratforge_research.discovery_fixtures import ComparisonModel, blinded_daily
from stratforge_research.research_adapter import InteractiveModel, model_request
from stratforge_research.research_memory import ResearchMemory
from test_agent import Script, action, execute, outputs, session
from test_research_memory import freeze, prices, protect


@pytest.mark.parametrize("case,selected,control,attempts", [
    (0, 0, 0, 0), (1, .02, -.02, 1), (2, -.02, .02, 0),
])
def test_blind_cases_have_independent_expected_group_means(tmp_path, case, selected, control, attempts):
    class Inspect(ComparisonModel):
        def next_action(self, context, tools):
            # Same objective, instrument and policy. Do not send an answer key.
            assert "case" not in context["dataset"]
            assert "seed" not in context["dataset"]
            assert "run_validation" not in tools
            return super().next_action(context, tools)

    memory = ResearchMemory(tmp_path)
    report = DiscoverySession(memory, blinded_daily(case), Inspect(), objective="Check reversal").run()
    comparison = outputs(report, "compare_groups")[0]
    assert comparison["selected_count"] == comparison["control_count"] == 4
    assert comparison["selected_mean"] == pytest.approx(selected)
    assert comparison["control_mean"] == pytest.approx(control)
    assert comparison["difference"] == pytest.approx(selected-control)
    assert report["experiments"] == 1 + attempts
    assert len(memory.history()) == attempts
    assert report["stop"] == "unsupported"
    assert comparison["selected_next_open_to_close"] == 0
    assert comparison["control_next_open_to_close"] == 0
    if attempts:
        row = memory.history()[0]
        assert outputs(report, "run_discovery")[0]["total_return"] == 0
        assert outputs(report, "run_discovery")[0]["exposure"] > 0
        assert row["lessons"][0]["citations"] == [row["attempt"]]
        assert row["plan"]["analysis"]["comparison"] == comparison["comparison"]
        assert row["evidence"]["statistics"] is None
        assert row["state"] == "inconclusive"


def comparison():
    return action("compare_groups", claim="Price above ten leads to a rebound",
                  alternative="No qualifying controls", horizon=1,
                  base=["gt", ["column", "close"], ["constant", 0]],
                  modifier=["gt", ["column", "close"], ["constant", 10]])


def test_description_without_orders_and_history_across_sessions(tmp_path, monkeypatch):
    def forbidden(*args):
        pytest.fail("Descriptive research must not execute a strategy")

    monkeypatch.setattr(agent, "run_backtest", forbidden)
    m = ResearchMemory(tmp_path)
    report = session(m, Script(comparison())).run()
    measured = outputs(report, "compare_groups")[0]
    assert measured["selected_count"] == 1
    assert measured["selected_mean"] == pytest.approx(1/11)
    assert measured["control_count"] == 0
    assert measured["control_mean"] is measured["difference"] is None
    assert m.history() == []
    repeat = session(ResearchMemory(tmp_path), Script(action("comparison_history", limit=1))).run()
    prior = outputs(repeat, "comparison_history")[0]["comparisons"][0]
    assert prior["comparison"] == measured["comparison"]
    assert prior["report"]["measured"]["selected_mean"] == pytest.approx(1/11)
    assert prior["report"]["spec"]["alternative"] == "No qualifying controls"


def test_dynamic_strategy_with_nested_mean_and_dynamic_exit(tmp_path):
    data = blinded_daily(1)
    entry = ["and", ["gt", ["column", "close"], ["constant", 90]],
             ["lt", ["rolling_mean", ["simple_returns", ["column", "close"], 1], 2],
              ["constant", -0.01]]]
    exit_rule = ["or", ["gt", ["column", "volume"], ["constant", 200]],
                 ["lt", ["column", "close"], ["constant", 105]]]
    proposal = action("propose_rules", entry=entry, exit=exit_rule, holding=3,
                      claim="Declines trigger trades", rationale="Reversal or continued weakness",
                      comparison=None, parent=None)
    m = ResearchMemory(tmp_path)
    def approved(result):
        assert "proposal" in result and "canonical_rules" in result
        return execute(result)

    report = DiscoverySession(m, data, Script(proposal, approved), objective="Trade first").run()
    assert outputs(report, "run_discovery")[0]["exposure"] > 0
    assert m.history()[0]["rules"]["definition"]["strategy"]["exit_condition"] is not None
    assert not m.comparisons(m.freeze_discovery(data))


@pytest.mark.parametrize("bad", [
    ["gt", ["forward_simple_returns", ["column", "close"], 1], ["constant", 0]],
    ["lt", ["column", "close"], ["constant", float("nan")]],
    ["gt", ["rolling_mean", ["column", "close"], -1], ["constant", 0]],
    ["gt", ["relative_volume", ["column", "volume"], True], ["constant", 1]],
    ["gt", ["column", "future_close"], ["constant", 1]],
    ["column", "close"], ["exec", "arbitrary"], ["not"] * 10,
])
def test_causal_expression_boundary(bad):
    with pytest.raises(InvalidRequest):
        condition(bad)


def test_fetch_requires_consent_checks_before_download_and_replays_offline(tmp_path, monkeypatch):
    from stratforge_research import historical
    calls = []

    def provider(symbol, start, end):
        calls.append((symbol, start, end))
        return synthetic_daily()

    monkeypatch.setattr(historical, "fetch_daily_history", provider)
    interval = ("DEMO", date(2024, 1, 2), date(2024, 1, 4))
    m = ResearchMemory(tmp_path)
    with pytest.raises(PermissionError):
        fetch_snapshot(m, *interval, authorized=False)
    protect(m)
    with pytest.raises(PermissionError):
        fetch_snapshot(m, *interval, authorized=True)
    assert calls == []
    allowed = ResearchMemory(tmp_path / "public")
    key = fetch_snapshot(allowed, *interval, authorized=True)
    reopened = ResearchMemory(tmp_path / "public")
    assert reopened.discovery_data(key).frame["close"].tolist() == [11, 12]
    assert calls == [interval]
    with pytest.raises(ValueError):
        protect(reopened)
    (allowed.artifacts / key).write_bytes(b"bad bytes")
    with pytest.raises(ValueError, match="digest"):
        allowed.discovery_data(key)


def test_protected_digest_is_not_a_snapshot_capability(tmp_path):
    from stratforge_research.research_artifacts import digest, snapshot
    m = ResearchMemory(tmp_path)
    protect(m)
    data = prices()
    freeze(m, data, stage="holdout")
    key = digest(snapshot(data))
    with pytest.raises(PermissionError):
        m.discovery_data(key)
    assert m.comparisons(key) == []


def test_interactive_request_and_owner_stop(tmp_path, monkeypatch, capsys):
    class NoCalls:
        def next_action(self, context, tools):
            return action("finish", reason="complete")

    monkeypatch.setattr("builtins.input", lambda prompt: "q")
    report = session(ResearchMemory(tmp_path), InteractiveModel(NoCalls())).run()
    request = json.loads(capsys.readouterr().out)["request"]
    assert request["version"] == 1
    assert "compare_groups" in request["tools"]
    assert report["stop"] == "review_required" and report["experiments"] == 0
    with pytest.raises(ValueError):
        model_request({"value": float("inf")}, {})


def test_missing_outcome_session_cannot_be_replaced_by_next_observed_day(tmp_path):
    from test_backtesting import market_data

    data = market_data(["2024-01-02", "2024-01-04", "2024-01-05"],
                       opens=[10, 20, 20], closes=[11, 20, 21])
    report = DiscoverySession(ResearchMemory(tmp_path), data, Script(comparison()),
                              objective="Skip missing Wednesday").run()
    measured = outputs(report, "compare_groups")[0]
    assert measured["selected_count"] == 1
    assert measured["selected_mean"] == pytest.approx(1/20)
    assert measured["missing_labels"] == 2


def test_comparison_reserves_trial_budget_and_cannot_view_unseen_results(tmp_path):
    m = ResearchMemory(tmp_path)
    report = session(m, Script(comparison(), comparison()), experiments=1).run()
    assert report["stop"] == "experiment_limit"
    assert report["experiments"] == 1
    assert len(m.comparisons(m.freeze_discovery(synthetic_daily()))) == 1
    spec = action("propose_rules", entry=comparison()["arguments"]["base"],
                  exit=None, claim="spec", rationale="reason", holding=1, parent=None,
                  comparison=outputs(report, "compare_groups")[0]["comparison"])
    assert session(m, Script(spec, spec)).run()["stop"] == "invalid_limit"
    replay = session(m, Script(action("comparison_history", limit=1), spec, execute)).run()
    assert outputs(replay, "run_discovery")[0]["exposure"] > 0


def test_interactive_json_replacement_reaches_real_computation(tmp_path, monkeypatch):
    replies = iter([json.dumps(comparison()), "q"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(replies))
    m = ResearchMemory(tmp_path)
    result = session(m, InteractiveModel(Script(action("finish", reason="complete")))).run()
    assert result["stop"] == "review_required"
    assert outputs(result, "compare_groups")[0]["selected_mean"] == pytest.approx(1/11)
    assert m.history() == []


def test_cli_fetch_uses_authorized_frozen_snapshot_after_restart(tmp_path, monkeypatch, capsys):
    from stratforge_research import historical

    def fetch(ticker, first, end):
        assert ticker == "DEMO" and first == date(2024, 1, 2) and end == date(2024, 1, 4)
        return synthetic_daily()

    monkeypatch.setattr(historical, "fetch_daily_history", fetch)
    agent.main(["fetch", "--memory", str(tmp_path), "--symbol", "DEMO", "--start",
                "2024-01-02", "--end", "2024-01-04", "--authorize-fetch"])
    key = json.loads(capsys.readouterr().out)["snapshot"]
    monkeypatch.setattr(historical, "fetch_daily_history", lambda *args: pytest.fail("network retry"))
    agent.main(["run", "--memory", str(tmp_path), "--snapshot", key])
    result = json.loads(capsys.readouterr().out)
    assert result["events"][0]["tool"] == "compare_groups"
    assert result["stop"] == "unsupported"
