"""Fixed market and process fixtures for the trusted memory boundary."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
import sqlite3

import numpy as np
import pandas as pd
import pytest

from stratforge_research.research_memory import ResearchMemory
from stratforge_research.backtesting import backtest_config_from_dict, run_backtest
from stratforge_research.strategies import strategy_from_dict
from stratforge_research.validation import validate_mean_hypothesis
from test_backtesting import config_for, market_data, strategy
from test_validation import hypothesis, prepared_sample


def prices(final=12.0):
    return market_data(["2024-01-02", "2024-01-03"], opens=[9, 10], closes=[11, final])


def freeze(memory, data, *, stage="discovery", analysis=None, claim="Reversals"):
    h = memory.hypothesis(claim, rationale="Liquidity shocks may reverse")
    s = memory.strategy(strategy(), reason="Initial rule")
    return memory.plan(h, s, config_for(data), data, stage=stage,
                       analysis=analysis or {"horizon": 1}, code_version="fixture-v1")


def protect(memory):
    memory.protect(date(2024, 1, 1), date(2024, 1, 5), declaration="Untouched fixture")


def test_retry_reopen_and_independent_evidence(tmp_path):
    memory = ResearchMemory(tmp_path)
    data = prices()
    plan = freeze(memory, data)
    for message in ("provider unavailable", "invalid bars"):
        attempt = memory.start(plan, provenance={"seed": 1})
        memory.fail(attempt, reason=message)
    attempt = memory.start(plan, provenance={"seed": 2})
    memory = ResearchMemory(tmp_path)
    assert [r["state"] for r in memory.history()] == ["running", "failed", "failed"]
    body, restored = memory.inputs(attempt)
    pd.testing.assert_frame_equal(restored.frame, data.frame)
    assert restored.metadata == data.metadata
    rules = strategy_from_dict(memory.revision(body["strategy"])["definition"])
    result = run_backtest(rules, restored, backtest_config_from_dict(body["config"]))
    memory.complete(attempt, result, outcome="successful")
    memory.interpret(attempt, author="ai", source="fixture-model/prompt-1",
                     lesson="Incorrect guess: return was 90%")
    saved = ResearchMemory(tmp_path).history(symbol="TEST")
    # One share bought for 10 leaves 990 cash. Close at 12 gives 1002.
    assert saved[0]["evidence"]["strategy"]["total_return"] == pytest.approx(0.002)
    assert saved[0]["lessons"][0]["author"] == "ai"
    assert [r["failure"] for r in saved] == [None, "invalid bars", "provider unavailable"]
    assert {r["id"] for r in saved} == {plan}
    assert len({r["attempt"] for r in saved}) == 3
    with pytest.raises(sqlite3.IntegrityError):
        memory.fail(attempt, reason="overwrite")


def test_revisions_are_immutable_and_have_typed_parents(tmp_path):
    memory = ResearchMemory(tmp_path)
    a = memory.hypothesis("A", rationale="a")
    b = memory.hypothesis("B", rationale="b")
    c = memory.hypothesis("C", rationale="combine", parents=[a, b])
    s = memory.strategy(strategy(), reason="seed")
    child = memory.strategy(strategy(entry_threshold=15), reason="raise", parents=[s])
    assert memory.revision(child)["parents"] == [s]
    assert memory.revision(c)["parents"] == sorted([a, b])
    assert memory.revision(a)["definition"] == {"claim": "A"}
    with pytest.raises(ValueError, match="parent"):
        memory.hypothesis("bad", rationale="bad", parents=[s])
    with pytest.raises(ValueError, match="parent"):
        memory.strategy(strategy(), reason="missing", parents=["unknown"])
    with sqlite3.connect(memory.database) as db:
        for sql in ("UPDATE revisions SET body='changed'", "DELETE FROM parents"):
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                db.execute(sql)


def test_exact_identity_and_failure_on_cross_plan_result(tmp_path):
    m = ResearchMemory(tmp_path)
    data = prices()
    plan = freeze(m, data, analysis={"alpha": 0.05, "horizon": 1})
    assert plan == freeze(m, data, analysis={"horizon": 1, "alpha": 0.05})
    assert plan != freeze(m, data, analysis={"horizon": 2, "alpha": 0.05})
    assert plan != freeze(m, prices(13), analysis={"horizon": 1, "alpha": 0.05})
    h = m.hypothesis("Reversals", rationale="Liquidity shocks may reverse")
    s = m.strategy(strategy(), reason="Initial rule")
    assert plan != m.plan(h, s, config_for(data, initial_capital=500), data,
                          stage="discovery", analysis={"horizon": 1, "alpha": 0.05},
                          code_version="fixture-v1")
    attempt = m.start(plan, provenance={})
    wrong = run_backtest(strategy(entry_threshold=100), data, config_for(data))
    with pytest.raises(ValueError, match="experiment"):
        m.complete(attempt, wrong, outcome="successful")
    m.fail(attempt, reason="worker stopped", interrupted=True)
    assert ResearchMemory(tmp_path).history()[0]["state"] == "interrupted"


def test_negative_inconclusive_and_statistical_record(tmp_path):
    m = ResearchMemory(tmp_path)
    data = prices(8)
    result = run_backtest(strategy(), data, config_for(data))
    m.complete(m.start(freeze(m, data), provenance={}), result, outcome="unsuccessful")
    assert m.history(state="unsuccessful")[0]["evidence"]["strategy"]["total_return"] == pytest.approx(-0.002)
    spec = hypothesis(minimum_observations=4)
    sample = prepared_sample(spec, [np.nan, np.nan, 1., 2., 3., 4., 999., np.nan, np.nan, np.nan])
    stats = validate_mean_hypothesis(spec, sample.validation)
    key = freeze(m, data, stage="validation", claim=spec)
    attempt = m.start(key, provenance={"source": "independent synthetic sample"})
    m.complete(attempt, result, outcome="inconclusive", statistics=stats)
    saved = m.history(stage="validation")[0]["evidence"]["statistics"]
    assert saved["effect"]["sample_mean"] == 2.5
    assert saved["raw_p_value"] == pytest.approx(0.030466291662170977)
    assert saved["adjusted_p_value"] is None
    assert [e["details"]["stage"] for e in m.access_history()] == ["discovery", "validation"]


def test_artifact_integrity_and_recovery(tmp_path):
    m = ResearchMemory(tmp_path)
    data = prices()
    attempt = m.start(freeze(m, data), provenance={})
    plan, _ = m.inputs(attempt)
    path = m.artifacts / plan["snapshot"]
    original = path.read_bytes()
    path.write_bytes(original.replace(b'12.0', b'13.0'))
    with pytest.raises(ValueError, match="digest"):
        m.inputs(attempt)
    path.write_bytes(original)
    m.complete(attempt, run_backtest(strategy(), data, config_for(data)), outcome="successful")
    evidence = next(p for p in m.artifacts.iterdir() if p != path)
    evidence.write_bytes(b'{}')
    with pytest.raises(ValueError, match="digest"):
        ResearchMemory(tmp_path).history()


def test_holdout_derivatives_and_retirement(tmp_path):
    m = ResearchMemory(tmp_path)
    protect(m)
    data = prices()
    with pytest.raises(PermissionError):
        freeze(m, data)
    with pytest.raises(PermissionError):
        freeze(m, data, stage="validation")
    plan = freeze(m, data, stage="holdout")
    with pytest.raises(PermissionError):
        m.start(plan, provenance={})
    attempt = m.start(plan, provenance={"secret": 234}, human_approval="operator A")
    m.inputs(attempt)
    with pytest.raises(PermissionError, match="already released"):
        ResearchMemory(tmp_path).inputs(attempt)
    m.complete(attempt, run_backtest(strategy(), data, config_for(data)), outcome="successful")
    m.interpret(attempt, author="human", source="protected review", lesson="Hidden finding")
    assert m.review(attempt)["strategy"]["total_return"] == pytest.approx(0.002)
    assert m.history() == m.history(stage="holdout") == []
    with pytest.raises(ValueError, match="overlaps"):
        m.retire_and_replace(date(2024, 1, 4), date(2024, 1, 9), declaration="overlap")
    m.retire_and_replace(date(2024, 2, 1), date(2024, 2, 9), declaration="untouched replacement")
    new = m.start(freeze(m, data), provenance={})
    m.fail(new, reason="development failure")
    with pytest.raises(PermissionError, match="derivative"):
        m.interpret(new, author="ai", source="fixture", lesson="leak", citations=[attempt])
    with pytest.raises(PermissionError, match="derivative"):
        m.hypothesis("Leak", rationale="hidden", citations=[attempt])
    with pytest.raises(PermissionError, match="derivative"):
        m.strategy(strategy(), reason="hidden", citations=[attempt])
    assert [r["attempt"] for r in m.history()] == [new]
    assert m.history()[0]["lessons"] == []
    assert [e["action"] for e in m.access_history()] == [
        "protect", "denied", "release", "read", "retire", "protect", "access",
    ]


def test_two_workers_one_release_and_no_retry_after_restart(tmp_path):
    m = ResearchMemory(tmp_path)
    protect(m)
    plan = freeze(m, prices(), stage="holdout")

    def request(_):
        try:
            return ResearchMemory(tmp_path).start(plan, provenance={}, human_approval="operator")
        except PermissionError:
            return None

    with ThreadPoolExecutor(max_workers=2) as workers:
        attempts = [a for a in workers.map(request, range(2)) if a]
    assert len(attempts) == 1
    m.inputs(attempts[0])
    m.fail(attempts[0], reason="crash after release", interrupted=True)
    assert request(None) is None
    assert [e["action"] for e in m.access_history()].count("release") == 1
    assert m.history() == []


def test_interrupted_publication_keeps_attempt_unfinished(tmp_path, monkeypatch):
    from stratforge_research import research_memory

    memory = ResearchMemory(tmp_path)
    data = prices()
    attempt = memory.start(freeze(memory, data), provenance={})
    result = run_backtest(strategy(), data, config_for(data))
    original = research_memory.publish

    def crash_after_publish(directory, content):
        original(directory, content)
        raise OSError("worker stopped after artifact write")

    with monkeypatch.context() as patch:
        patch.setattr(research_memory, "publish", crash_after_publish)
        with pytest.raises(OSError):
            memory.complete(attempt, result, outcome="successful")
    recovered = ResearchMemory(tmp_path)
    assert recovered.history(state="running")[0]["evidence"] is None
    recovered.complete(attempt, result, outcome="successful")
    assert recovered.history()[0]["evidence"]["strategy"]["total_return"] == pytest.approx(0.002)
    assert len(list(recovered.artifacts.iterdir())) == 2


def test_attempt_filters_and_citations(tmp_path):
    m = ResearchMemory(tmp_path)
    data = prices()
    key = freeze(m, data)
    first = m.start(key, provenance={})
    m.fail(first, reason="timeout")
    second = m.start(key, provenance={})
    m.fail(second, reason="another timeout")
    m.interpret(second, author="human", lesson="Inspect source availability",
                source="local log", citations=(first,))
    latest = m.history(limit=1)[0]
    assert latest["claim"]["definition"]["claim"] == "Reversals"
    assert latest["lessons"][0]["citations"] == [first]
    assert m.history(strategy="absent") == []
    assert len(m.history(hypothesis=latest["plan"]["hypothesis"], state="failed")) == 2
    assert m.history(symbol="TEST' OR 1=1 --") == []


def test_mixed_dates_and_previous_access_cannot_be_reclassified(tmp_path):
    m = ResearchMemory(tmp_path)
    freeze(m, prices())
    with pytest.raises(ValueError, match="overlaps"):
        protect(m)
    m.protect(date(2024, 1, 4), date(2024, 1, 8), declaration="new period")
    mixed = market_data(["2024-01-03", "2024-01-04"], opens=[9, 10], closes=[11, 12])
    for stage in ("discovery", "validation", "holdout"):
        with pytest.raises(PermissionError):
            freeze(m, mixed, stage=stage)


def test_holdout_changes_do_not_change_refinement_view(tmp_path):
    for final in (8, 12):
        m = ResearchMemory(tmp_path / str(final))
        protect(m)
        data = prices(final)
        key = freeze(m, data, stage="holdout")
        attempt = m.start(key, provenance={}, human_approval="owner")
        m.inputs(attempt)
        m.complete(attempt, run_backtest(strategy(), data, config_for(data)), outcome="successful")
        m.interpret(attempt, author="ai", source="protected", lesson=str(final))
        assert m.history(limit=1) == []
        assert m.history(symbol="TEST", state="successful") == []


def test_holdout_failure_is_private_and_old_attempt_cannot_reopen(tmp_path):
    m = ResearchMemory(tmp_path)
    protect(m)
    plan = freeze(m, prices(), stage="holdout")
    attempt = m.start(plan, provenance={}, human_approval="owner")
    m.inputs(attempt)
    m.fail(attempt, reason="error contains a protected price")
    assert m.history(state="failed") == []
    other = freeze(m, prices(), stage="holdout", analysis={"different": True})
    with pytest.raises(PermissionError):
        m.start(other, provenance={}, human_approval="retry")
    with pytest.raises(PermissionError):
        m.inputs(attempt)


def test_exact_approval_does_not_authorize_a_second_data_read(tmp_path):
    m = ResearchMemory(tmp_path)
    protect(m)
    key = freeze(m, prices(), stage="holdout")
    attempt = m.start(key, provenance={}, human_approval="owner")
    with pytest.raises(PermissionError, match="released first"):
        m.complete(attempt, run_backtest(strategy(), prices(), config_for(prices())),
                   outcome="successful")
    m.inputs(attempt)
    m.retire_and_replace(date(2024, 2, 1), date(2024, 2, 9), declaration="new dates")
    with pytest.raises(PermissionError, match="Retired"):
        m.inputs(attempt)
    assert m.history() == []


def test_fixed_artifact_digest_and_format_version(tmp_path):
    from stratforge_research.research_artifacts import publish, read_verified, unpack

    # Published SHA-256 test vector for three ASCII bytes.
    key = publish(tmp_path, b"abc")
    assert key == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    (tmp_path / key).write_bytes(b"abd")
    with pytest.raises(ValueError, match="digest"):
        read_verified(tmp_path, key)
    with pytest.raises(ValueError, match="version"):
        unpack('{"version":2,"payload":{}}')


def test_existing_plan_rejects_changed_configuration_and_serialized_inputs(tmp_path):
    m = ResearchMemory(tmp_path)
    data = prices()
    plan = freeze(m, data)
    attempt = m.start(plan, provenance={})
    body, _ = m.inputs(attempt)
    assert backtest_config_from_dict(body["config"]).initial_capital == 1000
    other = run_backtest(strategy(), data, config_for(data, initial_capital=2000))
    with pytest.raises(ValueError, match="experiment"):
        m.complete(attempt, other, outcome="successful")
    assert m.history()[0]["state"] == "running"


def test_same_market_different_retrieval_time_keeps_provenance(tmp_path):
    from datetime import timedelta

    m = ResearchMemory(tmp_path)
    data = prices()
    newer = replace(data, metadata=replace(
        data.metadata, retrieved_at=data.metadata.retrieved_at + timedelta(seconds=1)
    ))
    assert freeze(m, data) != freeze(m, newer)
    with pytest.raises(ValueError):
        freeze(m, data, analysis={"invalid": float("nan")})
