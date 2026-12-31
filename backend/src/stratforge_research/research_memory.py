"""Single-user, append-only experiment ledger. Only history() is for refinement."""

from contextlib import closing, contextmanager
from dataclasses import asdict
from datetime import date
from pathlib import Path
import sqlite3
from uuid import uuid4

from .backtesting import (
    BACKTEST_ENGINE_SEMANTICS_VERSION, DEFAULT_BACKTEST_LIMITS, BacktestConfig,
    BacktestResult, _experiment_fingerprint, _subset_consumed_data,
    backtest_config_fingerprint, backtest_config_to_dict, market_data_fingerprint,
)
from .models import DailyMarketData
from .performance import evaluate_performance
from .research_artifacts import digest, document, publish, read_verified, restore, snapshot, unpack
from .strategies import (
    LongOnlyStrategy, strategy_fingerprint, strategy_from_dict, strategy_to_dict, strategy_to_json,
)
from .validation import (
    MeanHypothesis, PartitionName, ValidationResult, validate_mean_hypothesis_spec,
)

_SCHEMA = """
CREATE TABLE revisions(
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, body TEXT NOT NULL
);
CREATE TABLE parents(
    child TEXT REFERENCES revisions, parent TEXT REFERENCES revisions,
    PRIMARY KEY(child,parent), CHECK(child <> parent)
);
CREATE TABLE plans(
    id TEXT PRIMARY KEY, hypothesis TEXT REFERENCES revisions,
    strategy TEXT REFERENCES revisions, stage TEXT NOT NULL,
    first_day TEXT NOT NULL, last_day TEXT NOT NULL, snapshot TEXT NOT NULL,
    experiment TEXT NOT NULL, body TEXT NOT NULL,
    created TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE attempts(
    id TEXT PRIMARY KEY, plan TEXT NOT NULL REFERENCES plans, provenance TEXT NOT NULL,
    started TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE outcomes(
    attempt TEXT PRIMARY KEY REFERENCES attempts,
    state TEXT NOT NULL CHECK(state IN ('successful','unsuccessful','inconclusive','failed','interrupted')),
    evidence TEXT, failure TEXT, finished TEXT DEFAULT CURRENT_TIMESTAMP,
    CHECK((state IN ('failed','interrupted')) = (evidence IS NULL))
);
CREATE TABLE lessons(
    id TEXT PRIMARY KEY, attempt TEXT NOT NULL REFERENCES outcomes,
    body TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE events(
    action TEXT NOT NULL, first_day TEXT NOT NULL, last_day TEXT NOT NULL,
    plan TEXT REFERENCES plans, details TEXT NOT NULL, recorded TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE UNIQUE INDEX single_read ON events(first_day) WHERE action='read';
CREATE UNIQUE INDEX single_release ON events(first_day) WHERE action='release';
CREATE INDEX attempts_by_plan ON attempts(plan);
CREATE INDEX lessons_by_attempt ON lessons(attempt);
CREATE INDEX plans_by_stage ON plans(stage, first_day, last_day);
PRAGMA user_version = 1;
"""


def _text(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected nonempty text")
    return value


def _key(body: str) -> str:
    return digest(body.encode())


def _public_source(db, attempt: str) -> None:
    if _attempt(db, attempt)["stage"] == PartitionName.HOLDOUT:
        raise PermissionError("Protected derivative")
    if not db.execute("SELECT 1 FROM outcomes WHERE attempt=?", (attempt,)).fetchone():
        raise ValueError("Unfinished citation")


def _active(db):
    return db.execute(
        """SELECT first_day,last_day FROM events WHERE action='protect'
           AND first_day NOT IN (SELECT first_day FROM events WHERE action='retire')"""
    ).fetchone()


def _available(db, first, last):
    if first > last:
        raise ValueError("Reversed period")
    if db.execute(
        """SELECT 1 FROM plans WHERE first_day <= ? AND last_day >= ?
           UNION ALL SELECT 1 FROM events WHERE action IN ('protect','discovery_snapshot','discovery_fetch')
           AND first_day <= ? AND last_day >= ?""", (last, first, last, first)
    ).fetchone():
        raise ValueError("Period overlaps recorded history")


def _plan(db, key):
    row = db.execute("SELECT * FROM plans WHERE id=?", (key,)).fetchone()
    if row is None:
        raise KeyError("Unknown plan")
    return row


def _attempt(db, key):
    row = db.execute("SELECT plan FROM attempts WHERE id=?", (key,)).fetchone()
    if row is None:
        raise KeyError("Unknown attempt")
    return _plan(db, row["plan"])


class ResearchMemory:
    """Trusted local operator interface. Keep the path outside the source tree."""

    def __init__(self, directory: str | Path):
        root = Path(directory).expanduser()
        self.artifacts = root / "artifacts"
        self.artifacts.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.database = root / "research.sqlite3"
        with self._transaction() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                for statement in _SCHEMA.split(";"):
                    if statement.strip():
                        db.execute(statement)
                for table in ("revisions", "parents", "plans", "attempts", "outcomes",
                              "lessons", "events"):
                    for action in ("UPDATE", "DELETE"):
                        db.execute(f"""CREATE TRIGGER immutable_{table}_{action}
                            BEFORE {action} ON {table}
                            BEGIN SELECT RAISE(ABORT, 'immutable history'); END""")
            elif version != 1:
                raise ValueError("Unsupported research ledger version")

    @contextmanager
    def _transaction(self, *, write=True):
        with closing(sqlite3.connect(self.database, isolation_level=None)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA recursive_triggers=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()

    def _revision(self, kind, definition, parents, reason, citations):
        if not isinstance(parents, (list, tuple)) or len(set(parents)) != len(parents):
            raise ValueError("Expected distinct parents")
        if not isinstance(citations, (tuple, list)):
            raise ValueError("Expected cited attempts")
        body = document({"citations": list(citations), "kind": kind, "definition": definition,
                         "parents": sorted(parents), "reason": _text(reason)})
        key = _key(body)
        with self._transaction() as db:
            for cited in citations:
                _public_source(db, cited)
            for parent in parents:
                if not db.execute("SELECT 1 FROM revisions WHERE id=? AND kind=?",
                                  (parent, kind)).fetchone():
                    raise ValueError("Unknown or incompatible parent")
            # A new child can only point to already published immutable revisions.
            if not db.execute("SELECT 1 FROM revisions WHERE id=?", (key,)).fetchone():
                db.execute("INSERT INTO revisions VALUES(?,?,?)", (key, kind, body))
                db.executemany("INSERT INTO parents VALUES(?,?)", [(key, p) for p in parents])
        return key

    def hypothesis(
        self, claim: str | MeanHypothesis, *, rationale: str, parents=(), citations=(),
    ) -> str:
        definition = (asdict(validate_mean_hypothesis_spec(claim))
                      if isinstance(claim, MeanHypothesis) else {"claim": _text(claim)})
        return self._revision("hypothesis", definition, parents, rationale, citations)

    def strategy(
        self, candidate: LongOnlyStrategy, *, reason: str, parents=(), citations=(),
    ) -> str:
        return self._revision("strategy", strategy_to_dict(candidate), parents, reason, citations)

    def revision(self, key: str) -> dict:
        with self._transaction(write=False) as db:
            row = db.execute("SELECT body FROM revisions WHERE id=?", (key,)).fetchone()
            if not row or _key(row["body"]) != key:
                raise ValueError("Missing or corrupt revision")
            return unpack(row["body"])

    def protect(self, start: date, end: date, *, declaration: str) -> None:
        """Human attestation of previously untouched inclusive exchange dates."""
        self._protect(start, end, declaration, retire=False)

    def retire_and_replace(self, start: date, end: date, *, declaration: str) -> None:
        self._protect(start, end, declaration, retire=True)

    def _protect(self, start, end, declaration, *, retire):
        if type(start) is not date or type(end) is not date:
            raise ValueError("Expected calendar dates")
        first, last = start.isoformat(), end.isoformat()
        details = document({"declaration": _text(declaration)})
        with self._transaction() as db:
            active = _active(db)
            if bool(active) != retire:
                raise ValueError("Explicit retirement requires an active period")
            _available(db, first, last)
            if retire:
                db.execute("INSERT INTO events(action,first_day,last_day,details) VALUES('retire',?,?,?)",
                           (*active, details))
            db.execute("INSERT INTO events(action,first_day,last_day,details) VALUES('protect',?,?,?)",
                       (first, last, details))

    def check_discovery(self, data: DailyMarketData) -> None:
        """Preflight only. Publication rechecks eligibility in a write transaction."""
        dates = data.frame.index.tz_convert(data.metadata.exchange_timezone)
        with self._transaction(write=False) as db:
            active = _active(db)
            if (active and dates[0].date().isoformat() <= active[1]
                    and dates[-1].date().isoformat() >= active[0]):
                raise PermissionError("Protected discovery window")

    def reserve_fetch(self, symbol: str, first: date, last: date) -> None:
        if type(first) is not date or type(last) is not date or first > last:
            raise ValueError("Invalid retrieval period")
        self._register_discovery("discovery_fetch", first.isoformat(), last.isoformat(),
                                 {"symbol": _text(symbol)})

    def _register_discovery(self, action, first, last, details):
        """Journal actual or reserved discovery exposure under the protection lock."""
        with self._transaction() as db:
            active = _active(db)
            if active and first <= active[1] and last >= active[0]:
                raise PermissionError("Protected discovery window")
            db.execute("INSERT INTO events(action,first_day,last_day,details) VALUES(?,?,?,?)",
                       (action, first, last, document(details)))

    def freeze_discovery(self, data: DailyMarketData) -> str:
        """Publish a snapshot authorized only for unprotected research."""
        raw = snapshot(data)
        frozen = restore(raw)
        dates = frozen.frame.index.tz_convert(frozen.metadata.exchange_timezone)
        key = digest(raw)
        self._register_discovery("discovery_snapshot", dates[0].date().isoformat(),
                                 dates[-1].date().isoformat(), {"snapshot": key})
        return publish(self.artifacts, raw)

    def discovery_data(self, key: str) -> DailyMarketData:
        # Check the public registration BEFORE reading a content-addressed artifact.
        with self._transaction(write=False) as db:
            if not db.execute("""SELECT 1 FROM events WHERE action='discovery_snapshot'
                               AND json_extract(details,'$.payload.snapshot')=?""", (key,)).fetchone():
                raise PermissionError("Unknown discovery snapshot")
        return restore(read_verified(self.artifacts, key))

    def record_comparison(self, snapshot_id: str, spec: dict, measured: dict) -> str:
        """Trusted quantitative writer. No strategy or trade is required for a comparison."""
        body = document({"snapshot": snapshot_id, "spec": spec, "measured": measured})
        key = _key(body)
        with self._transaction() as db:
            exposure = db.execute("""SELECT first_day,last_day FROM events
                WHERE action='discovery_snapshot' AND json_extract(details,'$.payload.snapshot')=?
                LIMIT 1""", (snapshot_id,)).fetchone()
            if not exposure:
                raise PermissionError("Unknown discovery snapshot")
            db.execute("""INSERT INTO events(action,first_day,last_day,details)
                       VALUES('discovery_comparison',?,?,?)""",
                       (*exposure, document({"comparison": key, "snapshot": snapshot_id,
                                             "report": unpack(body)})))
        return key

    def comparisons(self, snapshot_id: str, *, limit: int = 10) -> list[dict]:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Expected limit in 1..100")
        with self._transaction(write=False) as db:
            records = db.execute("""SELECT details FROM events WHERE action='discovery_comparison'
                AND json_extract(details,'$.payload.snapshot')=? ORDER BY rowid DESC LIMIT ?""",
                (snapshot_id, limit))
            output = []
            for item in records:
                entry = unpack(item[0])
                if _key(document(entry["report"])) != entry["comparison"]:
                    raise ValueError("Corrupt comparison")
                output.append(entry)
            return output

    def plan(
        self, hypothesis: str, strategy: str, config: BacktestConfig, data: DailyMarketData,
        *, stage: PartitionName, analysis: dict, code_version: str,
    ) -> str:
        """Trusted registration of all inputs, including warmup and outcome endpoints."""
        stage = PartitionName(stage)
        if not isinstance(analysis, dict) or not analysis:
            raise TypeError("Expected analysis document")
        spec = self.revision(hypothesis)
        candidate = self.revision(strategy)
        if spec["kind"] != "hypothesis" or candidate["kind"] != "strategy":
            raise ValueError("Invalid plan revisions")
        raw = snapshot(data)
        frozen = restore(raw)
        zone = frozen.metadata.exchange_timezone
        dates = frozen.frame.index.tz_convert(zone)
        # Include configured gaps and the full snapshot, including warmup.
        start = config.evaluation_start.astimezone(dates.tz).date()
        end = config.evaluation_end.astimezone(dates.tz).date()
        first = min(start, dates[0].date()).isoformat()
        last = max(end, dates[-1].date()).isoformat()
        rules = strategy_from_dict(candidate["definition"])
        consumed = _subset_consumed_data(frozen, config, DEFAULT_BACKTEST_LIMITS)
        experiment = _experiment_fingerprint(
            strategy_behavior=strategy_fingerprint(rules),
            strategy_document=digest(strategy_to_json(rules).encode()),
            config=backtest_config_fingerprint(config), data=market_data_fingerprint(consumed),
        )
        body = document({
            "hypothesis": hypothesis, "strategy": strategy, "stage": stage,
            "symbol": frozen.metadata.symbol, "snapshot": digest(raw), "experiment": experiment, "analysis": analysis,
            "config": backtest_config_to_dict(config), "code_version": _text(code_version),
            "engine": BACKTEST_ENGINE_SEMANTICS_VERSION,
        })
        key = _key(body)
        with self._transaction() as db:
            active = _active(db)
            if stage == PartitionName.HOLDOUT:
                if not active or not active[0] <= first <= last <= active[1]:
                    raise PermissionError("Holdout requires a protected snapshot")
            elif active and first <= active[1] and last >= active[0]:
                raise PermissionError("Protected observations")
            if db.execute("SELECT 1 FROM plans WHERE id=?", (key,)).fetchone():
                read_verified(self.artifacts, digest(raw))
                return key
            publish(self.artifacts, raw)
            db.execute("""INSERT INTO plans
                (id,hypothesis,strategy,stage,first_day,last_day,snapshot,experiment,body)
                VALUES(?,?,?,?,?,?,?,?,?)""",
                (key, hypothesis, strategy, stage, first, last, digest(raw), experiment, body))
        return key

    def start(
        self, plan: str, *, provenance: dict, human_approval: str | None = None,
        unique_discovery: bool = False,
    ) -> str:
        """Reserve before releasing inputs. A holdout reservation consumes the period."""
        attempt = uuid4().hex
        if not isinstance(provenance, dict):
            raise TypeError("Expected provenance document")
        details = document(provenance)
        with self._transaction() as db:
            row = _plan(db, plan)
            first, last = row["first_day"], row["last_day"]
            if unique_discovery:
                calculation = unpack(row["body"])["analysis"].get("discovery_key")
                if row["stage"] != PartitionName.DISCOVERY or not calculation:
                    raise ValueError("Expected a keyed discovery plan")
                if db.execute("""
                    SELECT 1 FROM plans p JOIN attempts a ON p.id=a.plan
                    WHERE p.stage='discovery'
                    AND json_extract(p.body,'$.payload.analysis.discovery_key')=?
                """, (calculation,)).fetchone():
                    raise FileExistsError("Existing discovery attempt")
            action = "access"
            if row["stage"] == PartitionName.HOLDOUT:
                active = _active(db)
                if not active or not active[0] <= first <= last <= active[1]:
                    raise PermissionError("Inactive holdout")
                first, last = active
                if not human_approval or not human_approval.strip() or db.execute(
                    "SELECT 1 FROM events WHERE action='release' AND first_day=?", (first,)
                ).fetchone():
                    action = "denied"
                else:
                    action = "release"
            db.execute("""INSERT INTO events(action,first_day,last_day,plan,details)
                       VALUES(?,?,?,?,?)""", (action, first, last, plan, document({
                           "attempt": attempt if action != "denied" else None,
                           "approval": human_approval, "stage": row["stage"],
                       })))
            if action != "denied":
                db.execute("INSERT INTO attempts(id,plan,provenance) VALUES(?,?,?)",
                           (attempt, plan, details))
        if action == "denied":
            raise PermissionError("Approval required or holdout already consumed")
        return attempt

    def inputs(self, attempt: str) -> tuple[dict, DailyMarketData]:
        return self._inputs(attempt, for_completion=False)

    def _inputs(self, attempt, *, for_completion):
        with self._transaction() as db:
            row = _attempt(db, attempt)
            if _key(row["body"]) != row["id"]:
                raise ValueError("Corrupt plan")
            plan = unpack(row["body"])
            if row["stage"] == PartitionName.HOLDOUT:
                if db.execute("SELECT 1 FROM outcomes WHERE attempt=?", (attempt,)).fetchone():
                    raise PermissionError("Closed holdout attempt")
                active = _active(db)
                if not active or not active[0] <= row["first_day"] <= row["last_day"] <= active[1]:
                    raise PermissionError("Retired holdout")
                read = db.execute(
                    "SELECT plan FROM events WHERE first_day=? AND action='read'", (active[0],)
                ).fetchone()
                if for_completion:
                    if not read or read["plan"] != row["id"]:
                        raise PermissionError("Holdout inputs must be released first")
                elif read:
                    raise PermissionError("Holdout inputs already released")
                else:
                    db.execute("""INSERT INTO events(action,first_day,last_day,plan,details)
                               VALUES('read',?,?,?,?)""",
                               (*active, row["id"], document({"attempt": attempt})))
        return plan, restore(read_verified(self.artifacts, plan["snapshot"]))

    def fail(self, attempt: str, *, reason: str, interrupted: bool = False) -> None:
        with self._transaction() as db:
            _attempt(db, attempt)
            db.execute("""INSERT INTO outcomes(attempt,state,failure) VALUES(?,?,?)""",
                       (attempt, "interrupted" if interrupted else "failed", _text(reason)))

    def complete(
        self, attempt: str, result: BacktestResult, *, outcome: str,
        statistics: ValidationResult | None = None,
    ) -> None:
        if outcome not in ("successful", "unsuccessful", "inconclusive"):
            raise ValueError("Expected research outcome")
        plan, data = self._inputs(attempt, for_completion=True)
        if (result.experiment_fingerprint != plan["experiment"]
                or strategy_to_dict(result.strategy) != self.revision(plan["strategy"])["definition"]):
            raise ValueError("Wrong experiment")
        report = evaluate_performance(result, data)
        if statistics is not None:
            hypothesis = self.revision(plan["hypothesis"])["definition"]
            if (not isinstance(statistics, ValidationResult)
                    or statistics.partition != plan["stage"]
                    or unpack(document(asdict(statistics.hypothesis))) != hypothesis):
                raise ValueError("Statistical evidence does not match plan")
        measured = document({
            "experiment": report.experiment_fingerprint,
            "strategy": asdict(report.strategy), "buy_and_hold": asdict(report.buy_and_hold),
            "cash": asdict(report.cash), "formula_version": report.formula_version,
            "sessions_per_year": report.sessions_per_year, "cash_yield": report.cash_yield,
            "risk_free_rate": report.risk_free_rate, "entry_policy": report.entry_policy,
            "benchmark_shares": report.benchmark_shares,
            "benchmark_status": report.entry_status, "missing_sessions": report.missing_sessions,
            "statistics": asdict(statistics) if statistics is not None else None,
        })
        key = publish(self.artifacts, measured.encode())
        with self._transaction() as db:
            db.execute("INSERT INTO outcomes(attempt,state,evidence) VALUES(?,?,?)",
                       (attempt, outcome, key))

    def interpret(
        self, attempt: str, *, author: str, lesson: str, source: str,
        citations: tuple[str, ...] = (),
    ) -> str:
        """Attach a separately attributed human or AI note to a finished attempt."""
        if author not in ("human", "ai"):
            raise ValueError("Unknown author type")
        key = uuid4().hex
        if not isinstance(citations, (tuple, list)):
            raise ValueError("Expected cited attempts")
        body = document({"author": author, "lesson": _text(lesson),
                         "source": _text(source), "citations": list(citations)})
        with self._transaction() as db:
            destination = _attempt(db, attempt)
            if destination["stage"] != PartitionName.HOLDOUT:
                for cited in citations:
                    _public_source(db, cited)
            else:
                for cited in citations:
                    _attempt(db, cited)
            db.execute("INSERT INTO lessons(id,attempt,body) VALUES(?,?,?)", (key, attempt, body))
        return key

    def access_history(self) -> list[dict]:
        """Human audit interface only."""
        with self._transaction(write=False) as db:
            return [dict(row) | {"details": unpack(row["details"])}
                    for row in db.execute("SELECT * FROM events ORDER BY rowid")]

    def history(self, *, stage=None, hypothesis=None, strategy=None, state=None, symbol=None,
                discovery_key: str | None = None,
                limit: int = 100) -> list[dict]:
        """Authorized refinement view. Filter before pagination and artifact retrieval."""
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("Expected limit in 1..1000")
        with self._transaction(write=False) as db:
            records = db.execute("""
                SELECT p.id,p.body,h.body AS claim,s.body AS rules,a.id AS attempt,a.provenance,a.started,
                       coalesce(o.state,'running') AS state,o.failure,o.evidence,o.finished
                FROM plans p JOIN attempts a ON p.id=a.plan
                JOIN revisions h ON h.id=p.hypothesis JOIN revisions s ON s.id=p.strategy
                LEFT JOIN outcomes o ON o.attempt=a.id
                WHERE p.stage != 'holdout'
                  AND (? IS NULL OR p.stage=?)
                  AND (? IS NULL OR p.hypothesis=?)
                  AND (? IS NULL OR p.strategy=?)
                  AND (? IS NULL OR coalesce(o.state,'running')=?)
                  AND (? IS NULL OR json_extract(p.body,'$.payload.symbol')=?)
                  AND (? IS NULL OR (p.stage='discovery'
                       AND json_extract(p.body,'$.payload.analysis.discovery_key')=?))
                ORDER BY a.rowid DESC LIMIT ?
            """, (stage, stage, hypothesis, hypothesis, strategy, strategy, state, state,
                  symbol, symbol, discovery_key, discovery_key, limit))
            history = []
            for record in records:
                item = dict(record)
                body = item.pop("body")
                if _key(body) != item["id"]:
                    raise ValueError("Corrupt plan")
                item["plan"] = unpack(body)
                for field, kind in (("claim", "hypothesis"), ("rules", "strategy")):
                    if _key(item[field]) != item["plan"][kind]:
                        raise ValueError("Corrupt revision")
                    item[field] = unpack(item[field])
                item["provenance"] = unpack(item["provenance"])
                item["evidence"] = self._evidence(item["evidence"])
                item["lessons"] = [unpack(note[0]) for note in db.execute(
                    "SELECT body FROM lessons WHERE attempt=? ORDER BY rowid", (item["attempt"],)
                )]
                history.append(item)
            return history

    def _evidence(self, key):
        if key is None:
            return None
        return unpack(read_verified(self.artifacts, key).decode())

    def review(self, attempt: str) -> dict | None:
        """Trusted human evidence review, including protected results."""
        with self._transaction(write=False) as db:
            row = db.execute("SELECT evidence FROM outcomes WHERE attempt=?", (attempt,)).fetchone()
            if row is None:
                raise KeyError("Unknown outcome")
            return self._evidence(row["evidence"])
