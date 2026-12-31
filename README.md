# StratForge

StratForge is a personal-first quantitative research project. Its goal is to
help an individual investigate trading ideas against their own objectives,
risk tolerance, and investment horizon.

The proposed autonomous research workflow would generate, test, and refine
hypotheses using market data, financial literature, news, economic indicators,
and records of previous experiments. Each revision would retain its sources,
assumptions, and results, including unsuccessful trials.

The platform is intended to combine deterministic quantitative tools with an
LLM-assisted research workflow. Quantitative tools are responsible for
authoritative calculations and backtest results. The LLM is responsible for
hypothesis generation, experiment planning, tool selection, and interpretation.

## Project status

StratForge is in early development. The repository currently contains:

- A TypeScript command-line portfolio analyzer.
- Typed models for portfolio positions and analysis results.
- Calculations for market value, profit and loss, portfolio weight, position
  return, total return, largest position, and best-performing position.
- A hard-coded sample portfolio.
- A minimal React and TypeScript frontend shell configured with Vite.

The current frontend is not connected to a backend or the portfolio analyzer.

The Python research package supports daily historical retrieval, strategy
backtesting, statistical validation, and deterministic performance comparisons.
Local SQLite research history is available. Automated orchestration remains proposed.

From the backend directory, use the existing Python environment to run
`python -m pytest tests/test_performance.py`. After running a backtest:

```python
from stratforge_research import evaluate_performance

report = evaluate_performance(result, data)
print(report.entry_status, report.missing_sessions)
print(report.strategy.total_return, report.excess_percentage_points)
print(report.strategy.unavailable)
```

Check the benchmark status before interpreting excess returns. A rejected
purchase leaves the benchmark in cash. See the [measurement conventions](ARCHITECTURE.md#current-performance-evaluation-and-benchmarks).

For retrospective trade diagnostics, use `analyze_trades(result, data, horizons=(1, 5))`
from `stratforge_research`. Inspect `report.rows` for individual paths and
`report.groups` for eligible counts and summaries. Exit-day closes occur after
the sale. Keep these observations out of trading signals and protect the
holdout separately. See [trade diagnostics](ARCHITECTURE.md#current-retrospective-trade-diagnostics).

## Local research memory

From `backend/`, use the existing Python environment. Given a validated daily
dataset `data`, a long-only `strategy` and its backtest `config`, run this
discovery example with a private directory outside the checkout.

```python
from pathlib import Path
from stratforge_research import run_backtest
from stratforge_research.research_memory import ResearchMemory

memory = ResearchMemory(Path.home() / ".stratforge" / "research")
claim = memory.hypothesis("Entry predicts a rebound", rationale="Temporary selling pressure")
rules = memory.strategy(strategy, reason="Initial daily entry and exit rules")
plan = memory.plan(claim, rules, config, data, stage="discovery",
                   analysis={"benchmark": "buy_and_hold"}, code_version="example-v1")
attempt = memory.start(plan, provenance={"source": data.metadata.source})
_, frozen = memory.inputs(attempt)
result = run_backtest(strategy, frozen, config)
memory.complete(attempt, result, outcome="inconclusive")
memory.interpret(attempt, author="human", source="initial review",
                 lesson="Check sensitivity to costs before drawing a conclusion.")
print(memory.history(hypothesis=claim, limit=1)[0]["evidence"]["strategy"]["total_return"])
```

Use the actual source revision and environment details for real studies.
Registering the same plan returns its ID. Each explicit start records a new
attempt. For errors use `memory.fail(attempt, reason="...")`. See
[ledger and holdout policy](ARCHITECTURE.md#persistence) before handling
protected samples.

## Intended capabilities

StratForge is intended to support a bounded quantitative research process that
can:

- Personalize research around a user's investment objectives, risk tolerance,
  and investment horizon.
- Retrieve and validate historical market, fundamental, and other relevant
  financial data.
- Analyze price, volume, volatility, momentum, and fundamental characteristics.
- Discover statistical relationships, financial signals, and novel
  combinations of established indicators and strategies.
- Incorporate reputable financial research into testable hypotheses while
  preserving source provenance and distinguishing published claims from
  independently reproduced results.
- Construct and backtest strategies with configurable entry and exit rules.
- Evaluate and iteratively refine entry and exit conditions based on empirical
  results.
- Compare strategies using return, risk, drawdown, benchmark, trade, and cost
  metrics.
- Validate findings using realistic costs, out-of-sample testing, and safeguards
  against overfitting, data leakage, and look-ahead bias.
- Present evidence, visualizations, assumptions, and limitations through an
  interactive dashboard.

## Technology direction

Current technologies:

- TypeScript
- React and ReactDOM
- Vite
- Node.js and npm

Technologies under consideration:

- Python for quantitative research and agent orchestration
- NumPy, pandas, and SciPy for numerical and statistical work
- The existing Python backtesting engine and/or a library such as vectorbt
- FastAPI or an alternative API framework
- PostgreSQL or another experiment-storage approach
- An LLM API for research planning and interpretation

A monorepo containing a React/TypeScript frontend and modular Python backend is
under consideration, but it is not an approved architectural decision. The
existing Python backtesting engine will be inspected before its integration
approach or supporting technologies are selected.

## Development roadmap

### 1. Documentation and architecture review

- Document the current system and intended research methodology.
- Inspect the existing Python backtesting engine.
- Decide repository, integration, and authoritative data boundaries.

### 2. Quantitative research foundation

- Adapt or integrate a modular backtesting engine.
- Establish financial-data, strategy, metric, and validation contracts.
- Add reproducible research tools and quantitative correctness tests.

### 3. Bounded research agent

- Add structured hypothesis generation and experiment planning.
- Give the agent access only to predefined, validated tools.
- Add experiment budgets, stopping conditions, audit history, and iterative
  refinement.

### 4. Full-stack research platform

- Connect the React frontend to the quantitative backend.
- Add research controls, visualizations, comparisons, and result inspection.
- Expose authorized local history through the future application.

## Development principles

StratForge prioritizes correctness, reproducibility, modularity, maintainability,
explicit assumptions, and honest reporting of limitations. See
`ARCHITECTURE.md` for technical decisions and `AGENTS.md` for AI-assisted
development and quantitative correctness requirements.

## Disclaimer

StratForge is a research and educational project. Backtested performance does
not guarantee future results, and its output should not be treated as
personalized financial advice.
