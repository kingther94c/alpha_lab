# alpha_lab

A personal quant workbench in two legs: **research** (`src/alpha_lab/`, notebook-first,
package-backed) finds edges; **execution** (`src/quant_bot_manager/`) runs them as paper/live bots.

Scope:
- Backtesting, cross-sectional factor research, exposure comparison
- Regime analysis, risk decomposition
- Stats / ML experimentation, occasional LLM experiments
- Assets: ETFs, futures, FX, rates
- Data: public APIs / public web, IBKR workflows later, occasional PDF / fund-page scrapes

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # both legs + pytest/ruff (dev includes the execution extra)
```

Extras:

```bash
pip install -e ".[execution]"      # ccxt, streamlit — the bot + cockpit (quant_bot_manager)
pip install -e ".[ml]"             # lightgbm — the ML notebooks
pip install -e ".[backtesting]"    # backtrader (cross-check tests skip without it), vectorbt
pip install -e ".[optimization]"   # cvxpy, riskfolio-lib
pip install -e ".[llm]"            # anthropic, openai, tiktoken
```

## Layout

```
configs/         YAML configs for reusable settings
data/
  raw/           untouched source data, incl. dated snapshots/ of vendor pulls (gitignored contents)
  interim/       cleaned / intermediate
  features/      engineered features
  results/       backtest / research outputs
  private/       local-only secrets, fixtures, private downloads (fully gitignored)
notebooks/       exploratory work (00_sandbox.ipynb + topic subfolders)
reports/         rendered reports (gitignored contents)
src/alpha_lab/           research package (see "Package modules")
src/quant_bot_manager/   execution leg: strategies / brokers / core runner / ui / cli
scripts/         one-click demo stack, report generators
docs/            architecture, contracts, decision records, roadmap
tests/           fast tests for the load-bearing helpers (no network)
```

## Quickstart

1. Copy `.env.example` → `.env` and fill in keys you need.
2. Open `notebooks/00_sandbox.ipynb`.
3. Start exploring. When a helper feels reusable, lift it into `src/alpha_lab/`.

```python
from alpha_lab.utils.paths import PROJECT_ROOT, DATA_DIR
from alpha_lab.analytics.returns import simple_returns, sharpe
```

## Research → execution (mock trading)

`alpha_lab` *finds* edges; the **`quant_bot_manager`** leg *runs* them as mock/live bots (brokers,
runner, CLI, Streamlit cockpit). End-to-end workflow — research loop, the target-weight handoff,
running & monitoring a bot, risk/kill-switch, going live:
**[docs/research_to_execution.md](docs/research_to_execution.md)**.

One-click mock stack (Binance **demo** funds) — starts the bot + the cockpit:

```bash
make demo-up                         # start mock bot + cockpit
# alternatives:  ./scripts/demo.sh up   |   D:/conda/envs/py313/python.exe scripts/demo.py up
# cockpit -> http://localhost:8501   ·   *-down to stop   ·   *-status for health
```

## Where things go

| Kind of code                                   | Where                              |
|------------------------------------------------|------------------------------------|
| One-off exploration                            | `notebooks/`                       |
| Reusable transformations / analytics           | `src/alpha_lab/<submodule>/`       |
| Shared reusable parameters                     | `configs/*.yaml`                   |
| Temporary research params                      | Inline in the notebook             |
| Secrets / API keys                             | `.env` (gitignored)                |
| Private data, private fixtures                 | `data/private/` (gitignored)       |

## Package modules

The research pipeline is `data → features → weights → backtest → decision`:

- `data/` — loaders (yfinance, FRED incl. the cash rate, Kenneth French, early gold and commodities, Binance Vision klines + funding,
  congressional disclosures, Polymarket, local files), dated write-once snapshots of revisable
  vendor data, calendars, alignment / forward returns / OHLCV resampling, and the audited
  PM-holdout lock
- `features/` — transforms (zscore, winsorize, rank, train-only `Standardizer`) and the leak-safe
  intraday feature set
- `portfolio/` — equal-weight / inverse-vol / momentum / mean-variance weights, vol targeting
- `strategies/` — named target-weight functions: the P7 crypto book, multi-asset trend, composite and
  macro state, the congressional-flow book, sector and country momentum
- `backtest/` — the vectorized engine (1-bar lag, commission, slippage, funding, cost of cash),
  cost scenarios, metrics, an optional Backtrader cross-check
- `analytics/` — returns, IC (scalar and per date), quantile returns, risk contributions, event study
- `stats/` — rolling OLS; bootstrap Sharpe CI, deflated Sharpe, Newey-West t-stat
- `ml/` — the forecast layer: holdout-masked labels, walk-forward fit/predict with purging,
  skill against a naive baseline; walk-forward and purged K-fold splitters, block bootstrap
- `reporting/` — plotly charts
- `utils/` — paths, config, cache, logging, the append-only run log
- `llm/` — placeholder

Execution (`src/quant_bot_manager/`) imports research, never the reverse.

## Testing

```bash
pytest -q
ruff check .
```

## Philosophy

Fast iteration first. Reusable helpers second. Reports optional later. Don't dump everything into notebooks forever — once logic is reused twice, move it into `src/alpha_lab/`.

## Docs

Durable knowledge lives under `docs/` — start at [`docs/README.md`](docs/README.md):

- [Research → execution guide](docs/research_to_execution.md) — operate the full pipeline as a mock bot (CLI, cockpit, risk, going-live gates).
- [Architecture](docs/architecture/alpha_lab_architecture.md) — directory ownership.
- [Research artifact contracts](docs/contracts/research_artifacts.md) — shapes of universes, panels, weights, backtest results.
- [Strategy research notebook template](notebooks/_templates/strategy_research_template.md) — start every new study from this outline.
- [Decision record template](docs/research_decisions/template.md) — close every study with a verdict.
- [Notebook → package backlog](docs/backlog/notebook_to_package_backlog.md) — running list of patterns to lift.
- [Roadmap](docs/ROADMAP.md) — milestone plan for the package.
