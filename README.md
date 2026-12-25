# Measuring Risk Through Global Hubs

Code and results for the paper **"Measuring Risk Through Global Hubs: Value-at-Risk and
Crisis Protection for Indian and US Equities"**, submitted to QRD 2027
(Conference on Quant, Risk & Data, IIT Bombay).

Authors: Krrish Singhania, Mukund Saraf, Adyant Jha, Shourrya Gupta, Sahil Patel and T. V. Ramanathan
(Plaksha University).

## What is in this repository

```
code/          volatility models, backtests, portfolios and stress tests (the main study)
hub_screen/    the stock-hub screen and Bayesian VECM stage; cluster/ holds its Slurm job scripts
results/       summary results behind the tables and figures (CSV and JSON); no daily series
make_figures.py  draws the result figures of the paper from results/
data/          empty: raw LSEG data go here (licensed, not included)
```

| Paper section | Script | Result |
|---|---|---|
| 5.1 Index parameters and VaR in India and the US | `code/p2_index.py`, `code/p2_stocks.py` | `results/index_*.csv`, `results/stock_*.csv` |
| 5.2 VaR at 1%, 2.5% and 5%; HubGARCH against Student-t GARCH | `code/p2_index.py`, `code/p5_checks.py` | India: 51, 109 and 223 breaches (47, 117 and 234 expected); passes all tests |
| 5.2-5.3 Ablation of the inputs, skewed-t GJR-HubGARCH, ridge penalty, SPA test | `code/q1_ablation.py`, `code/q3_extra.py`, `code/q2_evaluate.py` | `results/q1_*.csv`, `results/q2_*.csv` |
| 5.4 Further benchmarks (GED, NIG, Laplace, CAViaR, boosted trees, PCA index) | `code/p4_index.py`, `code/p4_ml.py` | `results/p4_index_summary.csv`, `results/p5_tick.csv` |
| 5.5 Size versus direction, stock by stock | `code/p3_size_direction.py tradable` | Hubs inform about size, not direction |
| 5.6 Forecast accuracy, 363 Indian and 479 US stocks | `code/g01_forecasts.py`, `code/g02_evaluate.py`, `code/stock_robustness.py` | Fat tails beat Gaussian regime switching |
| 5.7 97.5% expected-shortfall backtest | `code/q2_evaluate.py` | `results/q2_coverage.csv`, `results/q3_msgarch_es.csv` |
| 5.7 Basel zones and capital | `code/e03_index_tail_models.py`, `code/e01_index_extensions.py` | `results/extensions/tail_*_basel.csv` |
| 5.8 Volatility-managed index and historical crises | `code/g04_stress_hist.py`, then `code/p5_books.py` | Worst fall 62% to 49% (India), 54% to 24% (US), 2008-2026 |
| 5.9 Crash warning and spillovers | `code/e01_index_extensions.py` | AUC 0.77 in both markets |
| 5.10 Fully invested portfolios | `code/g03_portfolio.py`, `code/e02_stock_extensions.py`, `code/e04_dcc.py` | Volatility 35% (India) and 25% (US) lower |
| Preliminary test, 54,147 stock-hub pairs | `hub_screen/` | Links do not predict direction |

HubGARCH is called `GARCH-X` in the code and result files. `p5_books.py` sets the volatility target of each year from
earlier data only; it replaces the managed-index columns written by `g04_stress_hist.py`, which used a 2008-2013 median.
`gmodels_levels.py` is `gmodels.py` with VaR at the 1%, 2.5% and 5% levels.

`code/gmodels.py` holds all eleven volatility models; `code/mdata.py` builds the data, samples and hub
regressors used by every script.

## Setup

Python 3.11 or later:

```bash
pip install -r requirements.txt
```

## Reproducing the paper

**1. Six figures from the stored results (no data needed, about a minute).** The other five result figures show daily
series, so they are skipped until step 2 has been run:

```bash
python make_figures.py --out figures
```

**2. Full re-run from raw data (needs an LSEG Workspace licence).** From the repository root:

```bash
python code/d01_fetch_market.py india us
python code/g01_forecasts.py india && python code/g01_forecasts.py us
python code/g02_evaluate.py india && python code/g02_evaluate.py us
python code/g03_portfolio.py india && python code/g03_portfolio.py us
python code/g04_stress_hist.py india && python code/g04_stress_hist.py us
python code/e01_index_extensions.py && python code/e02_stock_extensions.py
python code/e03_index_tail_models.py && python code/e04_dcc.py
python code/p2_index.py && python code/p2_stocks.py
python code/p3_size_direction.py tradable
python code/p4_index.py && python code/p4_ml.py
python code/p5_books.py && python code/p5_checks.py
python code/q1_ablation.py && python code/q3_extra.py && python code/q2_evaluate.py
```

The hub screen runs on a Slurm cluster: copy the repository to `~/fbsb` and run
`bash hub_screen/cluster/submit_all.sh`.

## Study design

* Stock models: estimated on 2014-2021 and frozen; settings chosen on 2022-2023; results reported on
  January 2024 to October 2026, plus an untouched forward month to 27 November 2026.
* Index models: re-estimated every January on all data since 2005, so every day of 2008-2026 is out of sample.
* Stress-test pass criteria were written down before the tests were run.
* All trading results include a two-day delay and 10 basis points of costs per trade.

## Data

All market data come from LSEG Workspace and are licensed, so raw prices are not included; see
`data/README.md`. The `results/` folder holds
estimated parameters and summary statistics only. Daily returns, and daily series from which returns could be worked
out, are left out; the scripts write them when run with LSEG data.
