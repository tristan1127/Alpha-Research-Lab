# Alpha Research Lab

A Python experiment in cross-sectional signal selection, portfolio accounting and simulated execution. Can a broker simulator replay a backtest trade by trade and arrive at the same final account value?

**383 simulated fills · 0 pending orders · 0.00 difference in final portfolio value**

![Long-only and long-short portfolio values on synthetic data](docs/replay.svg)

## Reproduce the run

Use Python 3.12 on Linux or macOS. Windows users can use WSL2. Only installation needs network access.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m research_platform demo --output runs/example
python -m research_platform demo --output runs/example --resume
python -m unittest discover -s tests -v
```

Inspect `runs/example/report.json` for model selection, portfolio metrics and reconciliation. Use a new output directory when changing code or configuration. Resume checks the saved inputs and stage outputs before reusing them.

## From signals to fills

1. [Generate](research_platform/data.py) 320 sessions for eight synthetic assets with seed 42.
2. [Compare signals](research_platform/cross_section.py) from momentum, reversal, low volatility, ridge regression and a bounded symbolic search. Separate training, validation and test dates with gaps to keep forward labels out of adjacent splits.
3. [Backtest](research_platform/portfolio.py) long-only and long-short portfolios at the next open, with 1 bp commission and 2 bps slippage.
4. [Replay](research_platform/execution.py) the long-only fills through a persistent simulated broker and compare the resulting ledger with the backtest.

| Synthetic test | Fills | Final value | Max drawdown |
| --- | ---: | ---: | ---: |
| Long only | 383 | 99,857.05 | 3.59% |
| Long–short | 632 | 98,558.47 | 2.99% |

Both portfolios started at 100,000 and lost money. The example tests accounting consistency. It shares accounting code between replay and backtest, so agreement cannot rule out errors common to both. No live trading, market data or API credentials are required. Borrow costs, financing and liquidity constraints are outside this model.

## Scope and provenance

This standalone CLI contains the synthetic subset of Alpha Research Lab. The private historical factor experiments, original web dashboard, data providers and training scripts are excluded. [Tests](tests/test_demo.py) cover signal causality, checkpoint recovery, fill reconciliation and altered input rejection.

Derived from [AlphaMaster](https://github.com/rosemarycox5334-debug/AlphaMaster). See [NOTICE](NOTICE) and [AGPL-3.0](LICENSE).
