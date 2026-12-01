# Canonical portfolio — mentor review

Start with `notebooks/01_methods_and_results.ipynb`. This package contains four Jupyter notebooks, executable Python source, weekly market data, saved strategy histories and trades, frozen parameters, saved parameter-search evaluations, and ready-made plots.

The package is for reviewing the **existing selected portfolio**, not choosing a new set of strategies. It does not download data, optimize parameters, place trades, publish a repository, or invite collaborators.

## Run

Use Python 3.12. From this folder:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux instead:
# source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open the notebooks in numerical order and use **Restart Kernel and Run All**. Committed notebooks include outputs, so the results can also be read without executing them. HTML copies are in `reports/notebooks/`.

| Notebook | What it does |
|---|---|
| 01 Methods and results | Explains definitions; reproduces IS/later/full Sharpe, annual returns, drawdowns and entry frequency; reconciles the saved PDF tables |
| 02 Rolling Sharpe and drawdowns | Trailing 156-week Sharpe, underwater paths, and trailing 156-week maximum drawdown; window length is editable |
| 03 Parameter sensitivity | PSA interpreted as parameter-sensitivity analysis; plots exact saved axial observations around selected settings, with coverage and original fitting dates |
| 04 Frozen raw-data replay | Reruns all 14 frozen families from the included market data and reconciles their account histories and closed-trade totals |

For script-only execution, `python run_review.py` recomputes metrics and plots. `python run_review.py --replay` also performs the frozen raw-data replay. First execution may take a few minutes while Numba compiles the existing execution functions.

## Scope and dates

- Assets: SPX, XAUUSD, NDX, XOM. Weekly Friday labels.
- Common evaluation: **1985-02-01 through 2026-11-13**.
- In sample: through **2014-12-31**. Later/OOS label: **2015-01-01 onward**.
- Continuous replay starts flat in 1985 and carries positions through the split. The full-history result is not a new optimization or a concatenation of separately restarted backtests.
- Earlier raw bars only initialize indicators for this common-period replay. `provenance/market_sources.csv` distinguishes the raw first bar from the first evaluation bar.
- Saved PSA grids retain their **original asset-specific IS fitting windows**, which can start earlier than 1985. Each plot records that window. Plotting saved evaluations does not rerun those searches.
- The final selection was reviewed using both earlier and later performance; **later results are not untouched validation of the final portfolio**. Nasdaq ER A was also adopted after full-history/later review.

## Portfolio and calculation conventions

The four assets each receive 25% of a $100,000 total fixed entry allocation. Families are equally weighted within an asset and sleeves equally weighted within a family: 14 families, 44 entry slots. Flat sleeves retain cash. New trade entry dollars do not compound. Family and asset histories are presented standalone at $100,000; their actual portfolio contributions are scaled by their weights.

Original simulation engines use a $1 million accounting ledger with a $100,000 entry budget. The review histories subtract $900,000 from equity and cash, preserving trades and dollar P&L. Positive cash and account solvency are not inferred from the original ledger; actual cash/exposure data are supplied. No futures contract multipliers, roll costs, financing, collateral yield, margin calls or liquidation model is introduced. These are index/spot/equity research histories, not a futures execution backtest.

Existing strategy costs are 0.10% per side and one native tick. Most fills use the next observed weekly open after a completed close signal; SPX Donchian retains its existing gap-aware resting-stop execution. Exact timing, rounding, ATR initialization and signal definitions are in `src/review/engines/` and the adoption records. No dividends or cash interest are added.

- **Original strategy Sharpe:** weekly net dollar P&L mean / sample standard deviation × sqrt(52); zero risk-free rate. Dividing by the constant $100,000 gives the same Sharpe.
- **Asset Sharpe:** weekly price-percentage changes. The page-one four-asset composite is the arithmetic mean of the four weekly returns (equal weekly weights). These are not identical economic inputs to fixed-dollar strategy P&L. The package also supplies strategy account-return Sharpe explicitly, without replacing the requested PDF convention.
- **Annual strategy return:** each year's net marked P&L / that year's average weekly-close original entry-cost capital in open positions. Flat weeks count as zero; idle cash is excluded. This is not return on the initial $100,000, CAGR, or sum of all purchase amounts. Annual ratios are averaged arithmetically. Full-year averages exclude partial 1985 and 2026. Zero-capital years are undefined and excluded, with valid counts shown.
- **Annual asset return:** year-end weekly close / prior-year final weekly close − 1. The annual four-asset row averages those four returns, representing equal allocations at the start of each year. It differs from the weekly-weight composite used for Sharpe.
- **Mark-to-market drawdown:** peak-to-trough fall in equity, including open and closed positions. **Closed-trade drawdown:** peak-to-trough fall in cumulative net results of completed trades, including both entry and exit costs at closure.
- Dollar drawdown divided by initial $100,000 and percentage drawdown divided by each series' running account peak are separate columns. Subperiod peaks start at the opening value (prior weekly close for later); the account and positions do not restart. Full-period drawdown includes falls crossing the split.
- **Buy-and-hold drawdown reference:** $25,000 in each asset at the initial 1985 close, then fixed shares with drifting weights; no rebalancing or simulated benchmark costs. It is not the weekly-weight Sharpe composite or the annual-return composite. Exposure is not matched to the strategy.
- **Entries/year:** each sleeve entry counts separately; not closed round trips. Counts are added when blending strategies; dollars are weighted.

## Rolling charts

The default rolling window is 156 weekly observations (about three years), with a full window required. Annualization is sqrt(52). Windows are trailing, never centered; a window can contain both sides of January 2015 without using future data. The first strategy observation includes the historical zero-P&L week; price returns require two prices.

Each chart shows original P&L Sharpe, separately labeled account-return Sharpe, mark-to-market/closed-trade underwater paths relative to initial allocation, account-peak underwater comparisons, and trailing-window maximum drawdown. Underwater paths use since-inception peaks. Trailing maximum drawdown recomputes peaks *inside each window*, including the value immediately before its first return; it is not a rolling maximum of the since-inception underwater path. Drawdowns in underwater charts are negative, while reported maximum losses are positive. All are weekly-close observations.

## Parameter sensitivity (PSA)

`data/psa/` contains saved IS evaluations, including broad search tables, not a newly optimized result. Charts hold other coordinates fixed and show only saved observations within a small numeric neighborhood. MSA's MA types, Price's MA type, Cross's ratio-gate setting, and ER's exit buffer stay fixed. Missing points are not interpolated. Individual sleeve PSA is explicitly distinguished from combined family/portfolio performance; Donchian and Cross parameter tuples describe their joint strategies. Parameter encodings and units are on the plot axes. `results/psa_coverage.csv` records whether each canonical point is present; `results/psa_local_points.csv` includes Sharpe and drawdown at plotted points. These small axial slices do not establish joint robustness in all dimensions.

`provenance/canonical_selection_audit.csv` and `selection_robust_rank.json` retain the earlier selection audit, including Nasdaq MSA and gold TCVD. Their original study windows can differ from the common-period summary. The saved-candidate inventory is a bounded record of investigated alternatives, not every possible strategy.

## Folder map and verification

`config/` — frozen selected families, exact settings, date protocol and PSA sources.

`data/market/` — original normalized weekly OHLC/time/volume inputs, with warm-up history. Only relevant market-data columns are included; price values are unchanged.

`data/histories/` and `data/trades/` — 14 standalone continuous family histories and closed-trade logs. Open positions remain in the account histories; the logs contain completed trades.

`src/review/engines/` — portable versions of the original execution functions. Their function bodies were retained; local path/import adapters replace dependencies on the author's workspace. The Cross adapter reconstructs its existing input features. `provenance/source_manifest.json` lists original source hashes; the optional raw-data replay checks numerical parity for every family.

`data/reference/` — saved values used for reconciliation, not input to the recalculated metrics.

`results/` — reproduced metrics, rolling data, PSA points, validation records and PNGs. `reports/` — the existing three-page PDF, plot PDFs and notebook HTML.

`MANIFEST.sha256` records the delivery file hashes. `python verify_manifest.py` verifies the files before changes; rerunning notebooks can change generated outputs.

## Share via GitHub

This folder is prepared as a local Git repository. No remote repository has been created or account invitation sent. To share it, create an empty private GitHub repository under your account, add its URL as `origin`, and push the local branch. Then invite `quant-rick` through that repository's access settings. The supplied market data comes from existing third-party chart exports; no new redistribution license is granted by this package.

The ZIP is also usable directly: extract it, follow the Run section, and create a Git repository in the extracted folder if desired. The ZIP excludes local environments, caches and Git internals.
