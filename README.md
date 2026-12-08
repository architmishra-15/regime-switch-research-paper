# Regime-switching portfolio allocation

This project contains the manuscript source and PDF, code for the NSE/HMM and basket/cash workflows, and saved numerical/backtest outputs.
[Paper here](https://zenodo.org/records/24887173)

## Important scope and reproducibility status

The manuscript's small-cost theorem is separate from the NSE and basket/cash illustrations. The Python files in this repository do **not** reproduce every numerical exhibit for the theorem. The manuscript appendix names calculation files that are not archived here, including the re-quotation, extra-coupling, paired-grid, and independent collocation solvers and their result files. The paper has been edited to identify those gaps rather than imply the files are included. The theorem tables remain reported numerical results; this repository is not a complete replication archive for them.

The original working folder contains raw market observations and cached Yahoo Finance responses. They are excluded from Git by `.gitignore` pending confirmation that redistribution is permitted. A fresh data download can differ from the saved outputs.

## Repository layout

- `Paper/main.tex` — manuscript source; bibliography is embedded.
- `Paper/Portfolio_Hedging_Optimization.pdf` — manuscript PDF.
- `Paper/audit/check_invariance_symbolic.py` and its output — symbolic identities check for the re-quotation invariance section.
- `Paper/audit/c10_attempt_log.txt` — log of the failed high-coupling solver attempt.
- `get_data.py` — downloads adjusted daily data for a fixed 12-stock basket into `Data/<year>/`.
- `get_constituents.py` — fetches current NIFTY 50 constituent information from a live source; it is not a historical constituent reconstruction.
- `calibrate_hmm.py` — two-state HMM calibration using year-wise files under `Data/`.
- `historical_test.py` — HDFCBANK–TCS historical illustration and generation of regime/backtest outputs.
- `run_basket_cash.py`, `basket_cash_hjb.py`, `hjb_solver.py` — basket/cash numerical workflow.

## CSV files

The root-level CSVs are generated outputs and are retained as reference results:

- `daily.csv` — daily observations for the historical strategies.
- `regime_predictions.csv` — filtered regime probabilities from the historical illustration.
- `results.csv` and `by_regime.csv` — aggregate historical results.
- `basket_cash_results.csv` — basket/cash solver output.
- `Data/manifest.csv` and `Data/missing_dates.csv` — data provenance and missing-date metadata.

The year-wise price files under `Data/<year>/` and cached responses under `Data/raw/` are intentionally not tracked. Do not force-add them unless the data provider's terms allow redistribution.

## Environment setup

From the repository root, using Python 3.12 or compatible:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Reproduction steps

### Historical NSE illustration

```powershell
python historical_test.py
```

If Yahoo response caches are absent, the script fetches them online, then writes the year-wise data and updates `Data/manifest.csv`, `Data/missing_dates.csv`, `training_model.json`, `regime_predictions.csv`, `daily.csv`, `results.csv`, and `by_regime.csv`. The historical test has a fixed 2014–2025 window. Provider data or adjustments can change; therefore a fresh run may not reproduce the committed CSVs exactly.

### Basket/cash calculation

After `historical_test.py` has created `training_model.json`, run:

```powershell
python run_basket_cash.py
```

This writes `basket_cash_results.csv`. Use `python run_basket_cash.py --help` for custom paths.

### Separate year-wise HMM calibration

```powershell
python get_data.py
python calibrate_hmm.py --seed 42
```

This is a separate workflow from the HDFCBANK–TCS illustration. `get_data.py` downloads the configured 12-stock basket over its configured date range; `calibrate_hmm.py` consumes the year-wise files and writes HMM outputs under `Data/`.

### Symbolic check

```powershell
python Paper\audit\check_invariance_symbolic.py
```

This requires SymPy and checks the identities listed in that script. It does not verify the stochastic-control theorem, asymptotic proof, PDE solves, or numerical tables.

### Compile the manuscript

With a LaTeX distribution installed, run from the repository root:

```powershell
Set-Location Paper
New-Item -ItemType Directory -Path build -Force | Out-Null
pdflatex -output-directory=build -interaction=nonstopmode -halt-on-error main.tex
pdflatex -output-directory=build -interaction=nonstopmode -halt-on-error main.tex
Copy-Item build\main.pdf Portfolio_Hedging_Optimization.pdf -Force
Set-Location ..
```

The bibliography is embedded in `main.tex`; there are no separate BibTeX or figure files. The PDF in this folder was rebuilt after correcting the provenance statements. It therefore differs from Zenodo version 1 (DOI `10.5281/zenodo.24887172`); the existing Zenodo record is unchanged. Publish a new Zenodo version only if this revision is ready to replace it.

## Licensing

The Zenodo paper record uses CC BY 4.0. That does not license the Python code or downloaded market data. The code itself is licensed under Apache 2.0. Check data-provider terms before publishing downloaded observations.
