# S&P 500 Market-Timing Research: Baseline + PCA/Autoencoder Extension

This repository is a **research implementation scaffold** intended for faculty demonstration and subsequent development. It reconstructs the central workflow of the paper *“AI-Driven Market Timing for S&P 500 Outperformance”* (monthly S&P 500 direction prediction, feature reduction, model comparison, and a simple market-timing evaluation), then provides the planned extension comparing PCA and Autoencoder representations feeding an LSTM.

## Important reproducibility note

This is **not an exact replication of the paper's reported numerical results**. The paper describes 410 monthly observations from Nov 1987–Feb 2022 and 24 variables. Its complete original feature table/data-preparation code is not bundled here. This project builds a transparent **public-data proxy dataset** from Yahoo Finance tickers and engineered monthly features. The resulting dates, features, sample count, and scores can therefore differ from the paper. Do not present generated results as the original paper's results.

## Research question

Does an Autoencoder-based nonlinear feature representation improve next-month S&P 500 return-direction forecasting compared with PCA, when the LSTM, chronological split, target, and evaluation protocol are held as consistent as possible?

## Project contents

- `notebooks/SP500_PCA_Autoencoder_LSTM.ipynb` — guided, Colab-friendly notebook.
- `src/run_experiment.py` — downloads data, creates monthly predictors, trains models, and saves metrics/backtest outputs.
- `requirements.txt` — Python dependencies.
- `data/` — downloaded data is saved here when the script runs.
- `results/` — metrics and predictions are saved here when the script runs.

## Quick start (Google Colab)

1. Upload the notebook or open it in Google Colab.
2. Run cells in order. Internet access is required for Yahoo Finance data download.
3. Save the notebook and outputs for your faculty demonstration.

## Quick start (local Python)

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/run_experiment.py
```

TensorFlow may take a little while to install. A GPU is not required for this small monthly dataset.

## Method outline

1. Download monthly S&P 500 index and auxiliary market series.
2. Engineer predictors using information available at month *t*.
3. Define target as whether the next month's S&P 500 return is positive.
4. Split chronologically into train/validation/test portions (70%/15%/15% of labeled observations).
5. Fit the scaler and representation models using training data only.
6. Compare PCA + Random Forest, PCA + SVM, PCA + LSTM, and Autoencoder + LSTM.
7. Report classification metrics and a simple allocation backtest: 100% equity when predicted positive, 50% equity when predicted negative. Transaction costs and taxes are not included.

## Leakage safeguards and caveats

- The scaler, PCA, and Autoencoder are fitted on training rows only.
- No random shuffling is used for the time-series split.
- Auxiliary tickers may have missing values or shorter histories; the script aligns and drops incomplete rows.
- `^GSPC` is a price index, not the S&P 500 total-return index. The backtest therefore uses index price returns as a **proxy**, not dividend-inclusive total returns. This limitation must be stated in reports/presentations.
- The allocation rule is intentionally simple and is not investment advice.
- Results can vary as Yahoo Finance revises data and because of software versions/random initialization.

## Suggested faculty demo sequence

1. Explain the paper's original problem and methodology from the paper itself.
2. Show this implementation's transparent proxy-data limitation.
3. Run the notebook and inspect dataset shape/date range.
4. Show the PCA and Autoencoder feature representations.
5. Compare out-of-sample metrics and backtest plots.
6. Explain that the next research contribution is the controlled PCA-vs-Autoencoder comparison, not an assumed performance improvement.

## Paper details used as the methodological reference

The reference paper reports 410 monthly observations from Nov 1987 to Feb 2022, 24 variables, PCA reduction to 12 variables, and next-month return-direction classification. It also discusses predictive and economic evaluation. This repository reproduces the high-level workflow only; consult the paper for its exact definitions and reported results.
