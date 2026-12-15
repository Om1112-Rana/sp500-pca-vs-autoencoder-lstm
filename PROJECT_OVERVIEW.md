# Faculty demonstration notes

## What the reference paper does (according to the paper summary used for this project)
- Predicts the sign of next-month S&P 500 total return using monthly observations.
- Reports 410 observations (Nov 1987–Feb 2022) and 24 variables, reduced using PCA to 12 variables including the target.
- Compares multiple classifiers, including tree-based/time-series classifiers and neural models.
- Evaluates both predictive performance and a simple market-timing allocation rule.

## What this repository implements now
- Public market data downloaded from Yahoo Finance.
- Monthly engineered market features (not the original 24-variable dataset).
- Chronological train/validation/test split.
- PCA + Random Forest and PCA + SVM comparison baselines.
- PCA + LSTM versus Autoencoder + LSTM controlled comparison.
- Classification metrics and a simple no-transaction-cost price-index backtest.

## What remains to be done for a rigorous reproduction / paper
1. Obtain the original paper's exact dataset, variable definitions, and preprocessing procedure if available.
2. Match the paper's 24 variables and sample period exactly; confirm the exact target definition and split boundaries.
3. Match original model hyperparameters and reproduce published results before calling it a replication.
4. Replace the price-index proxy with a defensible dividend-inclusive total-return series for economic evaluation, or explicitly keep the proxy limitation.
5. Run multiple random seeds and report variability; avoid choosing models based only on test performance.
6. Add transaction costs, turnover, and robustness checks before making investment-performance claims.
7. For the proposed contribution, compare PCA and Autoencoder features under the same data, target, split, LSTM setup, and metrics. Report negative results as well as positive ones.

## Suggested short explanation to faculty
"I have organized a reproducible implementation scaffold of the paper's central workflow. Because the exact original feature table is not currently included, this first version uses public Yahoo Finance series and explicitly labels it as a proxy-data implementation rather than claiming exact numerical replication. I have also implemented the planned research extension: a controlled comparison between PCA and Autoencoder feature representations feeding the same LSTM model. The next step is to match the paper's exact variables and hyperparameters wherever the original data and definitions are available, then run robustness and financial evaluation." 
