
"""S&P 500 market-timing proxy implementation and PCA-vs-Autoencoder experiment.

This is a transparent high-level reproduction scaffold, not an exact replication
of the reference paper's proprietary/complete feature table.
"""

from pathlib import Path
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import tensorflow as tf

from tensorflow.keras import layers, models, callbacks
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
)


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass


# ============================================================
# DOWNLOAD MONTHLY MARKET DATA
# ============================================================

def download_monthly_data(start="1987-01-01", end="2023-01-01"):
    """Download public market series and resample to month-end observations."""

    tickers = {
        "SP500": "^GSPC",
        "VIX": "^VIX",
        "GOLD": "GC=F",
        "US10Y": "^TNX",
        "USD_INDEX": "DX-Y.NYB",
    }

    monthly = {}

    for name, ticker in tickers.items():
        try:
            raw = yf.download(
                ticker,
                start=start,
                end=end,
                auto_adjust=True,
                progress=False,
                threads=False,
            )

            if raw.empty:
                print(
                    f"WARNING: no data returned for {ticker} "
                    f"({name}); skipping."
                )
                continue

            close = raw["Close"]

            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]

            monthly[name] = close.resample("ME").last().rename(name)

            print(
                f"Downloaded {name}: "
                f"{monthly[name].first_valid_index()} to "
                f"{monthly[name].last_valid_index()}"
            )

        except Exception as exc:
            print(f"WARNING: could not download {ticker}: {exc}")

    if "SP500" not in monthly:
        raise RuntimeError(
            "Could not download ^GSPC. "
            "Check internet access or try again later."
        )

    prices = pd.concat(monthly.values(), axis=1).sort_index()
    prices.index.name = "Date"

    prices.to_csv(DATA_DIR / "monthly_market_data.csv")

    return prices


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def make_features(prices):
    """Create monthly predictors known at t and next-month direction target."""

    x = pd.DataFrame(index=prices.index)

    sp = prices["SP500"]
    ret = sp.pct_change()

    x["sp_return"] = ret

    for lag in [1, 2, 3, 6, 12]:
        x[f"sp_return_lag_{lag}"] = ret.shift(lag)

    for window in [3, 6, 12]:
        x[f"momentum_{window}m"] = sp.pct_change(window)
        x[f"volatility_{window}m"] = ret.rolling(window).std()

    x["drawdown_12m"] = sp / sp.rolling(12).max() - 1

    if "VIX" in prices:
        x["vix_level"] = prices["VIX"]
        x["vix_change"] = prices["VIX"].pct_change()
        x["vix_lag_1"] = prices["VIX"].shift(1)

    if "GOLD" in prices:
        x["gold_return"] = prices["GOLD"].pct_change()
        x["gold_momentum_3m"] = prices["GOLD"].pct_change(3)

    if "US10Y" in prices:
        x["us10y_level"] = prices["US10Y"]
        x["us10y_change"] = prices["US10Y"].diff()

    if "USD_INDEX" in prices:
        x["usd_return"] = prices["USD_INDEX"].pct_change()
        x["usd_momentum_3m"] = prices["USD_INDEX"].pct_change(3)

    # Predictors use information available at month t.
    # Target and realized return refer to the following month.
    x["next_return"] = ret.shift(-1)
    x["target"] = (x["next_return"] > 0).astype(int)

    x = x.replace([np.inf, -np.inf], np.nan).dropna()

    return x


# ============================================================
# CREATE SEQUENCES FOR LSTM
# ============================================================

def make_sequences(features, target, realized_returns, lookback=6):
    """Create trailing sequences; sample index is the prediction-origin row."""

    xs, ys, rs, indices = [], [], [], []

    for i in range(lookback - 1, len(features)):
        xs.append(features[i - lookback + 1:i + 1])
        ys.append(target[i])
        rs.append(realized_returns[i])
        indices.append(i)

    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys),
        np.asarray(rs),
        np.asarray(indices),
    )


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def classification_metrics(y_true, y_pred, y_prob, model_name):
    """Calculate classification metrics for a model."""

    return {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "roc_auc": (
            roc_auc_score(y_true, y_prob)
            if len(np.unique(y_true)) > 1
            else np.nan
        ),
    }


# ============================================================
# LSTM MODEL
# ============================================================

def build_lstm(input_shape):
    """Build an LSTM binary-classification model."""

    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(32, return_sequences=False),
        layers.Dropout(0.2),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model


# ============================================================
# AUTOENCODER MODEL
# ============================================================

def build_autoencoder(input_dim, latent_dim):
    """Build an autoencoder and its encoder."""

    inputs = layers.Input(shape=(input_dim,))

    encoded = layers.Dense(16, activation="relu")(inputs)

    encoded = layers.Dense(
        latent_dim,
        activation="relu",
        name="latent_features",
    )(encoded)

    decoded = layers.Dense(16, activation="relu")(encoded)

    outputs = layers.Dense(
        input_dim,
        activation="linear",
    )(decoded)

    autoencoder = models.Model(inputs, outputs)

    encoder = models.Model(
        inputs,
        autoencoder.get_layer("latent_features").output,
    )

    autoencoder.compile(
        optimizer="adam",
        loss="mse",
    )

    return autoencoder, encoder


# ============================================================
# FINANCIAL PERFORMANCE METRIC
# ============================================================

def sharpe_ratio(returns):
    """Calculate annualized Sharpe ratio using monthly returns."""

    returns = np.asarray(returns, dtype=float)

    if len(returns) < 2 or np.std(returns, ddof=1) == 0:
        return np.nan

    return (
        np.sqrt(12)
        * np.mean(returns)
        / np.std(returns, ddof=1)
    )


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("TensorFlow:", tf.__version__)

    # --------------------------------------------------------
    # 1. DOWNLOAD AND PREPARE DATA
    # --------------------------------------------------------

    prices = download_monthly_data()
    frame = make_features(prices)

    if len(frame) < 100:
        raise RuntimeError(
            f"Only {len(frame)} complete monthly rows; "
            "insufficient for a meaningful run."
        )

    frame.to_csv(DATA_DIR / "modeling_dataset.csv")

    print("\nModeling dataset shape:", frame.shape)
    print(
        "Date range:",
        frame.index.min().date(),
        "to",
        frame.index.max().date(),
    )
    print("Feature count:", frame.shape[1] - 2)
    print(frame.head(3))

    feature_cols = [
        c for c in frame.columns
        if c not in ["target", "next_return"]
    ]

    raw_x = frame[feature_cols].to_numpy(dtype=float)
    y = frame["target"].to_numpy(dtype=int)
    realized = frame["next_return"].to_numpy(dtype=float)

    # --------------------------------------------------------
    # 2. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
    # --------------------------------------------------------

    n = len(frame)

    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_rows = np.arange(n) < train_end

    val_rows = (
        (np.arange(n) >= train_end)
        & (np.arange(n) < val_end)
    )

    test_rows = np.arange(n) >= val_end

    print("\nDataset split:")
    print("Training rows:", int(train_rows.sum()))
    print("Validation rows:", int(val_rows.sum()))
    print("Testing rows:", int(test_rows.sum()))

    # --------------------------------------------------------
    # 3. STANDARDIZE FEATURES
    # --------------------------------------------------------

    scaler = StandardScaler()

    scaler.fit(raw_x[train_rows])

    scaled_x = scaler.transform(raw_x)

    # --------------------------------------------------------
    # 4. PCA FEATURE REPRESENTATION
    # --------------------------------------------------------

    n_components = min(
        8,
        scaled_x.shape[1],
        max(1, train_end - 1),
    )

    pca = PCA(
        n_components=n_components,
        random_state=SEED,
    )

    pca.fit(scaled_x[train_rows])

    pca_x = pca.transform(scaled_x)

    print(
        f"\nPCA components: {n_components}; "
        "training variance explained: "
        f"{pca.explained_variance_ratio_.sum():.3f}"
    )

    # --------------------------------------------------------
    # 5. AUTOENCODER FEATURE REPRESENTATION
    # --------------------------------------------------------

    latent_dim = min(
        8,
        max(2, scaled_x.shape[1] // 2),
    )

    ae, encoder = build_autoencoder(
        scaled_x.shape[1],
        latent_dim,
    )

    ae.fit(
        scaled_x[train_rows],
        scaled_x[train_rows],
        validation_data=(
            scaled_x[val_rows],
            scaled_x[val_rows],
        ),
        epochs=100,
        batch_size=16,
        verbose=0,
        callbacks=[
            callbacks.EarlyStopping(
                monitor="val_loss",
                patience=10,
                restore_best_weights=True,
            )
        ],
    )

    ae_x = encoder.predict(scaled_x, verbose=0)

    # --------------------------------------------------------
    # 6. RANDOM FOREST BASELINE USING PCA FEATURES
    # --------------------------------------------------------

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=4,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=SEED,
    )

    rf.fit(
        pca_x[train_rows],
        y[train_rows],
    )

    rf_prob = rf.predict_proba(
        pca_x[test_rows]
    )[:, 1]

    rf_pred = (rf_prob >= 0.5).astype(int)

    # --------------------------------------------------------
    # 7. SVM BASELINE USING PCA FEATURES
    # --------------------------------------------------------

    svm = SVC(
        C=1.0,
        kernel="rbf",
        probability=True,
        class_weight="balanced",
        random_state=SEED,
    )

    svm.fit(
        pca_x[train_rows],
        y[train_rows],
    )

    svm_prob = svm.predict_proba(
        pca_x[test_rows]
    )[:, 1]

    svm_pred = (svm_prob >= 0.5).astype(int)

    # --------------------------------------------------------
    # 8. PREPARE LSTM SEQUENCES
    # --------------------------------------------------------

    pca_seq, seq_y, seq_r, origin = make_sequences(
        pca_x,
        y,
        realized,
        lookback=6,
    )

    ae_seq, _, _, _ = make_sequences(
        ae_x,
        y,
        realized,
        lookback=6,
    )

    seq_train = origin < train_end

    seq_val = (
        (origin >= train_end)
        & (origin < val_end)
    )

    seq_test = origin >= val_end

    print("\nLSTM sequence split:")
    print("Training sequences:", int(seq_train.sum()))
    print("Validation sequences:", int(seq_val.sum()))
    print("Testing sequences:", int(seq_test.sum()))

    # --------------------------------------------------------
    # 9. TRAIN PCA-LSTM
    # --------------------------------------------------------
    pca_lstm = build_lstm(pca_seq.shape[1:])
    
    pca_history = pca_lstm.fit(
    pca_seq[seq_train],
    seq_y[seq_train],
    validation_data=(
        pca_seq[seq_val],
        seq_y[seq_val],
    ),
    epochs=100,
    batch_size=16,
    verbose=0,
    callbacks=[
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True,
        )
    ],
)
    pca_prob = pca_lstm.predict(
        pca_seq[seq_test],
        verbose=0,
    ).ravel()

    pca_pred = (pca_prob >= 0.5).astype(int)

    # --------------------------------------------------------
    # 10. TRAIN AUTOENCODER-LSTM
    # --------------------------------------------------------

    ae_lstm = build_lstm(
        ae_seq.shape[1:]
    )

    ae_lstm.fit(
        ae_seq[seq_train],
        seq_y[seq_train],
        validation_data=(
            ae_seq[seq_val],
            seq_y[seq_val],
        ),
        epochs=100,
        batch_size=16,
        verbose=0,
        callbacks=[
            callbacks.EarlyStopping(
                monitor="val_loss",
                patience=12,
                restore_best_weights=True,
            )
        ],
    )

    ae_prob = ae_lstm.predict(
        ae_seq[seq_test],
        verbose=0,
    ).ravel()

    ae_pred = (ae_prob >= 0.5).astype(int)

    # --------------------------------------------------------
    # 11. SAVE VALIDATION PREDICTIONS
    # --------------------------------------------------------
    # These predictions can be used to investigate thresholds.
    # Do not tune thresholds using test-set outcomes.

    pca_val_prob = pca_lstm.predict(
        pca_seq[seq_val],
        verbose=0,
    ).ravel()

    ae_val_prob = ae_lstm.predict(
        ae_seq[seq_val],
        verbose=0,
    ).ravel()

    pca_val_pred = (
        pca_val_prob >= 0.5
    ).astype(int)

    ae_val_pred = (
        ae_val_prob >= 0.5
    ).astype(int)

    val_dates = frame.index.to_numpy()[
        origin[seq_val]
    ]

    val_returns = seq_r[seq_val]

    val_out = pd.DataFrame({
        "date_prediction_origin": val_dates,
        "actual_next_month_return": val_returns,
        "actual_direction": seq_y[seq_val],
        "pca_lstm_probability_positive": pca_val_prob,
        "pca_lstm_prediction": pca_val_pred,
        "autoencoder_lstm_probability_positive": ae_val_prob,
        "autoencoder_lstm_prediction": ae_val_pred,
    })

    val_out.to_csv(
        RESULTS_DIR / "validation_predictions.csv",
        index=False,
    )

    print(
        "\nSaved validation predictions to: "
        f"{RESULTS_DIR / 'validation_predictions.csv'}"
    )

    # --------------------------------------------------------
    # 12. EVALUATE CLASSIFICATION PERFORMANCE
    # --------------------------------------------------------

    test_y_tab = y[test_rows]

    metrics = [
        classification_metrics(
            test_y_tab,
            rf_pred,
            rf_prob,
            "Random Forest (PCA features)",
        ),
        classification_metrics(
            test_y_tab,
            svm_pred,
            svm_prob,
            "SVM (PCA features)",
        ),
        classification_metrics(
            seq_y[seq_test],
            pca_pred,
            pca_prob,
            "LSTM (PCA features)",
        ),
        classification_metrics(
            seq_y[seq_test],
            ae_pred,
            ae_prob,
            "LSTM (Autoencoder features)",
        ),
    ]

    metrics_df = pd.DataFrame(metrics)

    metrics_df.to_csv(
        RESULTS_DIR / "classification_metrics.csv",
        index=False,
    )

    print("\nOut-of-sample classification metrics:")

    print(
        metrics_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # --------------------------------------------------------
    # 13. FINANCIAL BACKTEST
    # --------------------------------------------------------
    # Positive prediction -> 100% equity allocation.
    # Negative prediction -> 50% equity allocation.
    # No transaction costs or taxes are included.

    test_returns = seq_r[seq_test]

    predictions = {
        "LSTM_PCA": pca_pred,
        "LSTM_Autoencoder": ae_pred,
    }

    bt_rows = []
    equity_curves = {}

    for name, pred in predictions.items():

        allocation = np.where(
            pred == 1,
            1.0,
            0.5,
        )

        strat_returns = allocation * test_returns

        equity = np.cumprod(
            1 + strat_returns
        )

        equity_curves[name] = equity

        peak = np.maximum.accumulate(equity)

        drawdown = equity / peak - 1

        if np.any(strat_returns < 0):
            downside_rms = np.sqrt(
                np.mean(
                    np.minimum(strat_returns, 0) ** 2
                )
            )

            sortino = (
                np.sqrt(12) * np.mean(strat_returns)
                / (np.sqrt(12) * downside_rms)
                if downside_rms > 0
                else np.nan
            )
        else:
            sortino = np.nan

        bt_rows.append({
            "strategy": name,
            "cumulative_return": (
                equity[-1] - 1
                if len(equity)
                else np.nan
            ),
            "annualized_sharpe": sharpe_ratio(
                strat_returns
            ),
            "annualized_sortino_approx": sortino,
            "max_drawdown": (
                np.min(drawdown)
                if len(drawdown)
                else np.nan
            ),
            "test_months": len(strat_returns),
        })

    # Buy-and-hold price-index comparison.

    bh_returns = test_returns

    bh_equity = np.cumprod(
        1 + bh_returns
    )

    equity_curves[
        "Buy_and_Hold_Price_Index"
    ] = bh_equity

    bh_peak = np.maximum.accumulate(
        bh_equity
    )

    bt_rows.append({
        "strategy": "Buy_and_Hold_Price_Index",
        "cumulative_return": (
            bh_equity[-1] - 1
            if len(bh_equity)
            else np.nan
        ),
        "annualized_sharpe": sharpe_ratio(
            bh_returns
        ),
        "annualized_sortino_approx": np.nan,
        "max_drawdown": (
            np.min(bh_equity / bh_peak - 1)
            if len(bh_equity)
            else np.nan
        ),
        "test_months": len(bh_returns),
    })

    bt_df = pd.DataFrame(bt_rows)

    bt_df.to_csv(
        RESULTS_DIR / "backtest_metrics.csv",
        index=False,
    )

    print(
        "\nSimple backtest metrics "
        "(no costs/taxes; price-index return proxy):"
    )

    print(
        bt_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # --------------------------------------------------------
    # 14. PLOT EQUITY CURVES
    # --------------------------------------------------------

    plt.figure(figsize=(10, 5))

    for name, curve in equity_curves.items():
        plt.plot(
            np.arange(len(curve)),
            curve,
            label=name,
        )

    plt.title(
        "Out-of-sample cumulative growth (illustrative, no costs)"
    )

    plt.xlabel("Test month")
    plt.ylabel("Growth of $1")

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "equity_curves.png",
        dpi=150,
    )

    plt.close()

    # --------------------------------------------------------
    # 15. SAVE TEST PREDICTIONS
    # --------------------------------------------------------

    seq_dates = frame.index.to_numpy()[
        origin[seq_test]
    ]

    out = pd.DataFrame({
        "date_prediction_origin": seq_dates,
        "actual_next_month_return": test_returns,
        "actual_direction": seq_y[seq_test],
        "pca_lstm_probability_positive": pca_prob,
        "pca_lstm_prediction": pca_pred,
        "autoencoder_lstm_probability_positive": ae_prob,
        "autoencoder_lstm_prediction": ae_pred,
    })

    out.to_csv(
        RESULTS_DIR / "test_predictions.csv",
        index=False,
    )

    print(f"\nSaved outputs to: {RESULTS_DIR}")

    print(
        "NOTE: Treat results as proxy-data experiment outputs, "
        "not results reported in the reference paper."
    )


if __name__ == "__main__":
    main()

