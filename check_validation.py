
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

data = pd.read_csv("results/validation_predictions.csv")
y_true = data["actual_direction"]

models = {
    "PCA-LSTM": "pca_lstm_probability_positive",
    "Autoencoder-LSTM": "autoencoder_lstm_probability_positive",
}

thresholds = [0.50, 0.55, 0.60, 0.65, 0.70]

rows = []

for model_name, column in models.items():
    probabilities = data[column]

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        rows.append({
            "model": model_name,
            "threshold": threshold,
            "accuracy": accuracy_score(y_true, predictions),
            "balanced_accuracy": balanced_accuracy_score(
                y_true, predictions
            ),
            "precision": precision_score(
                y_true, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_true, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_true, predictions, zero_division=0
            ),
            "roc_auc": roc_auc_score(
                y_true, probabilities
            ),
            "positive_predictions": int(predictions.sum()),
        })

results = pd.DataFrame(rows)

print("\nVALIDATION THRESHOLD COMPARISON\n")
print(
    results.to_string(
        index=False,
        formatters={
            "accuracy": "{:.3f}".format,
            "balanced_accuracy": "{:.3f}".format,
            "precision": "{:.3f}".format,
            "recall": "{:.3f}".format,
            "f1": "{:.3f}".format,
            "roc_auc": "{:.3f}".format,
        },
    )
)

results.to_csv(
    "results/validation_threshold_comparison.csv",
    index=False,
)

print("\nSaved results to results/validation_threshold_comparison.csv")

