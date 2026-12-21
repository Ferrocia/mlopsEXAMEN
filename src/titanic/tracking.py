from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5005")
EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "titanic")


def configure_mlflow(
    tracking_uri: str = TRACKING_URI,
    experiment: str = EXPERIMENT,
) -> None:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)


def log_titanic_run(
    model,
    params: dict,
    metrics: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    predictions,
    run_name: str,
    tags: dict | None = None,
) -> str:
    """Логирует один run Titanic-модели и возвращает run_id."""
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)

        if tags:
            mlflow.set_tags(tags)

        mlflow.log_metrics(metrics)

        fig, ax = plt.subplots(figsize=(5, 5))
        ConfusionMatrixDisplay.from_predictions(y_test, predictions, ax=ax)
        ax.set_title(f"Confusion matrix: {run_name}")
        fig.tight_layout()
        mlflow.log_figure(fig, "confusion_matrix.png")
        plt.close(fig)

        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_test.head(5),
            serialization_format="skops",
        )

        return run.info.run_id
