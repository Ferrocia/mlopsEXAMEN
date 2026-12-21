import argparse
import json
import os
from pathlib import Path
from typing import Literal

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from titanic import accuracy, precision, recall

Strategy = Literal["overall", "by_class"]
STRATEGIES: tuple[Strategy, ...] = ("overall", "by_class")
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch"]


def prepare_features(
    passengers: pd.DataFrame, reference: pd.DataFrame, strategy: Strategy
) -> pd.DataFrame:
    """Prepare features using age statistics from the training rows."""
    features = passengers[FEATURES].copy()
    if strategy == "by_class":
        age_by_class = reference.groupby("Pclass")["Age"].median()
        features["Age"] = features["Age"].fillna(features["Pclass"].map(age_by_class))

    features["Age"] = features["Age"].fillna(reference["Age"].median())
    features["Sex"] = features["Sex"].map({"male": 0, "female": 1})
    return features


def _get_dvc_data_md5(path: str = "data/train.csv.dvc") -> str | None:
    pointer = Path(path)
    if not pointer.exists():
        return None
    import yaml

    data = yaml.safe_load(pointer.read_text(encoding="utf-8"))
    outs = data.get("outs", [])
    if not outs:
        return None
    return outs[0].get("md5")


def _log_strategy_run(
    model,
    *,
    C: float,
    strategy: Strategy,
    score: float,
    features: pd.DataFrame,
    actual: list[int],
    predictions: list[int],
) -> None:
    from titanic.tracking import log_titanic_run

    tags = {"dataset": "titanic", "strategy": strategy}
    md5 = _get_dvc_data_md5()
    if md5:
        tags["dvc_data_md5"] = md5

    log_titanic_run(
        model=model,
        params={"C": C, "strategy": strategy},
        metrics={"accuracy": score},
        X_test=features,
        y_test=pd.Series(actual, name="Survived"),
        predictions=predictions,
        run_name=f"C={C}-{strategy}",
        tags=tags,
    )


def run_experiment(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    C: float = 1.0,
    metrics_path: Path | None = None,
    mlflow_enabled: bool = False,
) -> tuple[dict[Strategy, float], Strategy, pd.DataFrame]:
    """Compare two strategies on one split, then retrain on all training rows."""
    training, validation = train_test_split(
        train, test_size=0.2, random_state=42, stratify=train["Survived"]
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C))
    scores: dict[Strategy, float] = {}
    actual = validation["Survived"].tolist()
    validation_predictions: dict[Strategy, list[int]] = {}
    for strategy in STRATEGIES:
        model.fit(prepare_features(training, training, strategy), training["Survived"])
        features = prepare_features(validation, training, strategy)
        validation_predictions[strategy] = model.predict(features).tolist()
        scores[strategy] = accuracy(actual, validation_predictions[strategy])

        if mlflow_enabled:
            try:
                _log_strategy_run(
                    model,
                    C=C,
                    strategy=strategy,
                    score=scores[strategy],
                    features=features,
                    actual=actual,
                    predictions=validation_predictions[strategy],
                )
            except Exception as exc:
                print(f"MLflow logging failed for strategy={strategy}: {exc}")

    best_strategy = max(STRATEGIES, key=scores.__getitem__)
    if metrics_path is not None:
        predicted = validation_predictions[best_strategy]
        metrics = {
            "accuracy": scores[best_strategy],
            "precision": precision(actual, predicted),
            "recall": recall(actual, predicted),
            "accuracy_by_strategy": scores,
        }
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    model.fit(prepare_features(train, train, best_strategy), train["Survived"])
    submission = test[["PassengerId"]].copy()
    submission["Survived"] = model.predict(prepare_features(test, train, best_strategy))
    return scores, best_strategy, submission


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a Titanic survival classifier.")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/submission.csv"))
    parser.add_argument("--C", type=float, default=1.0, help="Inverse regularization")
    parser.add_argument("--metrics", type=Path, help="Write validation metrics as JSON")
    parser.add_argument(
        "--mlflow",
        action="store_true",
        help="Log runs to MLflow; also enabled when MLFLOW_TRACKING_URI is set",
    )
    args = parser.parse_args(argv)

    mlflow_enabled = args.mlflow or bool(os.getenv("MLFLOW_TRACKING_URI"))
    if mlflow_enabled:
        try:
            from titanic.tracking import configure_mlflow

            configure_mlflow()
        except Exception as exc:
            print(f"MLflow unavailable, continuing without tracking: {exc}")
            mlflow_enabled = False

    scores, best_strategy, submission = run_experiment(
        pd.read_csv(args.train),
        pd.read_csv(args.test),
        C=args.C,
        metrics_path=args.metrics,
        mlflow_enabled=mlflow_enabled,
    )
    for strategy, score in scores.items():
        print(f"{strategy}: accuracy={score:.4f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False, lineterminator="\n")
    print(f"Selected: {best_strategy}. Predictions: {args.output}")
