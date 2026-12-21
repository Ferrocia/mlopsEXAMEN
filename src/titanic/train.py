import argparse
from pathlib import Path
from typing import Literal

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from titanic import accuracy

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


def run_experiment(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[dict[Strategy, float], Strategy, pd.DataFrame]:
    """Compare two strategies on one split, then retrain on all training rows."""
    training, validation = train_test_split(
        train, test_size=0.2, random_state=42, stratify=train["Survived"]
    )
    model = make_pipeline(StandardScaler(), LogisticRegression())
    scores: dict[Strategy, float] = {}
    for strategy in STRATEGIES:
        model.fit(prepare_features(training, training, strategy), training["Survived"])
        predictions = model.predict(prepare_features(validation, training, strategy))
        scores[strategy] = accuracy(
            validation["Survived"].tolist(), predictions.tolist()
        )

    best_strategy = max(STRATEGIES, key=scores.__getitem__)
    model.fit(prepare_features(train, train, best_strategy), train["Survived"])
    submission = test[["PassengerId"]].copy()
    submission["Survived"] = model.predict(prepare_features(test, train, best_strategy))
    return scores, best_strategy, submission


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a Titanic survival classifier.")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/submission.csv"))
    args = parser.parse_args(argv)

    scores, best_strategy, submission = run_experiment(
        pd.read_csv(args.train), pd.read_csv(args.test)
    )
    for strategy, score in scores.items():
        print(f"{strategy}: accuracy={score:.4f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    print(f"Selected: {best_strategy}. Predictions: {args.output}")
