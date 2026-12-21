import json
from unittest.mock import Mock

import pandas as pd
import pytest

from titanic import accuracy, precision, recall, tracking
from titanic.train import main, prepare_features, run_experiment


@pytest.fixture
def passengers():
    train = pd.DataFrame(
        {
            "PassengerId": range(1, 21),
            "Pclass": [1, 3] * 10,
            "Sex": ["female", "male"] * 10,
            "Age": [None, 48, 20, None, 25, 45, 28, 50, 30, 55] * 2,
            "SibSp": [0, 1, 0, 0, 1] * 4,
            "Parch": [0, 0, 1, 0, 1] * 4,
            "Survived": [1, 0] * 10,
        }
    )
    test = train.iloc[:3].drop(columns="Survived").copy()
    test["PassengerId"] = [105, 101, 109]
    return train, test


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [("overall", [35.0, 35.0, 999.0]), ("by_class", [22.0, 35.0, 999.0])],
)
def test_prepare_features_uses_training_ages(strategy, expected):
    reference = pd.DataFrame({"Pclass": [1, 1, 3, 3], "Age": [20, 24, 46, 50]})
    data = pd.DataFrame(
        {
            "Pclass": [1, 2, 3],
            "Sex": ["female", "male", "female"],
            "Age": [None, None, 999],
            "SibSp": [0, 0, 0],
            "Parch": [0, 0, 0],
        }
    )

    prepared = prepare_features(data, reference, strategy)

    assert prepared["Age"].tolist() == expected
    assert prepared["Sex"].tolist() == [1, 0, 1]
    assert data["Age"].isna().sum() == 2


def test_experiment_compares_strategies_and_keeps_passenger_order(passengers):
    train, test = passengers

    scores, best_strategy, submission = run_experiment(train, test)

    assert scores == {"overall": 1.0, "by_class": 1.0}
    assert best_strategy == "overall"
    assert submission.to_dict(orient="list") == {
        "PassengerId": [105, 101, 109],
        "Survived": [1, 0, 1],
    }


def test_cli_writes_submission_and_metrics(passengers, tmp_path, capsys):
    train, test = passengers
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    output_path = tmp_path / "submission.csv"
    metrics_path = tmp_path / "reports" / "metrics.json"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)

    main(
        [
            "--train",
            str(train_path),
            "--test",
            str(test_path),
            "--output",
            str(output_path),
            "--metrics",
            str(metrics_path),
        ]
    )

    submission = pd.read_csv(output_path)
    assert submission.columns.tolist() == ["PassengerId", "Survived"]
    assert submission["PassengerId"].tolist() == test["PassengerId"].tolist()
    assert set(submission["Survived"]) <= {0, 1}
    assert json.loads(metrics_path.read_text(encoding="utf-8")) == {
        "accuracy": 1.0,
        "precision": 1.0,
        "recall": 1.0,
        "accuracy_by_strategy": {"overall": 1.0, "by_class": 1.0},
    }
    assert "overall: accuracy=" in capsys.readouterr().out


def test_cli_with_mlflow_logs_both_strategies(passengers, tmp_path, monkeypatch):
    train, test = passengers
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    train.to_csv(data_dir / "train.csv", index=False)
    test.to_csv(data_dir / "test.csv", index=False)
    data_md5 = "0123456789abcdef0123456789abcdef"
    (data_dir / "train.csv.dvc").write_text(
        f"outs:\n- md5: {data_md5}\n", encoding="utf-8"
    )

    configure = Mock()
    log_run = Mock()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(tracking, "configure_mlflow", configure)
    monkeypatch.setattr(tracking, "log_titanic_run", log_run)

    main(["--mlflow"])

    configure.assert_called_once_with()
    assert [call.kwargs["params"] for call in log_run.call_args_list] == [
        {"C": 1.0, "strategy": "overall"},
        {"C": 1.0, "strategy": "by_class"},
    ]
    assert [call.kwargs["metrics"] for call in log_run.call_args_list] == [
        {"accuracy": 1.0},
        {"accuracy": 1.0},
    ]
    assert all(
        call.kwargs["tags"]["dvc_data_md5"] == data_md5
        for call in log_run.call_args_list
    )
    submission = pd.read_csv(tmp_path / "artifacts" / "submission.csv")
    assert submission["PassengerId"].tolist() == test["PassengerId"].tolist()


@pytest.mark.parametrize("metric", [accuracy, precision, recall])
@pytest.mark.parametrize(
    ("actual", "predicted", "message"),
    [([], [], "empty"), ([0, 1], [1], "lengths differ")],
)
def test_metrics_reject_invalid_inputs(metric, actual, predicted, message):
    with pytest.raises(ValueError, match=message):
        metric(actual, predicted)


def test_precision_and_recall_return_zero_when_undefined():
    assert precision([1, 0], [0, 0]) == 0.0
    assert recall([0, 0], [1, 0]) == 0.0
