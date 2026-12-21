import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score

from titanic.tracking import log_titanic_run


def test_log_titanic_run_creates_run(tmp_path, monkeypatch):
    tracking_uri = (tmp_path / "mlruns").as_uri()
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("MLFLOW_EXPERIMENT", "titanic-test")

    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("titanic-test")

    X = pd.DataFrame(
        {
            "Pclass": list((1, 3, 2, 1)),
            "Age": [22.0, 35.0, 30.0, 50.0],
            "SibSp": list((0, 1, 0, 0)),
            "Parch": list((0, 0, 2, 0)),
            "Fare": [7.25, 8.05, 13.0, 30.0],
            "Sex": ["male", "female", "female", "male"],
            "Embarked": ["S", "C", "S", "S"],
        }
    )

    y = pd.Series([0, 1, 1, 0])

    model = DummyClassifier(strategy="most_frequent")
    model.fit(X, y)
    predictions = model.predict(X)

    run_id = log_titanic_run(
        model=model,
        params={"model": "dummy"},
        metrics={"accuracy": accuracy_score(y, predictions)},
        X_test=X,
        y_test=y,
        predictions=predictions,
        run_name="dummy-test",
        tags={"test": "true"},
    )

    assert run_id

    run = mlflow.get_run(run_id)
    assert run.data.params["model"] == "dummy"
    assert "accuracy" in run.data.metrics
    assert run.data.tags["test"] == "true"
