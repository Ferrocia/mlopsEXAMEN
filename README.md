# Titanic MLOps

The pipeline uses logistic regression to predict Titanic passenger survival
from ticket class, sex, age and the number of relatives aboard (`SibSp`
and `Parch`). It compares two ways to fill missing ages and generates
predictions for the Kaggle test set.

## Gitflow

- `main` — версия для сдачи.
- `dev` — общая рабочая ветка.
- `feature/...` — ветка под задачу из `dev`, PR обратно в `dev`.
- `release` — финальная проверка перед слиянием в `main`.

## Reproducibility

Use Python 3.13 or later and run the commands from the repository root.
Install the project dependencies from `uv.lock`, then install DVC with
the Celery version compatible with the locked `python-dateutil` release.

```powershell
uv sync --locked
uv pip install "dvc==3.67.1" "celery==5.6.3" "python-dateutil==4.0.0"
```

## Data Versioning

The [Kaggle Titanic dataset](https://www.kaggle.com/competitions/titanic/data)
contains 891 labeled training rows and 418 unlabeled test rows.
The two `.dvc` files record the Git revision and checksums of a
[public copy](https://github.com/dsindy/kaggle-titanic/tree/f481cc721046e89982cd8155083b517034225b6a/data).
Git tracks these files and DVC caches the CSVs.

On a fresh checkout, download the pinned inputs directly from GitHub.
This command can replace local copies of the input files.

```powershell
uv run dvc update data/train.csv.dvc data/test.csv.dvc
```

## DVC Pipeline

The `train` stage runs `python -m titanic` with `train.C` from `params.yaml`.
It compares the overall median age with the median by ticket class on
the same stratified validation split (20%, seed 42). Each strategy uses
age statistics from the training partition. The higher validation accuracy
wins, with ties going to the overall median.

The pipeline then refits the classifier on all labeled rows and writes
`artifacts/submission.csv`. DVC skips training when the inputs, code,
parameters and outputs match `dvc.lock`.

```powershell
uv run dvc dag
uv run dvc repro
uv run dvc status
```

To run the classifier directly, use `uv run titanic-mlops`. The CLI accepts
`--train`, `--test` and `--output` for custom paths, `--C` for inverse
regularization strength and `--metrics` for the JSON report path.

## Docker

First, materialize the DVC-tracked input files on the host:

```powershell
uv run dvc update data/train.csv.dvc data/test.csv.dvc
```

Then build and run the training container:

```powershell
docker compose up --build
```

The Compose service mounts `data/` read-only. Generated predictions are written to `artifacts/submission.csv`, and validation metrics are written to `reports/metrics.json` on the host.

A successful training run exits with code zero; the service is not a long-running server.

To verify the container CLI without running training:

```powershell
docker compose run --rm titanic titanic-mlops --help
```

## Experiment Tracking

The pipeline records both strategies' validation accuracies and the selected
strategy's accuracy, precision and recall in `reports/metrics.json` before
refitting. Git tracks this report alongside `params.yaml` and `dvc.lock`.

```powershell
uv run dvc metrics show
uv run dvc exp show --csv --precision 8
```

## Regularization Experiments

Smaller values of `C` increase regularization. Each run uses the same
validation rows. The `--temp` option isolates each run and preserves
the workspace configuration.

```powershell
uv run dvc exp run --temp -n baseline -S train.C=1.0
uv run dvc exp run --temp -n strong -S train.C=0.01
uv run dvc exp run --temp -n medium -S train.C=0.1
uv run dvc exp run --temp -n weak -S train.C=10.0
```

Validation results on the pinned data (179 passengers)

| Experiment | C | Age median | Accuracy | Precision | Recall |
|---|---:|---|---:|---:|---:|
| baseline | 1.0 | by class | 0.80447 | 0.78333 | 0.68116 |
| strong | 0.01 | by class | 0.79330 | 0.79630 | 0.62319 |
| medium | 0.1 | overall | 0.79888 | 0.78947 | 0.65217 |
| weak | 10.0 | by class | 0.81006 | 0.79661 | 0.68116 |

The classifier correctly predicted 145 outcomes at `C=10.0` and 144 at
the default `C=1.0`. Both runs achieved the same recall.

## Development

Enable the pre-commit hooks once per clone. They check lint and formatting for staged Python files.

```bash
uv run --locked pre-commit install --allow-missing-config
```

GitHub Actions runs lint and type checks on pushes to `main` and `dev` and on pull requests targeting those branches. If lint passes, CI runs the unit tests, then downloads the pinned CSVs, reproduces the DVC pipeline, and displays its status and metrics. The Docker job then builds the training image and runs its CLI with `--help`.

CI requires at least 90% line coverage for the `titanic` package. Download `coverage.xml` from the `coverage-report` artifact on the workflow run page.

## Structure

- `src/titanic/` — metrics, training and the command-line entry point.
- `data/` — input CSV files.
- `artifacts/` — generated predictions.
- `reports/` — validation metrics.

Experiment based on [Titanic: Strategies to Handle Missing Values](https://www.kaggle.com/code/meahadihasan/titanic-strategies-to-handle-missing-values).
