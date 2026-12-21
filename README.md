# Titanic MLOps

Exam project for predicting Titanic passenger survival.

## Setup

Download the competition's `train.csv` and `test.csv` from [Kaggle](https://www.kaggle.com/competitions/titanic/data) and place them in `data/`.

```bash
uv sync --locked
uv run titanic-mlops
```

The command trains logistic regression on the same split with two ways of filling missing ages. It prints validation accuracy for the overall median and the median by ticket class, then retrains with the better strategy and writes `artifacts/submission.csv`. Use `--train`, `--test`, and `--output` to override the paths.

## Development

Enable the pre-commit hooks once per clone. They check lint and formatting for staged Python files.

```bash
uv run --locked pre-commit install --allow-missing-config
```

GitHub Actions runs lint and type checks on pushes to `main` and `dev` and on pull requests targeting those branches. If lint passes, CI runs the tests without downloading Kaggle data.

## Structure

- `src/titanic/` — metrics, training and the command-line entry point.
- `data/` — input CSV files.
- `artifacts/` — generated predictions.

Experiment based on [Titanic: Strategies to Handle Missing Values](https://www.kaggle.com/code/meahadihasan/titanic-strategies-to-handle-missing-values).
