"""Train-synthetic, test-real utility scores, each in [0, 1], higher better.

A model is trained on a synthetic draw and scored on the real validation rows.
make_preprocess, make_model, get_xy and predict_and_score are copied from
working_base/Utility_evaluation_task (model_selection.py, load_real.py and
evaluate_utility.py) and narrowed to the two model families chosen there:
linear regression for regression targets and L2 logistic regression for
classification targets.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TASKS = ["regression", "classification"]


def make_preprocess(categorical: list[str]) -> ColumnTransformer:
    """Scale numerical columns and one-hot encode categorical columns."""
    return ColumnTransformer(
        [
            (
                "num",
                StandardScaler(),
                lambda X: [c for c in X.columns if c not in categorical],
            ),
            (
                "cat",
                OneHotEncoder(
                    drop="first", handle_unknown="ignore", sparse_output=False
                ),
                lambda X: [c for c in X.columns if c in categorical],
            ),
        ],
        verbose_feature_names_out=False,
    )


def make_model(
    task: str, categorical: list[str], utility_config: dict, seed: int
) -> Pipeline:
    if task == "regression":
        model = LinearRegression()
    else:
        grid = utility_config["c_grid"]
        model = LogisticRegressionCV(
            Cs=np.logspace(grid["start"], grid["stop"], grid["num"]),
            # Pure L2, as penalty="l2" in the original; scikit-learn 1.8
            # deprecated penalty in favour of l1_ratios.
            l1_ratios=(0,),
            use_legacy_attributes=False,
            solver="lbfgs",
            cv=StratifiedKFold(
                n_splits=utility_config["n_folds"], shuffle=True, random_state=seed
            ),
            scoring="roc_auc",
            random_state=seed,
            max_iter=5000,
        )
    return Pipeline([("preprocess", make_preprocess(categorical)), ("model", model)])


def get_xy(
    df: pd.DataFrame, target: str, utility_config: dict
) -> tuple[pd.DataFrame, pd.Series]:
    """Features without any target or excluded column; a 0/1 label for classification."""
    targets = utility_config["targets"]
    excluded = set(targets) | set(utility_config["exclude_columns"])
    X = df[[c for c in df.columns if c not in excluded]]
    y = df[target]
    if targets[target]["task"] == "classification":
        y = (y == targets[target]["positive_class"]).astype(int)
    return X, y


def predict_and_score(
    task: str, pipe: Pipeline, X: pd.DataFrame, y: pd.Series
) -> float:
    """MAE for regression, balanced accuracy for classification."""
    if task == "regression":
        return float(mean_absolute_error(y, pipe.predict(X)))
    y_pred = (pipe.predict_proba(X)[:, 1] > 0.5).astype(int)
    return float(balanced_accuracy_score(y, y_pred))


def check_targets(targets: dict) -> None:
    for target, spec in targets.items():
        if spec["task"] not in TASKS:
            raise ValueError(
                f"Unknown task {spec['task']!r} for utility target {target!r}"
            )


def metric_names(targets: dict) -> list[str]:
    return [f"utility_{target}" for target in targets]


def mean_mae(train: pd.DataFrame, val: pd.DataFrame, target: str) -> float:
    """Validation MAE of always predicting the training mean."""
    prediction = np.full(len(val), train[target].mean())
    return float(mean_absolute_error(val[target], prediction))


def score_draws(
    draws: list[pd.DataFrame],
    val: pd.DataFrame,
    target: str,
    utility_config: dict,
    categorical: list[str],
    reference_mae: float | None,
    seed: int,
) -> tuple[float, dict[str, float]]:
    """utility_<target> averaged over the draws, and the raw values to record.

    For a regression target the score is 1 - MAE / reference_mae, clipped at 0,
    and the raw MAE is returned as mae_<target>. reference_mae is unused for a
    classification target, whose score is the balanced accuracy.
    """
    task = utility_config["targets"][target]["task"]
    X_val, y_val = get_xy(val, target, utility_config)
    values = []
    for draw in draws:
        X, y = get_xy(draw, target, utility_config)
        pipe = make_model(task, categorical, utility_config, seed)
        pipe.fit(X, y)
        values.append(predict_and_score(task, pipe, X_val, y_val))
    if task == "classification":
        return float(np.mean(values)), {}
    scores = [max(0.0, 1 - mae / reference_mae) for mae in values]
    return float(np.mean(scores)), {f"mae_{target}": float(np.mean(values))}
