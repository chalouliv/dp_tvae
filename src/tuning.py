"""Optuna hyperparameter search for the TVAE models, without DP.

Trials fit on a training split of the input CSV and are scored once, after
fitting, on the held-out validation split. Hyperparameters chosen here are
chosen on private data and are not covered by any epsilon.
"""

import copy
import math
import warnings
from pathlib import Path

import numpy as np
import optuna
import optuna.visualization as vis
import pandas as pd
import yaml

from main import seed_everything
from src import fidelity, utility
from src.fidelity import to_eval_frame
from src.synthesizer import DPTVAESynthesizer
from src.training import apply_training_config, build_metadata

MODELS = ["tvae", "conditional_tvae"]


def metric_names(tune_config: dict) -> list[str]:
    """The fidelity metrics, then one utility score per utility target."""
    return list(fidelity.METRICS) + utility.metric_names(
        tune_config["utility"]["targets"]
    )


def check_weights(weights: dict[str, float], names: list[str]) -> None:
    unknown = sorted(set(weights) - set(names))
    if unknown:
        raise ValueError(f"Unknown metrics in weights: {unknown}; known: {names}")


def combine(
    scores: dict[str, float], weights: dict[str, float], names: list[str]
) -> float:
    """Weighted mean of the scores; a metric without a weight has weight 1."""
    check_weights(weights, names)
    weight = {name: weights.get(name, 1.0) for name in names}
    return sum(weight[name] * scores[name] for name in names) / sum(weight.values())


def split_rows(
    data: pd.DataFrame, val_fraction: float, split_seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and validation rows, fixed by split_seed."""
    rows = np.random.default_rng(split_seed).permutation(len(data))
    n_val = round(len(data) * val_fraction)
    return data.iloc[rows[n_val:]], data.iloc[rows[:n_val]]


def preprocess(
    train: pd.DataFrame, categorical_columns: list[str], ordinal_columns: list[str]
) -> tuple[DPTVAESynthesizer, pd.DataFrame]:
    """An unfitted synthesizer whose SDV transformers saw only the training rows."""
    synthesizer = DPTVAESynthesizer(
        build_metadata(train, categorical_columns, ordinal_columns),
        enforce_min_max_values=True,
        enforce_rounding=True,
        enable_gpu=False,
    )
    return synthesizer, synthesizer.preprocess(train)


def suggest(trial: optuna.Trial, model: str) -> None:
    trial.suggest_categorical("embedding_dim", [4, 8, 16, 32, 64, 128])
    trial.suggest_categorical("hidden_width", [32, 64, 128, 256])
    trial.suggest_int("hidden_depth", 1, 3)
    trial.suggest_float("l2scale", 1e-6, 1e-3, log=True)
    trial.suggest_categorical("batch_size", [64, 128, 256, 500])
    trial.suggest_float("loss_factor", 0.5, 5.0, log=True)


def training_section(params: dict, tune_config: dict) -> dict:
    """A `training` section as config.yaml has it, without `dp`."""
    dims = [params["hidden_width"]] * params["hidden_depth"]
    return {
        "model": tune_config["model"],
        "embedding_dim": params["embedding_dim"],
        "compress_dims": dims,
        "decompress_dims": list(dims),
        "l2scale": params["l2scale"],
        "batch_size": params["batch_size"],
        "epochs": tune_config["epochs"],
        "loss_factor": params["loss_factor"],
    }


def fit_trial(
    synthesizer: DPTVAESynthesizer,
    processed: pd.DataFrame,
    params: dict,
    tune_config: dict,
) -> DPTVAESynthesizer:
    """A fitted copy of the unfitted synthesizer, trained with DP off."""
    synthesizer = copy.deepcopy(synthesizer)
    training = training_section(params, tune_config) | {"dp": {"enabled": False}}
    apply_training_config(
        synthesizer, {"data": tune_config["data"], "training": training}
    )
    synthesizer.fit_processed_data(processed)
    return synthesizer


def draw(
    synthesizer: DPTVAESynthesizer, train_conditions: pd.DataFrame | None, n: int
) -> pd.DataFrame:
    """An unconditional draw, or with `train_conditions`, a draw conditioned on
    `n` of its rows resampled with replacement from the seeded NumPy generator.
    """
    if train_conditions is None:
        return synthesizer.sample(n)
    rows = np.random.randint(len(train_conditions), size=n)
    return synthesizer.sample_conditional(
        train_conditions.iloc[rows].reset_index(drop=True)
    )


def fit_and_score(
    synthesizer: DPTVAESynthesizer,
    processed: pd.DataFrame,
    train_conditions: pd.DataFrame | None,
    params: dict,
    tune_config: dict,
    val: pd.DataFrame,
    categorical: list[str],
    reference_maes: dict[str, float],
    seed: int,
) -> tuple[dict[str, float], dict[str, float]]:
    """Fit a copy of the unfitted synthesizer without DP and score it on val.

    Returns the scores the objective uses and the raw utility values (such as
    the MAE) that are only recorded.
    """
    synthesizer = fit_trial(synthesizer, processed, params, tune_config)
    losses = synthesizer.get_loss_values()["Loss"].to_numpy(dtype=float)
    if not np.isfinite(losses).all():
        raise optuna.TrialPruned("non-finite loss")
    numerical = [name for name in val.columns if name not in categorical]
    draws = []
    for _ in range(tune_config["n_draws"]):
        try:
            synth = draw(synthesizer, train_conditions, len(val))
        except (RuntimeError, ValueError) as e:
            # For example, NaN probabilities in torch.multinomial.
            raise optuna.TrialPruned(f"sampling failed: {e}")
        synth = to_eval_frame(synth[list(val.columns)], categorical)
        if not np.isfinite(synth[numerical].to_numpy()).all():
            raise optuna.TrialPruned("non-finite synthetic values")
        draws.append(synth)
    scores = fidelity.score_draws(val, draws, categorical, tune_config["corr"])
    raw = {}
    utility_config = tune_config["utility"]
    for target in utility_config["targets"]:
        try:
            score, target_raw = utility.score_draws(
                draws,
                val,
                target,
                utility_config,
                categorical,
                reference_maes.get(target),
                seed,
            )
        except ValueError as e:
            # For example, a draw holding a single class of the target.
            raise optuna.TrialPruned(f"utility model for {target!r} failed: {e}")
        scores[f"utility_{target}"] = score
        raw |= target_raw
    if not all(math.isfinite(value) for value in scores.values()):
        raise optuna.TrialPruned(f"non-finite scores: {scores}")
    return scores, raw


def study_settings(tune_config: dict) -> dict:
    """The settings a resumed study must share, or its trials do not compare."""
    return {
        "model": tune_config["model"],
        "epochs": tune_config["epochs"],
        "mode": tune_config["mode"],
        "metrics": metric_names(tune_config),
        "weights": tune_config["weights"],
        "val_fraction": tune_config["val_fraction"],
        "split_seed": tune_config["split_seed"],
        "corr": tune_config["corr"],
        "utility": tune_config["utility"],
    }


def create_study(tune_config: dict, dpath_study: Path) -> optuna.Study:
    kwargs = {
        "study_name": tune_config["study_name"],
        "storage": f"sqlite:///{dpath_study / 'study.db'}",
        "load_if_exists": True,
        "pruner": optuna.pruners.NopPruner(),
    }
    settings = study_settings(tune_config)
    names = metric_names(tune_config)
    match tune_config["mode"]:
        case "single":
            study = optuna.create_study(direction="maximize", **kwargs)
        case "multi":
            study = optuna.create_study(directions=["maximize"] * len(names), **kwargs)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
                study.set_metric_names(names)
        case mode:
            raise ValueError(f"Unknown mode: {mode!r}")

    stored = study.user_attrs.get("settings")
    if stored is not None and stored != settings:
        raise ValueError(
            f"Study {tune_config['study_name']!r} was created with {stored}, "
            f"not {settings}. Use another study_name."
        )
    study.set_user_attr("settings", settings)
    # Seeded past the existing trials, so a resumed study does not repeat the
    # parameters of earlier runs.
    study.sampler = optuna.samplers.TPESampler(
        multivariate=True, seed=tune_config["seed"] + len(study.trials)
    )
    return study


def write_best(params: dict, tune_config: dict, dpath: Path) -> None:
    dpath.mkdir(parents=True, exist_ok=True)
    best = {"training": training_section(params, tune_config)}
    (dpath / "best_params.yaml").write_text(yaml.safe_dump(best, sort_keys=False))


def pareto_plot(study: optuna.Study):
    """The Pareto front, or with more than 3 objectives, fidelity against utility.

    Optuna draws at most 3 objectives, so 4 or more are reduced to the mean of
    the fidelity scores and the mean of the utility scores. The highlighted
    trials are still those on the front of all objectives.
    """
    names = study.metric_names
    if len(names) <= 3:
        return vis.plot_pareto_front(study)
    fidelity_idx = [i for i, name in enumerate(names) if name in fidelity.METRICS]
    utility_idx = [i for i, name in enumerate(names) if name not in fidelity.METRICS]

    def targets(t: optuna.trial.FrozenTrial) -> tuple[float, float]:
        return (
            float(np.mean([t.values[i] for i in fidelity_idx])),
            float(np.mean([t.values[i] for i in utility_idx])),
        )

    return vis.plot_pareto_front(
        study, targets=targets, target_names=["fidelity (mean)", "utility (mean)"]
    )


def write_plots(study: optuna.Study, dpath_plots: Path) -> None:
    dpath_plots.mkdir(exist_ok=True)
    # fANOVA, because Optuna's default evaluator ranks parameters by how they
    # lower a custom target, and these scores are maximised.
    evaluator = optuna.importance.FanovaImportanceEvaluator(seed=0)
    if len(study.directions) == 1:
        figs = {
            "history": vis.plot_optimization_history(study),
            "importance": vis.plot_param_importances(study, evaluator=evaluator),
            "slice": vis.plot_slice(study),
            "parallel": vis.plot_parallel_coordinate(study),
            "contour": vis.plot_contour(study, params=["embedding_dim", "loss_factor"]),
        }
    else:
        figs = {"pareto": pareto_plot(study)}
        for i, name in enumerate(study.metric_names):

            def target(t: optuna.trial.FrozenTrial, i: int = i) -> float:
                return t.values[i]

            labels = {"target": target, "target_name": name}
            figs[f"history_{name}"] = vis.plot_optimization_history(study, **labels)
            complete = study.get_trials(states=[optuna.trial.TrialState.COMPLETE])
            # fANOVA fails on a constant metric, such as a utility score clipped
            # to 0 in every trial, and there is no importance to show.
            if len({t.values[i] for t in complete}) > 1:
                figs[f"importance_{name}"] = vis.plot_param_importances(
                    study, evaluator=evaluator, **labels
                )
            figs[f"slice_{name}"] = vis.plot_slice(study, **labels)
    for name, fig in figs.items():
        fig.write_html(dpath_plots / f"{name}.html")


def print_trial(trial: optuna.trial.FrozenTrial, names: list[str]) -> None:
    scores = "  ".join(f"{name}={trial.user_attrs[name]:.4f}" for name in names)
    print(
        f"  trial {trial.number}: combined={trial.user_attrs['combined']:.4f}  "
        f"{scores}  seed={trial.user_attrs['seed']}"
    )
    for key, value in trial.params.items():
        print(f"      {key}: {value}")


def run(tune_config: dict, dpath_study: Path) -> None:
    model = tune_config["model"]
    if model not in MODELS:
        raise ValueError(f"Unknown model: {model!r}")
    targets = tune_config["utility"]["targets"]
    utility.check_targets(targets)
    names = metric_names(tune_config)
    weights = tune_config["weights"]
    check_weights(weights, names)
    categorical = tune_config["data"]["categorical_columns"]
    ordinal = tune_config["data"]["ordinal_columns"]

    data = pd.read_csv(Path(tune_config["data"]["csv_path"]).expanduser())
    train, val = split_rows(
        data, tune_config["val_fraction"], tune_config["split_seed"]
    )
    synthesizer, processed = preprocess(train, categorical, ordinal)
    # The conditional model cannot generate without conditions.
    train_conditions = (
        train[tune_config["data"]["conditional_columns"]]
        if model == "conditional_tvae"
        else None
    )
    train_eval = to_eval_frame(train, categorical)
    val_eval = to_eval_frame(val, categorical)
    reference_maes = {
        target: utility.mean_mae(train_eval, val_eval, target)
        for target, spec in targets.items()
        if spec["task"] == "regression"
    }

    dpath_study.mkdir(parents=True, exist_ok=True)
    study = create_study(tune_config, dpath_study)
    # Fidelity only: utility is not compared with a model trained on real rows.
    baseline = fidelity.score_draws(
        val_eval, [train_eval], categorical, tune_config["corr"]
    )
    study.set_user_attr("baseline_train_vs_val", baseline)
    print(
        f"Train {len(train)} rows, validation {len(val)} rows. "
        f"Real train vs validation: {baseline}"
    )

    def objective(trial: optuna.Trial) -> float | tuple[float, ...]:
        seed = tune_config["seed"] + trial.number
        trial.set_user_attr("seed", seed)
        seed_everything(seed)
        suggest(trial, model)
        try:
            scores, raw = fit_and_score(
                synthesizer,
                processed,
                train_conditions,
                trial.params,
                tune_config,
                val_eval,
                categorical,
                reference_maes,
                seed,
            )
        except optuna.TrialPruned as e:
            trial.set_user_attr("prune_reason", str(e))
            raise
        for name, value in (scores | raw).items():
            trial.set_user_attr(name, value)
        combined = combine(scores, weights, names)
        trial.set_user_attr("combined", combined)
        if tune_config["mode"] == "single":
            return combined
        return tuple(scores[name] for name in names)

    study.optimize(
        objective, n_trials=tune_config["n_trials"], timeout=tune_config["timeout"]
    )

    complete = study.get_trials(states=[optuna.trial.TrialState.COMPLETE])
    if not complete:
        print("No trial completed.")
        return
    if tune_config["mode"] == "single":
        best = study.best_trial
        print(f"\nBest trial of {len(complete)} completed:")
        print_trial(best, names)
    else:
        front = sorted(study.best_trials, key=lambda t: -t.user_attrs["combined"])
        print(f"\nPareto front: {len(front)} of {len(complete)} completed trials:")
        for trial in front:
            print_trial(trial, names)
            write_best(
                trial.params,
                tune_config,
                dpath_study / "pareto" / f"trial_{trial.number}",
            )
        best = front[0]
    write_best(best.params, tune_config, dpath_study)
    if tune_config["plots"]:
        with warnings.catch_warnings():
            # Optuna marks some plots experimental.
            warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
            write_plots(study, dpath_study / "plots")
