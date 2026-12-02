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
from src.fidelity import METRICS, check_weights, combine, score_draws, to_eval_frame
from src.preprocessing import DPATH_ROOT, build_metadata
from src.synthesizer import DPTVAESynthesizer
from src.training import apply_training_config

MODELS = ["tvae", "conditional_tvae"]


def split_rows(
    data: pd.DataFrame, val_fraction: float, split_seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and validation rows, fixed by split_seed."""
    rows = np.random.default_rng(split_seed).permutation(len(data))
    n_val = round(len(data) * val_fraction)
    return data.iloc[rows[n_val:]], data.iloc[rows[:n_val]]


def preprocess(
    train: pd.DataFrame, categorical_columns: list[str]
) -> tuple[DPTVAESynthesizer, pd.DataFrame]:
    """An unfitted synthesizer whose SDV transformers saw only the training rows."""
    synthesizer = DPTVAESynthesizer(
        build_metadata(train, categorical_columns),
        enforce_min_max_values=True,
        enforce_rounding=True,
        enable_gpu=False,
    )
    return synthesizer, synthesizer.preprocess(train)


def suggest(trial: optuna.Trial, model: str) -> None:
    trial.suggest_categorical("embedding_dim", [4, 8, 16])
    trial.suggest_categorical("hidden_width", [32, 64, 128, 256])
    trial.suggest_int("hidden_depth", 1, 3)
    trial.suggest_float("l2scale", 1e-6, 1e-3, log=True)
    trial.suggest_categorical("batch_size", [128, 256, 512, 1024])
    trial.suggest_float("loss_factor", 0.5, 5.0, log=True)
    if model == "conditional_tvae":
        trial.suggest_float("condition_dropout", 0.1, 0.9)


def training_section(params: dict, tune_config: dict) -> dict:
    """A `training` section as config.yaml has it, without `dp`."""
    dims = [params["hidden_width"]] * params["hidden_depth"]
    section = {"model": tune_config["model"]}
    if tune_config["model"] == "conditional_tvae":
        section["condition_dropout"] = params["condition_dropout"]
    return section | {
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


def fit_and_score(
    synthesizer: DPTVAESynthesizer,
    processed: pd.DataFrame,
    params: dict,
    tune_config: dict,
    val: pd.DataFrame,
    categorical: list[str],
) -> dict[str, float]:
    """Fit a copy of the unfitted synthesizer without DP and score it on val."""
    synthesizer = fit_trial(synthesizer, processed, params, tune_config)
    losses = synthesizer.get_loss_values()["Loss"].to_numpy(dtype=float)
    if not np.isfinite(losses).all():
        raise optuna.TrialPruned("non-finite loss")
    numerical = [name for name in val.columns if name not in categorical]
    draws = []
    for _ in range(tune_config["n_draws"]):
        try:
            synth = synthesizer.sample(len(val))
        except (RuntimeError, ValueError) as e:
            # For example, NaN probabilities in torch.multinomial.
            raise optuna.TrialPruned(f"sampling failed: {e}")
        synth = to_eval_frame(synth[list(val.columns)], categorical)
        if not np.isfinite(synth[numerical].to_numpy()).all():
            raise optuna.TrialPruned("non-finite synthetic values")
        draws.append(synth)
    scores = score_draws(val, draws, categorical, tune_config["corr"])
    if not all(math.isfinite(value) for value in scores.values()):
        raise optuna.TrialPruned(f"non-finite scores: {scores}")
    return scores


def study_settings(tune_config: dict) -> dict:
    """The settings a resumed study must share, or its trials do not compare."""
    return {
        "model": tune_config["model"],
        "epochs": tune_config["epochs"],
        "mode": tune_config["mode"],
        "metrics": list(METRICS),
        "weights": tune_config["weights"],
        "val_fraction": tune_config["val_fraction"],
        "split_seed": tune_config["split_seed"],
        "corr": tune_config["corr"],
    }


def create_study(tune_config: dict, dpath_study: Path) -> optuna.Study:
    kwargs = {
        "study_name": tune_config["study_name"],
        "storage": f"sqlite:///{dpath_study / 'study.db'}",
        "load_if_exists": True,
        "sampler": optuna.samplers.TPESampler(
            multivariate=True, seed=tune_config["seed"]
        ),
        "pruner": optuna.pruners.NopPruner(),
    }
    settings = study_settings(tune_config)
    match tune_config["mode"]:
        case "single":
            study = optuna.create_study(direction="maximize", **kwargs)
        case "multi":
            study = optuna.create_study(
                directions=["maximize"] * len(METRICS), **kwargs
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
                study.set_metric_names(list(METRICS))
        case mode:
            raise ValueError(f"Unknown mode: {mode!r}")

    stored = study.user_attrs.get("settings")
    if stored is not None and stored != settings:
        raise ValueError(
            f"Study {tune_config['study_name']!r} was created with {stored}, "
            f"not {settings}. Use another study_name."
        )
    study.set_user_attr("settings", settings)
    return study


def write_best(params: dict, tune_config: dict, dpath: Path) -> None:
    dpath.mkdir(parents=True, exist_ok=True)
    best = {"training": training_section(params, tune_config)}
    (dpath / "best_params.yaml").write_text(yaml.safe_dump(best, sort_keys=False))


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
        figs = {"pareto": vis.plot_pareto_front(study)}
        for i, name in enumerate(study.metric_names):

            def target(t: optuna.trial.FrozenTrial, i: int = i) -> float:
                return t.values[i]

            labels = {"target": target, "target_name": name}
            figs[f"history_{name}"] = vis.plot_optimization_history(study, **labels)
            figs[f"importance_{name}"] = vis.plot_param_importances(
                study, evaluator=evaluator, **labels
            )
            figs[f"slice_{name}"] = vis.plot_slice(study, **labels)
    for name, fig in figs.items():
        fig.write_html(dpath_plots / f"{name}.html")


def print_trial(trial: optuna.trial.FrozenTrial) -> None:
    scores = "  ".join(f"{name}={trial.user_attrs[name]:.4f}" for name in METRICS)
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
    weights = tune_config["weights"]
    check_weights(weights)
    categorical = tune_config["data"]["categorical_columns"]

    data = pd.read_csv(DPATH_ROOT / Path(tune_config["data"]["csv_path"]).expanduser())
    train, val = split_rows(
        data, tune_config["val_fraction"], tune_config["split_seed"]
    )
    synthesizer, processed = preprocess(train, categorical)
    val_eval = to_eval_frame(val, categorical)

    dpath_study.mkdir(parents=True, exist_ok=True)
    study = create_study(tune_config, dpath_study)
    baseline = score_draws(
        val_eval, [to_eval_frame(train, categorical)], categorical, tune_config["corr"]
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
            scores = fit_and_score(
                synthesizer, processed, trial.params, tune_config, val_eval, categorical
            )
        except optuna.TrialPruned as e:
            trial.set_user_attr("prune_reason", str(e))
            raise
        for name, value in scores.items():
            trial.set_user_attr(name, value)
        trial.set_user_attr("combined", combine(scores, weights))
        if tune_config["mode"] == "single":
            return combine(scores, weights)
        return tuple(scores[name] for name in METRICS)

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
        print_trial(best)
    else:
        front = sorted(study.best_trials, key=lambda t: -t.user_attrs["combined"])
        print(f"\nPareto front: {len(front)} of {len(complete)} completed trials:")
        for trial in front:
            print_trial(trial)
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
