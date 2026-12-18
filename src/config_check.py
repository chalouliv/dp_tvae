'''
1. First check : all keys in config match expected format and do not break the config logic
2. Second chack: all paths can be followed, input data has correct columns that are all represeneted 
'''

import math
from pathlib import Path
import pandas as pd
from src.training import TVAE_KEYS

MODELS = ["tvae", "conditional_tvae"]

def is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value) -> bool:
    return is_int(value) or (isinstance(value, float) and math.isfinite(value))


def is_names(value) -> bool:
    return isinstance(value, list) and all(isinstance(name, str) for name in value)


def check_values(config: dict) -> list[str]:
    ## Reads config, checks for missing keys, key types,
    required = {
        "run": ["training", "generation", "output_dir", "seed"],
        "data": ["csv_path", "categorical_columns", "ordinal_columns"],
        "training": ["model", *TVAE_KEYS, "dp"],
        "generation": ["n_samples"],
    }
    errors = []
    for name, keys in required.items():
        if not isinstance(config.get(name), dict):
            errors.append(f"{name}: section is missing")
        else:
            errors += [f"{name}.{key}: missing" for key in keys if key not in config[name]]
    if errors:
        return errors

    run, data_config = config["run"], config["data"]
    training, generation = config["training"], config["generation"]

    def fail(key: str, value, expected: str) -> None:
        errors.append(f"{key}: must be {expected}, got {value!r}")

    for key in ["training", "generation"]:
        if not isinstance(run[key], bool):
            fail(f"run.{key}", run[key], "true or false")
    if not isinstance(run["output_dir"], str):
        fail("run.output_dir", run["output_dir"], "a path")
    if not is_int(run["seed"]) or not 0 <= run["seed"] < 2**32: ## NumPy accepts only seeds in this range.
        fail("run.seed", run["seed"], "an integer from 0 to 2**32 - 1")
    if not isinstance(data_config["csv_path"], str):
        fail("data.csv_path", data_config["csv_path"], "a path")
    if not is_names(data_config["categorical_columns"]):
        fail(
            "data.categorical_columns",
            data_config["categorical_columns"],
            "a list of column names",
        )
    ordinal = data_config["ordinal_columns"]
    if not isinstance(ordinal, dict):
        fail("data.ordinal_columns", ordinal, "a mapping of columns to categories, or {}")
    else:
        for name, categories in ordinal.items():
            if not isinstance(categories, list):
                fail(f"data.ordinal_columns.{name}", categories, "a list of categories")

    if training["model"] not in MODELS:
        fail("training.model", training["model"], f"one of {MODELS}")
    if training["model"] == "conditional_tvae":
        names = data_config.get("conditional_columns")
        if not is_names(names) or not names:
            fail("data.conditional_columns", names, "a list of at least one column name")
    for key in ["embedding_dim", "batch_size", "epochs"]:
        if not is_int(training[key]) or training[key] < 1:
            fail(f"training.{key}", training[key], "a positive integer")
    for key in ["compress_dims", "decompress_dims"]:
        dims = training[key]
        if not isinstance(dims, list) or not all(is_int(d) and d > 0 for d in dims):
            fail(f"training.{key}", dims, "a list of positive integers")
    if not is_number(training["l2scale"]) or training["l2scale"] < 0:
        fail("training.l2scale", training["l2scale"], "a number, 0 or above (write 1.0e-5, not 1e-5)")
    if not is_number(training["loss_factor"]) or training["loss_factor"] <= 0:
        fail("training.loss_factor", training["loss_factor"], "a positive number")

    dp = training["dp"]
    if not isinstance(dp, dict) or not isinstance(dp.get("enabled"), bool):
        errors.append("training.dp.enabled: must be true or false")
    elif dp["enabled"]:
        ## DPTVAE.fit uses a fixed noise multiplier, if there is one, over the target epsilon.
        noise = "noise_multiplier" if "noise_multiplier" in dp else "target_epsilon"
        for key in [noise, "max_grad_norm"]:
            if not is_number(dp.get(key)) or dp[key] <= 0:
                fail(f"training.dp.{key}", dp.get(key), "a positive number")
        delta = dp.get("target_delta")
        if not is_number(delta) or not 0 < delta < 1:
            fail("training.dp.target_delta", delta, "a number between 0 and 1 (write 1.0e-5, not 1e-5)")

    if not is_int(generation["n_samples"]) or generation["n_samples"] < 1:
        fail("generation.n_samples", generation["n_samples"], "a positive integer")
    return errors


def check_columns(config: dict, data: pd.DataFrame) -> list[str]:
    """Columns that are not in the CSV, or that do not fit its values."""
    data_config = config["data"]
    categorical = data_config["categorical_columns"]
    errors = []
    for name in categorical:
        if name not in data.columns:
            errors.append(f"data.categorical_columns: {name!r} is not in the CSV")

    for name, categories in data_config["ordinal_columns"].items():
        key = f"data.ordinal_columns.{name}"
        if name in categorical:
            errors.append(f"{key}: is also in categorical_columns")
        if len(categories) < 2:
            errors.append(f"{key}: needs at least two categories")
        if len(set(categories)) != len(categories):
            errors.append(f"{key}: lists a category twice")
        if name not in data.columns:
            errors.append(f"{key}: is not in the CSV")
            continue
        unlisted = data.loc[~data[name].isin(categories), name].unique().tolist()
        if unlisted:
            errors.append(f"{key}: the CSV holds values not listed here: {unlisted}")

    if config["training"]["model"] == "conditional_tvae":
        conditional = data_config["conditional_columns"]
        for name in conditional:
            if name not in data.columns:
                errors.append(f"data.conditional_columns: {name!r} is not in the CSV")
        if set(data.columns) <= set(conditional):
            errors.append("data.conditional_columns: leave at least one column out")
    return errors


def check_conditions(config: dict, data: pd.DataFrame | None) -> list[str]:
    """Conditions that the conditional model cannot generate from.

    Without `data`, the checks against the CSV's values are skipped.
    """
    if config["training"]["model"] != "conditional_tvae":
        return []
    if not config["run"]["generation"]:
        return []
    data_config = config["data"]
    conditional = data_config["conditional_columns"]
    ordinal = data_config["ordinal_columns"]
    conditions = config["generation"].get("conditions") or {}
    if not isinstance(conditions, dict):
        return ["generation.conditions: must map columns to distributions"]

    errors = []
    for name in conditional:
        if name not in conditions:
            errors.append(f"generation.conditions: no condition for column {name!r}")

    for name, spec in conditions.items():
        key = f"generation.conditions.{name}"
        if name not in conditional:
            errors.append(f"{key}: is not in data.conditional_columns")
            continue
        column = data[name] if data is not None and name in data.columns else None
        distribution = spec.get("distribution") if isinstance(spec, dict) else None

        if distribution == "normal":
            if not is_number(spec.get("mean")):
                errors.append(f"{key}.mean: must be a number")
            if not is_number(spec.get("sd")) or spec["sd"] < 0:
                errors.append(f"{key}.sd: must be a number, 0 or above")
            declared = name in ordinal or name in data_config["categorical_columns"]
            if declared or (
                column is not None and not pd.api.types.is_numeric_dtype(column)
            ):
                errors.append(f"{key}: 'normal' cannot be used on a categorical column")

        elif distribution == "categorical":
            proportions = spec.get("proportions")
            if not isinstance(proportions, dict) or not proportions:
                errors.append(f"{key}.proportions: must map categories to proportions")
                continue
            values = list(proportions.values())
            if not all(is_number(value) and value >= 0 for value in values):
                errors.append(f"{key}.proportions: must all be numbers, 0 or above")
            elif not math.isclose(sum(values), 1, abs_tol=1e-8):
                errors.append(f"{key}.proportions: sum to {sum(values)}, not 1")
            if name in ordinal:
                known = ordinal[name]
            elif column is not None:
                known = column.dropna().unique().tolist()
            else:
                continue
            unknown = [category for category in proportions if category not in known]
            if unknown:
                errors.append(
                    f"{key}.proportions: unknown categories {unknown}; known: {known}. "
                    "Quote keys such as 'yes' so YAML does not read them as booleans"
                )

        else:
            errors.append(f"{key}.distribution: must be 'normal' or 'categorical'")
    return errors


def check_step_inputs(config: dict, dpath_output: Path) -> list[str]:
    """A trained model that generation needs but that no step will write."""
    run = config["run"]
    fpath_model = dpath_output / "training" / "synthesizer.pkl"
    if run["generation"] and not run["training"] and not fpath_model.is_file():
        return [f"run.generation: training is off and {fpath_model} does not exist"]
    return []


def check_config(config: dict, dpath_root: Path) -> None:
    """Raise one error listing every problem. Config paths resolve against `dpath_root`."""
    if not isinstance(config, dict):
        raise ValueError("the config is empty or is not a mapping")

    errors = check_values(config)
    ## The other checks rely on well-formed values.
    if not errors:
        fpath_csv = dpath_root / Path(config["data"]["csv_path"]).expanduser()
        data = None
        if fpath_csv.is_file():
            data = pd.read_csv(fpath_csv)
            errors += check_columns(config, data)
        elif config["run"]["training"]:
            ## Generation does not read the CSV.
            errors.append(f"data.csv_path: {fpath_csv} does not exist")
        errors += check_conditions(config, data)
        dpath_output = dpath_root / Path(config["run"]["output_dir"]).expanduser()
        errors += check_step_inputs(config, dpath_output)

    if errors:
        lines = "\n".join(f"  - {error}" for error in errors)
        raise ValueError(f"problems in the config ({len(errors)}):\n{lines}")
