from pathlib import Path

import numpy as np
import pandas as pd

from src.synthesizer import DPTVAESynthesizer


def require_sdtype(name: str, distribution: str, sdtype: str, required: str) -> None:
    if sdtype != required:
        raise ValueError(
            f"Distribution {distribution!r} cannot be used on column {name!r}, "
            f"which is {sdtype}"
        )


def draw_condition(
    name: str, spec: dict, sdtype: str, categories: list, n_samples: int
) -> np.ndarray:
    """Draw `n_samples` values for one conditional column from its condition."""
    distribution = spec["distribution"]
    match distribution:
        case "normal":
            require_sdtype(name, distribution, sdtype, "numerical")
            return np.random.normal(spec["mean"], spec["sd"], n_samples)
        case "categorical":
            require_sdtype(name, distribution, sdtype, "categorical")
            proportions = spec["proportions"]
            unknown = [key for key in proportions if key not in categories]
            if unknown:
                raise ValueError(
                    f"Proportions for column {name!r} name unknown categories "
                    f"{unknown}; known: {categories}. Quote keys such as 'yes' "
                    "so YAML does not read them as booleans."
                )
            return np.random.choice(
                list(proportions), size=n_samples, p=list(proportions.values())
            )
        case _:
            raise ValueError(
                f"Unknown distribution {distribution!r} for column {name!r}"
            )


def draw_conditions(
    generation_config: dict, synthesizer: DPTVAESynthesizer
) -> pd.DataFrame:
    """One column per conditional column with a condition, `n_samples` rows."""
    if synthesizer.model != "conditional_tvae":
        raise ValueError(f"Model {synthesizer.model!r} is not conditional")
    n_samples = generation_config["n_samples"]
    (table,) = synthesizer.get_metadata().tables.values()
    conditions = pd.DataFrame(index=range(n_samples))
    for name, spec in (generation_config.get("conditions") or {}).items():
        if name not in synthesizer.conditional_columns:
            raise ValueError(f"Column {name!r} has a condition but is not conditional")
        conditions[name] = draw_condition(
            name,
            spec,
            table.columns[name]["sdtype"],
            synthesizer._model.categories(name),
            n_samples,
        )
    return conditions


def run(config: dict, dpath_output: Path) -> None:
    generation_config = config["generation"]
    synthesizer = DPTVAESynthesizer.load(dpath_output / "training" / "synthesizer.pkl")
    if synthesizer.model == "conditional_tvae":
        conditions = draw_conditions(generation_config, synthesizer)
        synthetic = synthesizer.sample_conditional(conditions)
    else:
        synthetic = synthesizer.sample(generation_config["n_samples"])
    synthetic.to_csv(dpath_output / "generation" / "synthetic.csv", index=False)
