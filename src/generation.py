from pathlib import Path
import numpy as np
import pandas as pd
from src.synthesizer import DPTVAESynthesizer
from sdv.utils import load_synthesizer

def draw_condition(
    name: str, spec: dict, sdtype: str, categories: list, n_samples: int
) -> np.ndarray:
    ## Draw `n_samples` values for one conditional column from its condition.
    distribution = spec["distribution"]
    match distribution:
        case "normal":
            return np.random.normal(spec["mean"], spec["sd"], n_samples)
        case "categorical":
            proportions = spec["proportions"]
            return np.random.choice(
                list(proportions), size=n_samples, p=list(proportions.values())
            )


def draw_conditions(
    generation_config: dict, synthesizer: DPTVAESynthesizer
) -> pd.DataFrame:
    ## One column per conditional column with a condition, `n_samples` rows.
    n_samples = generation_config["n_samples"]
    (table,) = synthesizer.get_metadata().tables.values()
    conditions = pd.DataFrame(index=range(n_samples))
    for name, spec in (generation_config.get("conditions") or {}).items():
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
    synthesizer = load_synthesizer(dpath_output / "training" / "synthesizer.pkl")
    if synthesizer.model == "conditional_tvae":
        conditions = draw_conditions(generation_config, synthesizer)
        synthetic = synthesizer.sample_conditional(conditions)
    else:
        synthetic = synthesizer.sample(generation_config["n_samples"])
    synthetic.to_csv(dpath_output / "generation" / "synthetic.csv", index=False)
    print(f"Done with generation. \n")
