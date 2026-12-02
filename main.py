import random
from pathlib import Path

import numpy as np
import torch
import yaml

from src import generation, preprocessing, training

DPATH_ROOT = Path(__file__).parent
FPATH_CONFIG = DPATH_ROOT / "config.yaml"
WORKFLOWS = [
    ("preprocessing", preprocessing),
    ("training", training),
    ("generation", generation),
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    config = yaml.safe_load(FPATH_CONFIG.read_text())
    run_config = config["run"]
    dpath_output = DPATH_ROOT / Path(run_config["output_dir"]).expanduser()

    seed_everything(run_config["seed"])

    for name, workflow in WORKFLOWS:
        if not run_config[name]:
            continue
        (dpath_output / name).mkdir(parents=True, exist_ok=True)
        workflow.run(config, dpath_output)


if __name__ == "__main__":
    main()
