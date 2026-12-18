import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from src import generation, preprocessing, training
from src.config_check import check_config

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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run the DP TVAE pipeline.", allow_abbrev=False
    )
    ## A relative path resolves against the working directory, as in any shell
    ## command; paths inside the config still resolve against the repository root.
    parser.add_argument(
        "--config",
        type=Path,
        default=FPATH_CONFIG,
        help="config file (default: config.yaml at the repository root)",
    )

    ## Dry run check of the config
    parser.add_argument(
        "--check", 
        action="store_true",
        help="check the config and exit"
    )

    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.expanduser().read_text())
    try:
        check_config(config, DPATH_ROOT)
    except ValueError as e:
        parser.exit(1, f"{args.config}: {e}\n")
    if args.check:
        print(f"{args.config}: config OK")
        return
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

