import argparse
import logging
from datetime import datetime
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src import generation, training
from src.config_check import check_config

DPATH_ROOT = Path(__file__).parent
FPATH_CONFIG = DPATH_ROOT / "config.yaml"
WORKFLOWS = [
    ("training", training),
    ("generation", generation),
]
LOGGER = logging.getLogger("custom_tvae")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def start_log(dpath_output: Path) -> None:
    dpath_logs = dpath_output / "logs"
    dpath_logs.mkdir(parents=True, exist_ok=True)
    fpath_log = dpath_logs / f"run_{datetime.now():%Y%m%d_%H%M%S}.log"
    handler = logging.FileHandler(fpath_log, encoding="utf-8")
    # From libraries, keep only warnings and errors.
    handler.addFilter(lambda r: r.name == LOGGER.name or r.levelno >= logging.WARNING)
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(message)s", handlers=[handler], force=True
    )
    LOGGER.setLevel(logging.INFO)
    logging.captureWarnings(True)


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

    start_log(dpath_output)
    start = time.perf_counter()
    LOGGER.info(
        "Run started with %s\n%s",
        args.config,
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
    )

    try:
        seed_everything(run_config["seed"])

        for name, workflow in WORKFLOWS:
            if not run_config[name]:
                continue
            LOGGER.info("Step started: %s", name)
            (dpath_output / name).mkdir(parents=True, exist_ok=True)
            workflow.run(config, dpath_output)
    except Exception:
        LOGGER.exception("Run failed")
        raise
    LOGGER.info("Run finished in %.1f s", time.perf_counter() - start)


if __name__ == "__main__":
    main()

