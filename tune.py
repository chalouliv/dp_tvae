"""Hyperparameter tuning, separate from the pipeline.

Run `python tune.py`, or `python tune.py --config path/to/config.yaml`.
"""

import argparse
from pathlib import Path

import yaml

from main import seed_everything
from src import tuning

DPATH_ROOT = Path(__file__).parent
FPATH_TUNE_CONFIG = DPATH_ROOT / "tune_config.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=FPATH_TUNE_CONFIG,
        help=f"Path to the tuning config YAML (default: {FPATH_TUNE_CONFIG.name})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fpath_config = args.config.expanduser()
    tune_config = yaml.safe_load(fpath_config.read_text())
    dpath_study = (
        DPATH_ROOT
        / Path(tune_config["output_dir"]).expanduser()
        / tune_config["study_name"]
    )
    # Each trial reseeds from seed + trial number; this covers the set-up.
    seed_everything(tune_config["seed"])
    tuning.run(tune_config, dpath_study)


if __name__ == "__main__":
    main()