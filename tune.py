"""Hyperparameter tuning, separate from the pipeline. Run `python tune.py`."""

from pathlib import Path

import yaml

from main import seed_everything
from src import tuning

DPATH_ROOT = Path(__file__).parent
FPATH_TUNE_CONFIG = DPATH_ROOT / "tune_config.yaml"


def main() -> None:
    tune_config = yaml.safe_load(FPATH_TUNE_CONFIG.read_text())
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
