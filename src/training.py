import json
from pathlib import Path

import pandas as pd

from src.synthesizer import DPTVAESynthesizer

## From SDV's TVAE
TVAE_KEYS = [
    "embedding_dim",
    "compress_dims",
    "decompress_dims",
    "l2scale",
    "batch_size",
    "epochs",
    "loss_factor",
]


def apply_training_config(synthesizer: DPTVAESynthesizer, config: dict) -> None:
    training_config = config["training"]
    for key in TVAE_KEYS:
        value = training_config[key]
        if key.endswith("_dims"):
            value = tuple(value)
        setattr(synthesizer, key, value)
        synthesizer._model_kwargs[key] = value
    synthesizer.dp = training_config["dp"]
    synthesizer.model = training_config["model"]
    if synthesizer.model == "conditional_tvae":
        synthesizer.conditional_columns = config["data"]["conditional_columns"]
        synthesizer.condition_dropout = training_config["condition_dropout"]


def model_record(synthesizer: DPTVAESynthesizer) -> dict:
    record = {"model": synthesizer.model}
    if synthesizer.model == "conditional_tvae":
        record["conditional_columns"] = synthesizer.conditional_columns
        record["condition_dropout"] = synthesizer.condition_dropout
    return record


def run(config: dict, dpath_output: Path) -> None:
    dpath_preprocessing = dpath_output / "preprocessing"
    dpath_training = dpath_output / "training"
    synthesizer = DPTVAESynthesizer.load(dpath_preprocessing / "synthesizer.pkl")
    processed = pd.read_pickle(dpath_preprocessing / "processed.pkl")
    apply_training_config(synthesizer, config)
    synthesizer.fit_processed_data(processed)
    privacy = model_record(synthesizer) | synthesizer._model.privacy
    synthesizer.save(dpath_training / "synthesizer.pkl")
    synthesizer.get_loss_values().to_csv(dpath_training / "loss.csv", index=False)
    (dpath_training / "privacy.json").write_text(json.dumps(privacy, indent=2))
