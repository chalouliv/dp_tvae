import json
import logging
import time
from pathlib import Path
import pandas as pd
from sdv.metadata import Metadata
from src.synthesizer import DPTVAESynthesizer
import warnings

## Hides warning during training all opacus warnings that need to be looked at, 
## will need to be changed when finished 
warnings.filterwarnings("ignore", message="Secure RNG turned off")
warnings.filterwarnings("ignore", message="Optimal order is the largest alpha")
warnings.filterwarnings("ignore", message="Full backward hook is firing")

NAME = "training"
TABLE_NAME = "table"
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
LOGGER = logging.getLogger("custom_tvae")

def build_metadata(
    data: pd.DataFrame,
    categorical_columns: list[str],
    ordinal_columns: dict[str, list],
) -> Metadata:
    metadata = Metadata.detect_from_dataframes({TABLE_NAME: data})
    for (
        name
    ) in categorical_columns:  ## redundent just to make sure categorical are captured
        metadata.update_column(name, sdtype="categorical", table_name=TABLE_NAME)
    ## SDV has no ordinal type and passes categorical columns on unchanged.
    for name in ordinal_columns:
        metadata.update_column(name, sdtype="categorical", table_name=TABLE_NAME)
    metadata.validate()
    return metadata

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

def model_record(synthesizer: DPTVAESynthesizer) -> dict:
    record = {"model": synthesizer.model}
    if synthesizer.model == "conditional_tvae":
        record["conditional_columns"] = synthesizer.conditional_columns
    return record

def run(config: dict, dpath_output: Path) -> None:
    ## Output directory
    dpath_training = dpath_output / "training"

    ## Preprocessing run 
    data_config = config["data"]
    data = pd.read_csv(Path(data_config["csv_path"]).expanduser())
    ordinal_columns = data_config["ordinal_columns"]
    metadata = build_metadata(data, data_config["categorical_columns"], ordinal_columns)
    meta_path = dpath_training / "metadata.json"
    if meta_path.exists():
        meta_path.unlink()
        print(f"metadata.json already existed in {dpath_training}. Deleting and replacing.")
    metadata.save_to_json(dpath_training / "metadata.json")

    synthesizer = DPTVAESynthesizer(
        metadata,
        ordinal_columns=ordinal_columns,
        enforce_min_max_values=True,
        enforce_rounding=True,
        enable_gpu=False,
    )
    processed = synthesizer.preprocess(data)
    processed.to_pickle(dpath_training / "processed.pkl")
    print(f"Done with preprocessing.")

    ## Training run 
    apply_training_config(synthesizer, config)
    start = time.perf_counter()
    synthesizer.fit_processed_data(processed)
    duration = time.perf_counter() - start
    synthesizer.save(dpath_training / "synthesizer.pkl")

    ## Privacy 
    privacy = model_record(synthesizer) | synthesizer._model.privacy
    (dpath_training / "privacy.json").write_text(json.dumps(privacy, indent=2))

    ## Loss values
    losses = synthesizer.get_loss_values()
    losses.to_csv(dpath_training / "loss.csv", index=False)

    ## Log info
    last = losses.iloc[-1]
    LOGGER.info(
        "Training finished: model=%s, epochs=%d, duration=%.1f s\n"
        "  final losses: reconstruction=%s, KL=%s\n"
        "  privacy: %s",
        synthesizer.model,
        len(losses),
        duration,
        last["Reconstruction_Loss"],
        last["KL_Loss"],
        f"epsilon={privacy['epsilon']}, delta={privacy['delta']}"
        if privacy["dp_enabled"]
        else "DP off",
    )

    print(f"Done with training.")