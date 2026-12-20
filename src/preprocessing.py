from pathlib import Path
import pandas as pd
from sdv.metadata import Metadata
from src.synthesizer import DPTVAESynthesizer

NAME = "preprocessing"
DPATH_ROOT = Path(__file__).parent.parent
TABLE_NAME = "table"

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


def run(config: dict, dpath_output: Path) -> None:
    data_config = config["data"]
    dpath_preprocessing = dpath_output / "preprocessing"
    data = pd.read_csv(DPATH_ROOT / Path(data_config["csv_path"]).expanduser())
    ordinal_columns = data_config["ordinal_columns"]
    metadata = build_metadata(data, data_config["categorical_columns"], ordinal_columns)
    synthesizer = DPTVAESynthesizer(
        metadata,
        ordinal_columns=ordinal_columns,
        enforce_min_max_values=True,
        enforce_rounding=True,
        enable_gpu=False,
    )
    processed = synthesizer.preprocess(data)
    metadata.save_to_json(dpath_preprocessing / "metadata.json")
    processed.to_pickle(dpath_preprocessing / "processed.pkl")
    synthesizer.save(dpath_preprocessing / "synthesizer.pkl")
    return print(f"Done with {NAME} \n")