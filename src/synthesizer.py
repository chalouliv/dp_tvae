"""SDV's TVAESynthesizer with a DP model, plain or conditional."""

import pandas as pd
from sdv.single_table import TVAESynthesizer
from sdv.single_table.ctgan import _validate_no_category_dtype
from sdv.single_table.utils import detect_discrete_columns

from src.conditional_tvae import ConditionalDPTVAE
from src.dp_tvae import DPTVAE


class DPTVAESynthesizer(TVAESynthesizer):
    """SDV's TVAESynthesizer whose model is a `DPTVAE` or a `ConditionalDPTVAE`. """
    def __init__(
        self,
        metadata,
        dp: dict | None = None,
        model: str = "tvae",
        conditional_columns: list[str] | None = None,
        ordinal_columns: dict[str, list] | None = None,
        **kwargs,
    ):
        super().__init__(metadata, **kwargs)
        self.dp = dp
        self.model = model
        self.conditional_columns = conditional_columns
        self.ordinal_columns = ordinal_columns or {}

    def _fit(self, processed_data: pd.DataFrame) -> None:
        _validate_no_category_dtype(processed_data)
        transformers = self._data_processor._hyper_transformer.field_transformers
        discrete_columns = detect_discrete_columns(
            self.metadata, processed_data, transformers
        )
        match self.model:
            case "tvae":
                self._model = DPTVAE(
                    dp=self.dp,
                    ordinal_columns=self.ordinal_columns,
                    **self._model_kwargs,
                )
            case "conditional_tvae":
                self._model = ConditionalDPTVAE(
                    conditional_columns=self.conditional_columns,
                    dp=self.dp,
                    ordinal_columns=self.ordinal_columns,
                    **self._model_kwargs,
                )
            case _:
                raise ValueError(f"Unknown model: {self.model!r}")
        self._model.fit(processed_data, discrete_columns=discrete_columns)

    def sample_conditional(self, conditions: pd.DataFrame) -> pd.DataFrame:
        """Sample one row per row of `conditions`, in original units.

        `conditions` holds a value for every conditional column. In the output,
        the conditional columns hold the given values after SDV's rounding and
        clipping.
        """
        if self.model != "conditional_tvae":
            raise ValueError(f"Model {self.model!r} is not conditional")
        if len(conditions.columns):
            processed = self._data_processor.transform(conditions, is_condition=True)
        else:
            processed = pd.DataFrame(index=conditions.index)
        raw = self._model.sample_conditional(self._model.encode_conditions(processed))
        # Use the given values, not the decoded ones, which hold the float
        # error of ctgan's encode-decode round trip.
        for name in processed.columns:
            raw[name] = processed[name].to_numpy()
        return self._data_processor.reverse_transform(raw)
