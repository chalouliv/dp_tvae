"""SDV's TVAESynthesizer with a DP model, plain or conditional."""

import pandas as pd
from sdv.single_table import TVAESynthesizer
from sdv.single_table.ctgan import _validate_no_category_dtype
from sdv.single_table.utils import detect_discrete_columns

from src.conditional_tvae import ConditionalDPTVAE
from src.dp_tvae import DPTVAE


class DPTVAESynthesizer(TVAESynthesizer):
    """SDV's TVAESynthesizer whose model is a `DPTVAE` or a `ConditionalDPTVAE`.

    The model settings may be left out until training sets them.
    """

    def __init__(
        self,
        metadata,
        dp: dict | None = None,
        model: str = "tvae",
        conditional_columns: list[str] | None = None,
        condition_dropout: float | None = None,
        **kwargs,
    ):
        super().__init__(metadata, **kwargs)
        self.dp = dp
        self.model = model
        self.conditional_columns = conditional_columns
        self.condition_dropout = condition_dropout

    def _fit(self, processed_data: pd.DataFrame) -> None:
        _validate_no_category_dtype(processed_data)
        transformers = self._data_processor._hyper_transformer.field_transformers
        discrete_columns = detect_discrete_columns(
            self.metadata, processed_data, transformers
        )
        match self.model:
            case "tvae":
                self._model = DPTVAE(dp=self.dp, **self._model_kwargs)
            case "conditional_tvae":
                self._model = ConditionalDPTVAE(
                    conditional_columns=self.conditional_columns,
                    condition_dropout=self.condition_dropout,
                    dp=self.dp,
                    **self._model_kwargs,
                )
            case _:
                raise ValueError(f"Unknown model: {self.model!r}")
        self._model.fit(processed_data, discrete_columns=discrete_columns)

    def sample_conditional(self, conditions: pd.DataFrame) -> pd.DataFrame:
        """Sample one row per row of `conditions`, in original units.

        `conditions` holds only the shown conditional columns; it may have no
        columns, which hides every conditional column. In the output, the shown
        columns hold the given values after SDV's rounding and clipping.
        """
        if self.model != "conditional_tvae":
            raise ValueError(f"Model {self.model!r} is not conditional")
        if len(conditions.columns):
            processed = self._data_processor.transform(conditions, is_condition=True)
        else:
            processed = pd.DataFrame(index=conditions.index)
        encoded, shown = self._model.encode_conditions(processed)
        raw = self._model.sample_conditional(encoded, shown)
        # Use the given values, not the decoded ones, which ctgan's inverse
        # transform has noised.
        for name in processed.columns:
            raw[name] = processed[name].to_numpy()
        return self._data_processor.reverse_transform(raw)
