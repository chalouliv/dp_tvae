"""ctgan's DataTransformer with an ordinal column type."""

import numpy as np
import pandas as pd
from ctgan.data_transformer import ColumnTransformInfo, DataTransformer, SpanInfo
from sklearn.preprocessing import OrdinalEncoder

class OrdinalDataTransformer(DataTransformer):
    """ctgan's DataTransformer that encodes ordinal columns as a scaled rank.

    `ordinal_columns` maps each ordinal column to its categories, lowest first.
    A category is encoded as its rank, scaled to [-1, 1] for ctgan's tanh output.
    """

    def __init__(self, ordinal_columns: dict[str, list], **kwargs):
        super().__init__(**kwargs)
        self._ordinal_columns = ordinal_columns

    def _fit_discrete(self, data: pd.DataFrame) -> ColumnTransformInfo:
        name = data.columns[0]
        if name not in self._ordinal_columns:
            return super()._fit_discrete(data)
        categories = (pd.Series(self._ordinal_columns[name]).astype(data[name].dtype).to_numpy(dtype=object)) 
        encoder = OrdinalEncoder(categories=[categories]).fit(categories[:, None])
        return ColumnTransformInfo(
            column_name=name,
            column_type="ordinal",
            transform=encoder,
            output_info=[SpanInfo(1, "tanh")],
            output_dimensions=1,
        )

    def _transform_discrete(self, column_transform_info: ColumnTransformInfo, data: pd.DataFrame) -> np.ndarray:
        if column_transform_info.column_type != "ordinal":
            return super()._transform_discrete(column_transform_info, data)
        encoder = column_transform_info.transform
        ranks = encoder.transform(data.to_numpy(dtype=object))
        return 2 * ranks / (len(encoder.categories_[0]) - 1) - 1 

    def _inverse_transform_discrete(self, column_transform_info: ColumnTransformInfo, column_data: np.ndarray) -> pd.Series | np.ndarray:
        if column_transform_info.column_type != "ordinal":
            return super()._inverse_transform_discrete(
                column_transform_info, column_data
            )
        encoder = column_transform_info.transform
        top = len(encoder.categories_[0]) - 1
        ranks = np.clip(np.rint((column_data + 1) * top / 2), 0, top)
        return encoder.inverse_transform(ranks)[:, 0]

    def inverse_transform(self, data: np.ndarray, sigmas: np.ndarray | None = None) -> pd.DataFrame:
        """ctgan's, after adding the noise that it adds only to continuous columns."""
        if sigmas is not None and self._ordinal_columns:
            data = data.copy()
            start = 0
            for info in self._column_transform_info_list:
                if info.column_type == "ordinal":
                    data[:, start] = np.random.normal(data[:, start], sigmas[start])
                start += info.output_dimensions
        return super().inverse_transform(data, sigmas)