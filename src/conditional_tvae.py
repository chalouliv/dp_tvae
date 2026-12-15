"""A conditional TVAE: a vanilla CVAE with ctgan's TVAE encoder and decoder.

The encoder sees the whole row, conditional columns included, so it learns
q(z | x, c). The decoder sees z and the conditional columns and reconstructs
only the other columns, so it learns p(x | z, c).
"""

import numpy as np
import pandas as pd
import torch
from ctgan.synthesizers.tvae import Encoder
from torch import Tensor, nn

from src.dp_tvae import DPTVAE, DPDecoder


class ConditionalTVAEModule(nn.Module):
    """TVAE whose decoder reads z and the condition spans of the encoded row.

    `condition_index` holds the positions of the conditional columns' spans in
    the encoded row. The decoder outputs only the other positions.
    """

    def __init__(
        self, encoder: Encoder, decoder: DPDecoder, condition_index: list[int]
    ):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.register_buffer(
            "condition_index", torch.tensor(condition_index, dtype=torch.long)
        )

    def forward(self, real: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        mu, std, logvar = self.encoder(real)
        z = torch.randn_like(std) * std + mu
        h = torch.cat([z, real[:, self.condition_index]], dim=1)
        return self.decoder.seq(h), self.decoder.sigma_rows(z), mu, logvar


class ConditionalDPTVAE(DPTVAE):
    """`DPTVAE` with a conditional decoder. Training is `DPTVAE.fit` unchanged."""

    def __init__(self, conditional_columns: list[str], **kwargs):
        super().__init__(**kwargs)
        self.conditional_columns = list(conditional_columns)

    def _column_infos(self) -> dict:
        return {
            info.column_name: info
            for info in self.transformer._column_transform_info_list
        }

    def categories(self, name: str) -> list:
        """The categories of a discrete or ordinal column; empty for a continuous one."""
        info = self._column_infos()[name]
        if info.column_type == "continuous":
            return []
        if info.column_type == "ordinal":
            return list(info.transform.categories_[0])
        return list(info.transform.dummies)

    def _condition_spans(self) -> list[tuple[int, int]]:
        starts, start = {}, 0
        for info in self.transformer._column_transform_info_list:
            starts[info.column_name] = (start, start + info.output_dimensions)
            start += info.output_dimensions
        missing = [name for name in self.conditional_columns if name not in starts]
        if missing:
            raise ValueError(f"Conditional columns not in the data: {missing}")
        return [starts[name] for name in self.conditional_columns]

    def _build_module(self, data_dim: int) -> nn.Module:
        # Runs before the privacy engine is built, so a missing column spends
        # no budget.
        spans = self._condition_spans()
        # Kept for the loss and for sampling. The encoder is not kept, as in ctgan.
        self.condition_index = [i for start, end in spans for i in range(start, end)]
        conditions = set(self.condition_index)
        self.target_index = [i for i in range(data_dim) if i not in conditions]
        if not self.target_index:
            raise ValueError(
                "Every column is conditional, so the decoder has nothing to "
                f"reconstruct: {self.conditional_columns}"
            )
        self.target_info = [
            info
            for column, info in zip(
                self.transformer._column_transform_info_list,
                self.transformer.output_info_list,
            )
            if column.column_name not in self.conditional_columns
        ]
        encoder = Encoder(data_dim, self.compress_dims, self.embedding_dim)
        self.decoder = DPDecoder(
            self.embedding_dim + len(self.condition_index),
            self.decompress_dims,
            len(self.target_index),
        )
        return ConditionalTVAEModule(encoder, self.decoder, self.condition_index)

    def _target(self, real: Tensor) -> Tensor:
        return real[:, self.target_index]

    def encode_conditions(self, processed: pd.DataFrame) -> np.ndarray:
        """Encode every conditional column of `processed` as in training.

        `processed` holds condition values already transformed by SDV. Returns
        the condition spans in the order of `conditional_columns`.
        """
        missing = [
            name for name in self.conditional_columns if name not in processed.columns
        ]
        if missing:
            raise ValueError(f"No condition given for conditional columns: {missing}")
        infos = self._column_infos()
        blocks = []
        for name in self.conditional_columns:
            info = infos[name]
            if info.column_type == "continuous":
                blocks.append(
                    self.transformer._transform_continuous(info, processed[[name]])
                )
            else:
                blocks.append(
                    self.transformer._transform_discrete(info, processed[[name]])
                )
        return np.hstack(blocks).astype("float32")

    def sample_conditional(self, conditions: np.ndarray) -> pd.DataFrame:
        """Decode one row per condition row, in batches, as ctgan's `sample` does."""
        self.decoder.eval()
        # ctgan moves a loaded model to the GPU if there is one.
        device = self._device
        conditions_t = torch.from_numpy(conditions).to(device)
        batches = []
        with torch.no_grad():
            for start in range(0, len(conditions), self.batch_size):
                batch = conditions_t[start : start + self.batch_size]
                # Drawn on the CPU from the seeded global generator, as in ctgan.
                z = torch.randn(len(batch), self.embedding_dim)
                h = torch.cat([z.to(device), batch], dim=1)
                batches.append(torch.tanh(self.decoder.seq(h)).cpu().numpy())
        data = np.zeros((len(conditions), self.transformer.output_dimensions))
        if batches:
            data[:, self.target_index] = np.concatenate(batches)
        data[:, self.condition_index] = conditions
        # ctgan's inverse transform adds normal(0, sigma) noise to each
        # continuous value; a zero sigma keeps the given conditions.
        sigmas = np.zeros(self.transformer.output_dimensions)
        sigmas[self.target_index] = self.decoder.sigma.detach().cpu().numpy()
        return self.transformer.inverse_transform(data, sigmas)

    def sample(self, samples: int) -> pd.DataFrame:
        """SDV's `sample` calls this. The model cannot generate without conditions."""
        raise ValueError(
            "The conditional_tvae model needs a condition for every conditional "
            f"column: {self.conditional_columns}"
        )