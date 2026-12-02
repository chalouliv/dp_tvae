"""A conditional TVAE: the decoder also sees the conditional columns, as in CVAE2."""

import numpy as np
import pandas as pd
import torch
from ctgan.synthesizers.base import random_state
from ctgan.synthesizers.tvae import Encoder
from torch import Tensor, nn

from src.dp_tvae import DPTVAE, DPDecoder


def span_owners(spans: list[tuple[int, int]]) -> Tensor:
    """For each encoded condition dimension, the index of its conditional column."""
    owners = [k for k, (start, end) in enumerate(spans) for _ in range(start, end)]
    return torch.tensor(owners, dtype=torch.long)


def decoder_input(
    z: Tensor, conditions: Tensor, shown: Tensor, owners: Tensor
) -> Tensor:
    """Concatenate z, the condition spans with hidden ones zeroed, and the mask."""
    return torch.cat([z, conditions * shown[:, owners], shown], dim=1)


class ConditionalTVAEModule(nn.Module):
    """TVAE whose decoder reads z, the shown condition spans and one mask bit each.

    `spans` holds each conditional column's (start, end) in the encoded row.
    During training each conditional column is hidden independently with
    probability `condition_dropout`; a hidden column's span is set to zero.
    """

    def __init__(
        self,
        encoder: Encoder,
        decoder: DPDecoder,
        spans: list[tuple[int, int]],
        condition_dropout: float,
    ):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.n_conditions = len(spans)
        self.condition_dropout = condition_dropout
        index = [i for start, end in spans for i in range(start, end)]
        self.register_buffer("condition_index", torch.tensor(index, dtype=torch.long))
        self.register_buffer("owners", span_owners(spans))

    def forward(self, real: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        mu, std, logvar = self.encoder(real)
        z = torch.randn_like(std) * std + mu
        # The mask does not depend on the data, so it costs no privacy budget.
        shown = (
            torch.rand(real.shape[0], self.n_conditions, device=real.device)
            >= self.condition_dropout
        ).float()
        h = decoder_input(z, real[:, self.condition_index], shown, self.owners)
        return self.decoder.seq(h), self.decoder.sigma_rows(z), mu, logvar


class ConditionalDPTVAE(DPTVAE):
    """`DPTVAE` with a conditional decoder. Training is `DPTVAE.fit` unchanged."""

    def __init__(
        self, conditional_columns: list[str], condition_dropout: float, **kwargs
    ):
        super().__init__(**kwargs)
        self.conditional_columns = list(conditional_columns)
        self.condition_dropout = condition_dropout

    def _column_infos(self) -> dict:
        return {
            info.column_name: info
            for info in self.transformer._column_transform_info_list
        }

    def categories(self, name: str) -> list:
        """The categories of a discrete column, as fitted; empty for a continuous one."""
        info = self._column_infos()[name]
        if info.column_type == "continuous":
            return []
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
        condition_width = sum(end - start for start, end in spans)
        encoder = Encoder(data_dim, self.compress_dims, self.embedding_dim)
        self.decoder = DPDecoder(
            self.embedding_dim + condition_width + len(spans),
            self.decompress_dims,
            data_dim,
        )
        # Kept for sampling. The encoder is not kept, as in ctgan.
        self.condition_spans = spans
        return ConditionalTVAEModule(
            encoder, self.decoder, spans, self.condition_dropout
        )

    def encode_conditions(
        self, processed: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode the columns in `processed` as in training; other columns are hidden.

        `processed` holds condition values already transformed by SDV. Returns
        the condition spans, with zeros for hidden columns, and the mask.
        """
        infos = self._column_infos()
        n_rows = len(processed)
        blocks, shown = [], []
        for name in self.conditional_columns:
            info = infos[name]
            if name in processed.columns:
                if info.column_type == "continuous":
                    block = self.transformer._transform_continuous(
                        info, processed[[name]]
                    )
                else:
                    block = self.transformer._transform_discrete(
                        info, processed[[name]]
                    )
                shown.append(np.ones(n_rows))
            else:
                block = np.zeros((n_rows, info.output_dimensions))
                shown.append(np.zeros(n_rows))
            blocks.append(block)
        conditions = np.hstack(blocks) if blocks else np.zeros((n_rows, 0))
        mask = np.stack(shown, axis=1) if shown else np.zeros((n_rows, 0))
        return conditions.astype("float32"), mask.astype("float32")

    def sample_conditional(
        self, conditions: np.ndarray, shown: np.ndarray
    ) -> pd.DataFrame:
        """Decode one row per condition row, in batches, as ctgan's `sample` does."""
        self.decoder.eval()
        # ctgan moves a loaded model to the GPU if there is one.
        device = self._device
        conditions_t = torch.from_numpy(conditions).to(device)
        shown_t = torch.from_numpy(shown).to(device)
        owners = span_owners(self.condition_spans).to(device)
        batches = []
        with torch.no_grad():
            for start in range(0, len(conditions), self.batch_size):
                stop = start + self.batch_size
                # Drawn on the CPU from the seeded global generator, as in ctgan.
                z = torch.randn(len(conditions_t[start:stop]), self.embedding_dim)
                h = decoder_input(
                    z.to(device), conditions_t[start:stop], shown_t[start:stop], owners
                )
                batches.append(torch.tanh(self.decoder.seq(h)).cpu().numpy())
        data = (
            np.concatenate(batches)
            if batches
            else np.zeros((0, self.transformer.output_dimensions))
        )
        return self.transformer.inverse_transform(
            data, self.decoder.sigma.detach().cpu().numpy()
        )

    @random_state
    def sample(self, samples: int) -> pd.DataFrame:
        """Sample with every conditional column hidden. SDV's `sample` calls this."""
        conditions, shown = self.encode_conditions(pd.DataFrame(index=range(samples)))
        return self.sample_conditional(conditions, shown)
