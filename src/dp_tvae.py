"""ctgan's TVAE with a DP-SGD training loop.

Everything except `DPTVAE.fit`, `DPTVAE.sample` and the decoder's `sigma` layer is ctgan 0.13.0's.
"""

import secrets

import numpy as np
import pandas as pd
import torch
from ctgan.data_transformer import DataTransformer
from ctgan.synthesizers.base import random_state
from ctgan.synthesizers.tvae import TVAE, Decoder, Encoder
from opacus import PrivacyEngine
from torch import Tensor, nn
from torch.nn.functional import cross_entropy, one_hot
from torch.utils.data import DataLoader, TensorDataset

## ctgan's starting value and clamp range for the decoder's output scales.
SIGMA_INIT = 0.1
SIGMA_MIN = 0.01
SIGMA_MAX = 1.0
NOT_PRIVATE_NOTE = (
    "Trained without differential privacy. This model has no privacy guarantee."
)


class DPDecoder(Decoder):
    ## ctgan's decoder but sigma moved into a Linear layer so (Opacus) DP-SGD can compute per-row gradiants for it
    def __init__(self, embedding_dim: int, decompress_dims, data_dim: int):
        super().__init__(embedding_dim, decompress_dims, data_dim)
        del self.sigma
        self.sigma_head = nn.Linear(1, data_dim, bias=False)
        nn.init.constant_(self.sigma_head.weight, SIGMA_INIT)

    @property
    def sigma(self) -> Tensor:
        return self.sigma_head.weight[:, 0]

    def sigma_rows(self, z: Tensor) -> Tensor:
        return self.sigma_head(z.new_ones(z.shape[0], 1))


class TVAEModule(nn.Module):
    ## Encoder and decoder together, so (Opacus) DP-SGD can wrap both at once
    def __init__(self, encoder: Encoder, decoder: DPDecoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, real: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        mu, std, logvar = self.encoder(real)
        z = torch.randn_like(std) * std + mu
        return self.decoder.seq(z), self.decoder.sigma_rows(z), mu, logvar


def row_losses(
    rec: Tensor,
    real: Tensor,
    sigma_rows: Tensor,
    mu: Tensor,
    logvar: Tensor,
    output_info: list,
    factor: float,
) -> tuple[Tensor, Tensor]:
    ## Calculate loss per row using ctgan's `_loss_function` (ctgan default is per batch)
    terms = []
    st = 0
    for column_info in output_info:
        for span_info in column_info:
            ed = st + span_info.dim
            if span_info.activation_fn != "softmax":
                std = sigma_rows[:, st]
                eq = real[:, st] - torch.tanh(rec[:, st])
                terms.append(eq**2 / 2 / std**2 + torch.log(std))
            else:
                target = torch.argmax(real[:, st:ed], dim=-1)
                terms.append(cross_entropy(rec[:, st:ed], target, reduction="none"))
            st = ed
    reconstruction = torch.stack(terms, dim=1).sum(dim=1) * factor
    kl = -0.5 * torch.sum(1 + logvar - mu**2 - logvar.exp(), dim=1)
    return reconstruction, kl


def sample_spans(raw: Tensor, output_info: list, sample_modes: bool = True) -> Tensor:
    ## Replaces ctgan's `torch.tanh(fake)` before `inverse_transform`.
    ## `raw` is the decoder output before tanh; the loss trains softmax spans with cross-entropy
    ## on these values, so they are logits. ctgan's inverse_transform takes the argmax of each
    ## softmax span (the category of a discrete column, the Gaussian mode of a continuous one),
    ## which gives every row the most likely value when the logits barely depend on z.
    ## Here each span is instead one-hot of a draw from softmax(logits), so inverse_transform's
    ## argmax returns the drawn value. Post-processing only: the DP guarantee is unchanged.
    ## sample_modes=False draws discrete columns only and keeps argmax for continuous modes.
    out = torch.tanh(raw)
    st = 0
    for column_info in output_info:
        is_continuous = column_info[0].activation_fn == "tanh"  # [alpha (tanh), modes (softmax)]
        for span_info in column_info:
            ed = st + span_info.dim
            if span_info.activation_fn == "softmax" and (sample_modes or not is_continuous):
                probs = torch.softmax(raw[:, st:ed], dim=1)
                drawn = torch.multinomial(probs, 1).squeeze(1)
                out[:, st:ed] = one_hot(drawn, span_info.dim).to(out.dtype)
            st = ed
    return out


class DPTVAE(TVAE):
    ## ctgan's TVAE trained with DP-SGD when `dp["enabled"]` is true

    def __init__(self, dp: dict, **kwargs):
        super().__init__(**kwargs)
        self.dp = dp
        self.privacy = None

    def _build_module(self, data_dim: int) -> nn.Module:
        """Build the encoder and `self.decoder`, and return the module to train.

        The module's forward takes a batch of encoded rows and returns
        `(rec, sigma_rows, mu, logvar)`. Also sets `target_info`, the
        `output_info` of the columns `rec` reconstructs.
        """
        encoder = Encoder(data_dim, self.compress_dims, self.embedding_dim)
        self.decoder = DPDecoder(self.embedding_dim, self.decompress_dims, data_dim)
        self.target_info = self.transformer.output_info_list
        return TVAEModule(encoder, self.decoder)

    def _target(self, real: Tensor) -> Tensor:
        """The part of each encoded row that the loss compares `rec` with."""
        return real

    @random_state
    def sample(self, samples: int, sample_modes: bool = True) -> pd.DataFrame:
        """ctgan's `TVAE.sample`, with categories and modes drawn rather than argmax'd.

        See `sample_spans`. `sample_modes=False` keeps ctgan's argmax for the
        Gaussian mode of continuous columns.
        """
        self.decoder.eval()
        steps = samples // self.batch_size + 1
        data = []
        with torch.no_grad():
            for _ in range(steps):
                noise = torch.randn(self.batch_size, self.embedding_dim).to(self._device)
                fake, sigmas = self.decoder(noise)
                fake = sample_spans(fake, self.transformer.output_info_list, sample_modes)
                data.append(fake.cpu().numpy())
        data = np.concatenate(data, axis=0)[:samples]
        return self.transformer.inverse_transform(data, sigmas.detach().cpu().numpy())

    @random_state
    def fit(self, train_data: pd.DataFrame, discrete_columns=()) -> None:
        self.transformer = DataTransformer()
        self.transformer.fit(train_data, discrete_columns)
        train_data = self.transformer.transform(train_data)
        dataset = TensorDataset(torch.from_numpy(train_data.astype("float32")))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        module = self._build_module(self.transformer.output_dimensions)
        optimizer = torch.optim.Adam(module.parameters(), weight_decay=self.l2scale)

        ## Opacus wraps the module but shares its parameters.
        train_module = module
        if self.dp["enabled"]:
            engine = PrivacyEngine()
            ## Seeded from OS entropy so the noise cannot be reproduced from run.seed.
            noise_generator = torch.Generator().manual_seed(secrets.randbits(63))
            train_module, optimizer, loader = engine.make_private_with_epsilon(
                module=module,
                optimizer=optimizer,
                data_loader=loader,
                target_epsilon=self.dp["target_epsilon"],
                target_delta=self.dp["target_delta"],
                epochs=self.epochs,
                max_grad_norm=self.dp["max_grad_norm"],
                noise_generator=noise_generator,
            )

        epoch_losses = []
        for epoch in range(self.epochs):
            loss_total, n_rows = 0.0, 0
            for (real,) in loader:
                optimizer.zero_grad()
                rec, sigma_rows, mu, logvar = train_module(real)
                reconstruction, kl = row_losses(
                    rec,
                    self._target(real),
                    sigma_rows,
                    mu,
                    logvar,
                    self.target_info,
                    self.loss_factor,
                )
                loss = reconstruction + kl
                loss.mean().backward()
                optimizer.step()
                self.decoder.sigma_head.weight.data.clamp_(SIGMA_MIN, SIGMA_MAX)
                loss_total += loss.sum().item()
                n_rows += real.shape[0]
            # Per row, not per batch, because a Poisson batch can be empty.
            mean_loss = loss_total / n_rows if n_rows else None
            epoch_losses.append({"Epoch": epoch, "Loss": mean_loss})
        self.loss_values = pd.DataFrame(epoch_losses)

        optimizer.zero_grad(set_to_none=True)
        if self.dp["enabled"]:
            self.privacy = {
                "dp_enabled": True,
                "epsilon": engine.get_epsilon(self.dp["target_delta"]),
                "delta": self.dp["target_delta"],
                "noise_multiplier": optimizer.noise_multiplier,
                "max_grad_norm": self.dp["max_grad_norm"],
                "accountant": engine.accountant.mechanism(),
                "secure_mode": False,
            }
            # Drop the hooks and per-row gradients so the pickled model holds
            # only plain PyTorch modules and nothing computed from single rows.
            train_module.remove_hooks()
            train_module.to_standard_module()
            # Opacus stores its per-parameter state as attributes, such as
            # summed_grad. A plain Parameter has none.
            for parameter in module.parameters():
                vars(parameter).clear()
        else:
            self.privacy = {
                "dp_enabled": False,
                "epsilon": None,
                "note": NOT_PRIVATE_NOTE,
            }