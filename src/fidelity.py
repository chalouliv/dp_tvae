"""Fidelity scores of synthetic rows against real rows, each in [0, 1], higher better.

The scores match custom_data_synthesis/fidelity/evaluate_fidelity.py:

- fid_1d: KSComplement for numerical columns and TVComplement for categorical
  columns, averaged over columns.
- fid_2d: CorrelationSimilarity (1 - |corr_real - corr_syn| / 2) for numerical
  pairs, and ContingencySimilarity on values binned at the real data's edges for
  pairs with a categorical column, averaged over pairs.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sdmetrics.single_column import KSComplement, TVComplement

N_BINS = 20


def to_eval_frame(df: pd.DataFrame, categorical: list[str]) -> pd.DataFrame:
    """Categorical columns as strings, every other column as float."""
    return pd.DataFrame(
        {
            name: df[name].astype(str)
            if name in categorical
            else df[name].astype(float)
            for name in df.columns
        },
        index=df.index,
    )


def bins_from_real(
    real: pd.Series, synth: pd.Series, n_bins: int
) -> tuple[pd.Series, pd.Series]:
    """Both columns binned on n_bins equal-width bins over the real column's range.

    Synthetic values outside that range fall in the first or last bin.
    """
    edges = np.histogram_bin_edges(real, bins=n_bins)
    synth = synth.clip(edges[0], edges[-1])
    real_binned = pd.cut(real, edges, include_lowest=True, labels=False).astype(str)
    synth_binned = pd.cut(synth, edges, include_lowest=True, labels=False).astype(str)
    return real_binned, synth_binned


def fid_1d(
    real: pd.DataFrame, synth: pd.DataFrame, categorical: list[str], corr: str
) -> float:
    scores = []
    for name in real.columns:
        metric = TVComplement if name in categorical else KSComplement
        scores.append(metric.compute(real_data=real[name], synthetic_data=synth[name]))
    return float(np.mean(scores))


def correlation_scores(
    real: pd.DataFrame, synth: pd.DataFrame, numerical: list[str], corr: str
) -> np.ndarray:
    """CorrelationSimilarity for every pair of numerical columns."""
    if len(numerical) < 2:
        return np.empty(0)
    upper = np.triu_indices(len(numerical), k=1)
    real_corr = real[numerical].corr(method=corr).to_numpy()[upper]
    synth_corr = synth[numerical].corr(method=corr).to_numpy()[upper]
    # A constant synthetic column correlates with nothing, so it counts as 0. A
    # pair with a constant real column has no target to match and is left out.
    synth_corr = np.nan_to_num(synth_corr, nan=0.0)
    defined = ~np.isnan(real_corr)
    return 1 - np.abs(real_corr[defined] - synth_corr[defined]) / 2


def contingency_scores(
    real: pd.DataFrame, synth: pd.DataFrame, categorical: list[str]
) -> np.ndarray:
    """ContingencySimilarity for every pair with at least one categorical column."""
    columns = list(real.columns)
    pairs = [
        (i, j)
        for i in range(len(columns))
        for j in range(i + 1, len(columns))
        if columns[i] in categorical or columns[j] in categorical
    ]
    if not pairs:
        return np.empty(0)
    # Integer codes shared by real and synthetic, so equal labels match.
    codes = []
    for name in columns:
        real_col, synth_col = real[name], synth[name]
        if name not in categorical:
            real_col, synth_col = bins_from_real(real_col, synth_col, N_BINS)
        labels, uniques = pd.factorize(
            pd.concat([real_col, synth_col], ignore_index=True)
        )
        codes.append((labels[: len(real_col)], labels[len(real_col) :], len(uniques)))

    scores = []
    for i, j in pairs:
        real_a, synth_a, n_a = codes[i]
        real_b, synth_b, n_b = codes[j]
        real_freq = np.bincount(real_a * n_b + real_b, minlength=n_a * n_b) / len(
            real_a
        )
        synth_freq = np.bincount(synth_a * n_b + synth_b, minlength=n_a * n_b) / len(
            synth_a
        )
        scores.append(1 - np.abs(real_freq - synth_freq).sum() / 2)
    return np.array(scores)


def fid_2d(
    real: pd.DataFrame, synth: pd.DataFrame, categorical: list[str], corr: str
) -> float:
    numerical = [name for name in real.columns if name not in categorical]
    scores = np.concatenate(
        [
            correlation_scores(real, synth, numerical, corr),
            contingency_scores(real, synth, categorical),
        ]
    )
    return float(scores.mean()) if len(scores) else float("nan")


METRICS: dict[str, Callable[..., float]] = {"fid_1d": fid_1d, "fid_2d": fid_2d}


def check_weights(weights: dict[str, float]) -> None:
    unknown = sorted(set(weights) - set(METRICS))
    if unknown:
        raise ValueError(
            f"Unknown metrics in weights: {unknown}; known: {list(METRICS)}"
        )


def score_draws(
    real: pd.DataFrame, draws: list[pd.DataFrame], categorical: list[str], corr: str
) -> dict[str, float]:
    """Each metric averaged over the synthetic draws."""
    return {
        name: float(np.mean([metric(real, draw, categorical, corr) for draw in draws]))
        for name, metric in METRICS.items()
    }


def combine(scores: dict[str, float], weights: dict[str, float]) -> float:
    """Weighted mean of the scores; a metric without a weight has weight 1."""
    check_weights(weights)
    weight = {name: weights.get(name, 1.0) for name in METRICS}
    return sum(weight[name] * scores[name] for name in METRICS) / sum(weight.values())
