"""
Fidelity analysis, run on either a flagged config or the default paths in this file.
"""
import sys
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")  # write files only, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sdmetrics.column_pairs import ContingencySimilarity, CorrelationSimilarity
from sdmetrics.single_column import KSComplement, TVComplement


DPATH_ROOT = Path(__file__).parent.parent

## File defaults
N_BINS = 20
COEF = "Pearson"
BASELINE = True 

## Defaults when there is no config flag
DEFAULTS = {
    "real": Path("/home/chaliv/links/projects/rrg-jbpoline/chaliv/rotation_1/input_data/input_train_lr_combined.csv"),
    "synthetic_dir": Path("/home/chaliv/links/projects/rrg-jbpoline/chaliv/rotation_1/custom_TVAE/output/try_now_combined"),
    "out_dir": Path("/home/chaliv/links/projects/rrg-jbpoline/chaliv/rotation_1/custom_TVAE/output/try_now_combined/fidelity"),
    "categorical": ["PTGENDER", "DX_bl"],
    "ordinal": {},  ## column -> its categories, lowest first. Do not also list it in categorical
    "seed": 0 
}

## Load config or default if no --config
def load_config() -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="YAML config file from CVAE_v1")
    args = parser.parse_args()

    cfg = dict(DEFAULTS)
    if args.config:  # no flag -> keep DEFAULTS
        with open(args.config) as f:
            big_cfg = yaml.safe_load(f)
        cfg["real"] = Path(big_cfg["data"]["csv_path"])
        cfg["synthetic_dir"] = Path(big_cfg["run"]["output_dir"])
        cfg["out_dir"] = Path(f"{big_cfg["run"]["output_dir"]}/fidelity")
        cfg["categorical"] = big_cfg["data"]["categorical_columns"]
        cfg["ordinal"] = big_cfg["data"].get("ordinal_columns") or {}  ## configs from before ordinal columns have no such key
        cfg["seed"] = big_cfg["run"]["seed"]
    return cfg

## Load real and synthetic datasets 
def load_data(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    real_df = pd.read_csv(cfg["real"])
    synth_df = pd.read_csv(f"{cfg["synthetic_dir"]}/generation/synthetic.csv")

    ## Check columns match for later analysis
    diff = set(real_df.columns) ^ set(synth_df.columns)
    if diff:
        sys.exit(f"Error: Columns in real and synthetic datasets do not match")

    return real_df, synth_df

## Replace each ordinal category with its rank (0 = lowest), so ordinal columns are scored
## as numerical ones (KS, correlation), same as in tuning (src/fidelity.py)
def ordinal_to_ranks(df: pd.DataFrame, categ: list[str], ordinal: dict[str, list]) -> pd.DataFrame:
    df = df.copy()
    for c, categories in ordinal.items():
        if c not in df.columns:
            sys.exit(f"Error: Ordinal column {c} is not in the data")
        if c in categ:
            sys.exit(f"Error: Column {c} is listed as both ordinal and categorical")
        unlisted = set(df[c].dropna()) - set(categories)
        if unlisted:
            sys.exit(f"Error: Ordinal column {c} holds values not in its categories: {unlisted}")
        df[c] = df[c].map({category: rank for rank, category in enumerate(categories)}).astype(float)
    return df

## For comparison between categorical and numerical datasets, need to bin numerical data
## Make n bins of equal size based on values in the real data (can look at making it quantile) 
def bins_from_real(real_col: pd.Series, synth_col: pd.Series, n_bins: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    edges = np.histogram_bin_edges(real_col, bins=n_bins) ## find edges of bins based on real data
    synth_clipped = synth_col.clip(edges[0], edges[-1]) ## if synthetic data falls outside a the range of bins it is rounded to highest or lowest
    real_binned = pd.cut(real_col, edges, include_lowest=True, labels=False).astype(str)
    synth_binned = pd.cut(synth_clipped, edges, include_lowest=True, labels=False).astype(str)
    return real_binned, synth_binned, edges

def binned_df(real_df: pd.DataFrame, synth_df: pd.DataFrame, categ : list[str], n_bins: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    ## binned numerical columns for contingency score with categorical
    real_binned = pd.DataFrame(index=real_df.index)
    synth_binned = pd.DataFrame(index=synth_df.index)
    columns = list(real_df.columns)
    edges = {}  ## numerical column name -> array of n_bins + 1 bin edges
    for c in columns:
        if c in categ:
            real_binned[c] = real_df[c].astype(str)
            synth_binned[c] = synth_df[c].astype(str)
        else:
            real_binned[c], synth_binned[c], edges[c] = bins_from_real(real_df[c], synth_df[c], n_bins)
    return real_binned, synth_binned, edges 


def score_one_dimensional(real: pd.DataFrame, synth: pd.DataFrame, categ: list[str], ordinal: dict[str, list]) -> pd.DataFrame: 
    rows = []
    for c in real.columns: 
        if c in categ: 
            metric, score = "TVComplement", TVComplement.compute(real_data=real[c], synthetic_data=synth[c])
        else: 
            metric, score = "KSComplement", KSComplement.compute(real_data=real[c], synthetic_data=synth[c])
        
        col_type = "categorical" if c in categ else "ordinal" if c in ordinal else "numerical"
        rows.append({"column": c, "type": col_type,
                     "metric": metric, "score": float(score)})
    return pd.DataFrame(rows)

def score_two_dimensional(real: pd.DataFrame, synth: pd.DataFrame, categ: list[str], coef = str) -> pd.DataFrame:
    columns = list(real.columns)
    real_binned, synth_binned, _ = binned_df(real, synth, categ, N_BINS)
    rows = []
    for i, a in enumerate(columns):
        for b in columns[i + 1:]:  ## Upper triangle, columns not paired with themselves 
            a_num = a not in categ
            b_num = b not in categ
            if a_num and b_num:
                metric = f"CorrelationSimilarity ({coef})"
                score = CorrelationSimilarity.compute(
                    real_data=real[[a, b]],
                    synthetic_data=synth[[a, b]],
                    coefficient=coef,
                )
                real_corr = real[a].corr(real[b], method=coef.lower())
                synth_corr = synth[a].corr(synth[b], method=coef.lower())
            else:  ## at least one column is categorical
                metric = "ContingencySimilarity"
                score = ContingencySimilarity.compute(
                    real_data=real_binned[[a, b]],
                    synthetic_data=synth_binned[[a, b]],
                )
                real_corr = synth_corr = np.nan

            rows.append({
                "column_1": a,
                "column_2": b,
                "metric": metric,
                "score": float(score),
                "real_correlation": real_corr,
                "synthetic_correlation": synth_corr,
            })

    return pd.DataFrame(rows)


def plot_distribution(real: pd.DataFrame, synth: pd.DataFrame, categ: list[str], ordinal: dict[str, list],
                      one_result: pd.DataFrame, out_dir: Path, n_plot_cols: int = 3,
                      labels: tuple[str, str] = ("Real", "Synthetic")) -> Path:
    """Written with CLAUDE: One subplot per column comparing real and synthetic, titled with its 1D score.
    Numerical columns use the bin edges from binned_df, and ordinal columns show every category in order. Saves distributions.png in out_dir."""
    real_binned, synth_binned, edges = binned_df(real, synth, categ, N_BINS)
    columns = list(real.columns)
    scores = one_result.set_index("column")

    n_cols = min(n_plot_cols, len(columns))
    n_rows = int(np.ceil(len(columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.6 * n_rows), squeeze=False)
    axes = axes.ravel()

    for ax, c in zip(axes, columns):
        if c in categ:
            ## share of rows in each level, real levels first (most common first),
            ## then any levels that only appear in the synthetic data
            r = real_binned[c][real[c].notna()]
            s = synth_binned[c][synth[c].notna()]
            levels = list(r.value_counts().index)
            levels += [lvl for lvl in s.unique() if lvl not in levels]
            p = r.value_counts(normalize=True).reindex(levels, fill_value=0)
            q = s.value_counts(normalize=True).reindex(levels, fill_value=0)
            x = np.arange(len(levels))
            width = 0.4
            ax.bar(x - width / 2, p.values, width, alpha=0.5, label=labels[0])
            ax.bar(x + width / 2, q.values, width, alpha=0.5, label=labels[1])
            many = len(levels) > 4
            ax.set_xticks(x, levels, rotation=45 if many else 0, ha="right" if many else "center")
            ax.set_ylabel("Share of rows")
        elif c in ordinal:
            ## share of rows in each category, lowest to highest, including unused ones
            levels = ordinal[c]
            x = np.arange(len(levels))
            p = real[c].value_counts(normalize=True).reindex(x, fill_value=0)
            q = synth[c].value_counts(normalize=True).reindex(x, fill_value=0)
            width = 0.4
            ax.bar(x - width / 2, p.values, width, alpha=0.5, label=labels[0])
            ax.bar(x + width / 2, q.values, width, alpha=0.5, label=labels[1])
            step = int(np.ceil(len(levels) / 15))  ## label only some categories when there are many
            many = len(levels) > 4
            ax.set_xticks(x[::step], levels[::step], rotation=45 if many else 0, ha="right" if many else "center")
            ax.set_ylabel("Share of rows")
        else:
            ## density histograms on the real-data bin edges; synthetic values outside
            ## the real range are clipped into the end bins, same as in bins_from_real
            e = edges[c]
            r = real[c].dropna()
            s = synth[c].dropna().clip(e[0], e[-1])
            ax.hist(r, bins=e, density=True, alpha=0.5, label=labels[0])
            ax.hist(s, bins=e, density=True, alpha=0.5, label=labels[1])
            ax.set_ylabel("Density")

        ax.set_title(f"{c}\n{scores.loc[c, 'metric']} = {scores.loc[c, 'score']:.3f}", fontsize=10)

    for ax in axes[len(columns):]:  ## hide empty slots in the last row
        ax.set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))  ## leave room for the legend at the top

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fpath = out_dir / "distributions.png"
    fig.savefig(fpath, dpi=150)
    plt.close(fig)
    print(f"Saved to {fpath}")
    return fpath

def plot_contingency_heatmap(two_result: pd.DataFrame, out_dir: Path) -> Path | None:
    """Written with CLAUDE: Heatmap of the pairwise 2D scores from score_two_dimensional, one cell per column pair.
    Pairs of numerical or ordinal columns show CorrelationSimilarity, any pair with a categorical column
    shows ContingencySimilarity. Saves contingency_heatmap.png in out_dir."""
    if two_result.empty:  ## fewer than two columns, nothing to pair
        print("No column pairs to plot, skipping contingency heatmap")
        return None

    ## column order as it appears in the results (same as the data)
    names = list(pd.unique(pd.concat([two_result["column_1"], two_result["column_2"]])))
    idx = {name: i for i, name in enumerate(names)}

    ## symmetric matrix of scores, diagonal left empty (NaN)
    matrix = np.full((len(names), len(names)), np.nan)
    for _, row in two_result.iterrows():
        i, j = idx[row["column_1"]], idx[row["column_2"]]
        matrix[i, j] = matrix[j, i] = row["score"]

    size = max(5, 0.7 * len(names) + 2)  ## grow the figure with the number of columns
    fig, ax = plt.subplots(figsize=(size + 1, size))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")  ## NaN diagonal shows as blank
    im = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=0, vmax=1)

    ## write the score in each cell, dark text on light cells and light text on dark cells
    if len(names) <= 20:  ## past this the numbers become unreadable
        for i in range(len(names)):
            for j in range(len(names)):
                if not np.isnan(matrix[i, j]):
                    ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="black" if matrix[i, j] > 0.6 else "white")

    ax.set_xticks(np.arange(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(names)), names)
    ax.set_title("Pairwise similarity (1 = real and synthetic match)\n"
                 "numerical/ordinal pairs: CorrelationSimilarity, otherwise: ContingencySimilarity",
                 fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Score")
    fig.tight_layout()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fpath = out_dir / "contingency_heatmap.png"
    fig.savefig(fpath, dpi=150)
    plt.close(fig)
    print(f"Saved to {fpath}")
    return fpath

def split_real(real: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    shuffled = real.sample(frac=1, random_state=seed)
    half = len(shuffled) // 2
    return shuffled.iloc[:half], shuffled.iloc[half:]

def run_analysis(first: pd.DataFrame, second: pd.DataFrame, categ: list[str], ordinal: dict[str, list], out_dir: Path, labels: tuple[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    one_result = score_one_dimensional(first, second, categ, ordinal)
    one_result.to_csv(out_dir / "one_dimensional.csv", index=False, float_format="%.4f")
    plot_distribution(first, second, categ, ordinal, one_result, out_dir, labels=labels)

    two_result = score_two_dimensional(first, second, categ, COEF)
    two_result.to_csv(out_dir / "two_dimensional.csv", index=False, float_format="%.4f")
    plot_contingency_heatmap(two_result, out_dir)

    print(f"Mean 1D score: {one_result['score'].mean():.3f}   "
          f"Mean 2D score: {two_result['score'].mean():.3f}")
    return one_result, two_result

def summarize(one_result: dict, two_result: dict) -> dict:
    return 0


def main():
    cfg = load_config()
    real_df, synth_df = load_data(cfg)
    real_df = ordinal_to_ranks(real_df, cfg["categorical"], cfg["ordinal"])
    synth_df = ordinal_to_ranks(synth_df, cfg["categorical"], cfg["ordinal"])
    out_dir = Path(cfg["out_dir"])

    ## Real vs synthetic
    one_result, two_result = run_analysis(real_df, synth_df, cfg["categorical"], cfg["ordinal"], out_dir, labels = ("Real", "Synthetic"))

    ## Baseline: one half of the real data vs the other half
    if BASELINE:
        half_a, half_b = split_real(real_df, cfg["seed"])
        base_one, base_two = run_analysis(half_a, half_b, cfg["categorical"], cfg["ordinal"], out_dir / "baseline", labels=("Real half A", "Real half B"))


if __name__ == "__main__":
    main()