"""
Fidelity analysis, run on either a flagged config or the default paths in this file.
It is intended to run with conditional distribution shifts in mind.
 
When the synthetic data were generated with a shifted distribution of a conditional column
(for example more CN in DX_bl, or an older AGE), the plain real-vs-synthetic report mixes the
shift you asked for with the model's own errors. Two conditional checks:
  1. shift check   did the conditional column come out with the target distribution
                   (categorical: shares vs target; numerical: values vs a target scipy distribution)
  2. per class     real vs synthetic inside each level of the condition (quantile bins for a
                   numerical condition), plotted next to a real-vs-real baseline
"""
import sys
import re
from pathlib import Path
import argparse
 
import matplotlib
matplotlib.use("Agg")  # write files only, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sdmetrics.column_pairs import ContingencySimilarity, CorrelationSimilarity
from sdmetrics.single_column import KSComplement, TVComplement
 
 
DPATH_ROOT = Path(__file__).parent.parent
 
## File defaults
N_BINS = 20
COEF = "Pearson"
BASELINE = False
 
## Conditional checks
N_COND_BINS = 4        ## quantile bins used as "classes" for a numerical conditional column
MIN_ROWS = 10          ## skip a level with fewer rows than this (per real half, or synthetic)
PER_CLASS_PLOTS = True ## distributions.png for each level
 
## Defaults when there is no config flag
DEFAULTS = {
    "real": Path("/home/chaliv/links/projects/rrg-jbpoline/chaliv/rotation_1/input_data/input_utility_1_train.csv"),
    "synthetic_dir": Path("/home/chaliv/links/projects/rrg-jbpoline/chaliv/rotation_1/custom_TVAE/output/conditional_test_0.8drop"),
    "out_dir": Path("/home/chaliv/links/projects/rrg-jbpoline/chaliv/rotation_1/custom_TVAE/output/conditional_test_0.8drop"),
    "categorical": ["PTGENDER", "DX_bl"],
    "conditional": True,
    "conditional_columns": ["DX_bl"],
    "conditions": {"DX_bl": {"distribution": "categorical", "proportions": {"CN": 0.5, "SMC": 0.1, "LMCI": 0.1, "EMCI": 0.1, "AD": 0.2}}},
    "seed": 0,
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
        out = big_cfg["run"]["output_dir"]
        cfg["real"] = Path(big_cfg["data"]["csv_path"])
        cfg["synthetic_dir"] = Path(out)
        cfg["out_dir"] = Path(out) / "fidelity"
        cfg["categorical"] = big_cfg["data"]["categorical_columns"]
        cfg["conditional"] = big_cfg["generation"]["conditional"]
        cfg["conditional_columns"] = big_cfg["data"]["conditional_columns"]
        ## target distribution per conditional column; missing -> that column's shift check is skipped
        cfg["conditions"] = big_cfg["generation"].get("conditions")
        cfg["seed"] = big_cfg["run"]["seed"]
    return cfg
 
## Load real and synthetic datasets
def load_data(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    real_df = pd.read_csv(cfg["real"])
    synth_df = pd.read_csv(Path(cfg["synthetic_dir"]) / "generation" / "synthetic.csv")
 
    ## Check columns match for later analysis
    diff = set(real_df.columns) ^ set(synth_df.columns)
    if diff:
        sys.exit(f"Error: Columns in real and synthetic datasets do not match: {sorted(diff)}")
    return real_df, synth_df[real_df.columns]  ## same column order as the real data
 
## For comparison between categorical and numerical datasets, need to bin numerical data
## Make n bins of equal size based on values in the real data (can look at making it quantile)
def bins_from_real(real_col: pd.Series, synth_col: pd.Series, n_bins: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    edges = np.histogram_bin_edges(real_col.dropna(), bins=n_bins) ## find edges of bins based on real data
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
 
 
def score_one_dimensional(real: pd.DataFrame, synth: pd.DataFrame, categ: list[str]) -> pd.DataFrame:
    rows = []
    for c in real.columns:
        if c in categ:
            #print(f"Categorical {c} \n")
            metric, score = "TVComplement", TVComplement.compute(real_data=real[c], synthetic_data=synth[c])
        else:
            #print(f"Numerical {c} \n")
            metric, score = "KSComplement", KSComplement.compute(real_data=real[c], synthetic_data=synth[c])
 
        rows.append({"column": c, "type": "categorical" if c in categ else "numerical",
                     "metric": metric, "score": float(score)})
    return pd.DataFrame(rows)
 
def score_two_dimensional(real: pd.DataFrame, synth: pd.DataFrame, categ: list[str], coef: str = COEF) -> pd.DataFrame:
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
 
 
def plot_distribution(real: pd.DataFrame, synth: pd.DataFrame, categ: list[str],
                      one_result: pd.DataFrame, out_dir: Path, n_plot_cols: int = 3,
                      labels: tuple[str, str] = ("Real", "Synthetic")) -> Path:
    """Written with CLAUDE: One subplot per column comparing real and synthetic, titled with its 1D score.
    Numerical columns use the bin edges from binned_df. Saves distributions.png in out_dir."""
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
    Numerical/numerical pairs show CorrelationSimilarity, any pair with a categorical column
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
                 "numerical pairs: CorrelationSimilarity, otherwise: ContingencySimilarity",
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
 
def run_analysis(first: pd.DataFrame, second: pd.DataFrame, categ: list[str], out_dir: Path, labels: tuple[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
 
    one_result = score_one_dimensional(first, second, categ)
    one_result.to_csv(out_dir / "one_dimensional.csv", index=False, float_format="%.4f")
    plot_distribution(first, second, categ, one_result, out_dir, labels=labels)
 
    two_result = score_two_dimensional(first, second, categ, COEF)
    two_result.to_csv(out_dir / "two_dimensional.csv", index=False, float_format="%.4f")
    plot_contingency_heatmap(two_result, out_dir)
 
    print(f"Mean 1D score: {one_result['score'].mean():.3f}   "
          f"Mean 2D score: {two_result['score'].mean():.3f}")
    return one_result, two_result
 
def summarize(one_result: dict, two_result: dict) -> dict:
    return 0
 
 
#################################################################################
## Conditional checks
#################################################################################
 
def labels_of(df: pd.DataFrame, col: str) -> pd.Series:
    ## categorical labels as strings, so "CN" in a CSV and "CN" from the generator always compare equal
    return df[col].astype(str)
 
def safe_name(level: str) -> str:
    return re.sub(r"[^\w.-]", "_", level)
 
def target_proportions(spec: dict) -> pd.Series:
    p = pd.Series(spec["proportions"], dtype=float)
    p.index = p.index.astype(str)
    return p / p.sum()
 
def target_distribution(spec: dict):
    """Frozen scipy.stats distribution from a config entry. Accepted forms:
         {distribution: norm, params: {loc: 78, scale: 6}}     any scipy.stats name and its arguments
         {distribution: normal, mean: 78, std: 6}              shortcut
         {distribution: uniform, low: 60, high: 90}            shortcut
    """
    name = spec["distribution"]
    params = dict(spec.get("params") or {k: v for k, v in spec.items() if k != "distribution"})
    if name in ("normal", "gaussian"):
        return stats.norm(loc=params["mean"], scale=params["std"])
    if name == "uniform" and "low" in params:
        return stats.uniform(loc=params["low"], scale=params["high"] - params["low"])
    if not hasattr(stats, name):
        sys.exit(f"Error: unknown distribution '{name}' in conditions")
    return getattr(stats, name)(**params)
 
 
## 1. Did the shift land?
def shift_categorical(real: pd.DataFrame, synth: pd.DataFrame, col: str, spec: dict, out_dir: Path) -> dict:
    """Synthetic level shares vs the target shares.
    TV distance = share of rows that would need another label to hit the target exactly.
    Chi-square p = could a deviation this large come from drawing labels at random from the target."""
    target = target_proportions(spec)
    r = labels_of(real, col).value_counts(normalize=True)
    s_counts = labels_of(synth, col).value_counts()
    s = s_counts / s_counts.sum()
    levels = list(target.index) + sorted(set(s.index) - set(target.index))
    unknown = sorted(set(s.index) - set(target.index))
    if unknown:
        print(f"  WARNING: synthetic levels not in the target: {unknown}")
 
    table = pd.DataFrame({"real": r.reindex(levels, fill_value=0),
                          "target": target.reindex(levels, fill_value=0),
                          "synthetic": s.reindex(levels, fill_value=0),
                          "n_synthetic": s_counts.reindex(levels, fill_value=0)})
    table.index.name = "level"
    table.to_csv(out_dir / f"shift_{safe_name(col)}.csv", float_format="%.4f")
 
    tv = 0.5 * (table["synthetic"] - table["target"]).abs().sum()
    obs = s_counts.reindex(target.index, fill_value=0)
    _, p = stats.chisquare(f_obs=obs.values, f_exp=target.values * obs.sum())
    print(f"  TV distance synthetic vs target = {tv:.3f} (0 = exact); "
          f"chi-square p = {p:.3g} (small p = the mix differs from the target)")
 
    ## Written with CLAUDE: real, target and synthetic shares side by side
    x = np.arange(len(levels))
    w = 0.27
    fig, ax = plt.subplots(figsize=(max(5, 1.1 * len(levels) + 2), 3.8))
    ax.bar(x - w, table["real"], w, alpha=0.5, label="Real")
    ax.bar(x, table["target"], w, color="none", edgecolor="black", hatch="//", label="Target")
    ax.bar(x + w, table["synthetic"], w, alpha=0.5, label="Synthetic")
    ax.set_xticks(x, levels)
    ax.set_ylabel("Share of rows")
    ax.set_title(f"{col}: shift check\nTV distance to target = {tv:.3f}, chi-square p = {p:.3g}", fontsize=10)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / f"shift_{safe_name(col)}.png", dpi=150)
    plt.close(fig)
    return {"column": col, "type": "categorical", "metric": "TV distance", "value": tv, "p_value": p}
 
def shift_continuous(real: pd.DataFrame, synth: pd.DataFrame, col: str, spec: dict, out_dir: Path) -> dict:
    """Synthetic values vs the target distribution.
    One-sample KS statistic = largest gap between the synthetic ECDF and the target CDF (0 = exact).
    KS p = could a gap this large come from drawing values at random from the target."""
    dist = target_distribution(spec)
    s = synth[col].dropna()
    r = real[col].dropna()
    ks = stats.kstest(s, dist.cdf)
    print(f"  KS distance synthetic vs target = {ks.statistic:.3f} (0 = exact); "
          f"KS p = {ks.pvalue:.3g} (small p = the values differ from the target)")
    print(f"  mean / SD   real {r.mean():.3g} / {r.std():.3g}   target {dist.mean():.3g} / {dist.std():.3g}   "
          f"synthetic {s.mean():.3g} / {s.std():.3g}")
 
    pd.DataFrame({"real": r.describe(), "synthetic": s.describe()}).assign(
        target=pd.Series({"mean": dist.mean(), "std": dist.std(), "50%": dist.median(),
                          "25%": dist.ppf(0.25), "75%": dist.ppf(0.75)})
    ).to_csv(out_dir / f"shift_{safe_name(col)}.csv", float_format="%.4f")
 
    ## Written with CLAUDE: left, densities with the target pdf; right, ECDF vs target CDF (KS = biggest vertical gap)
    lo = min(r.min(), s.min(), dist.ppf(0.001))
    hi = max(r.max(), s.max(), dist.ppf(0.999))
    grid = np.linspace(lo, hi, 400)
    edges = np.linspace(lo, hi, N_BINS + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax1.hist(r, bins=edges, density=True, alpha=0.5, label="Real")
    ax1.hist(s, bins=edges, density=True, alpha=0.5, label="Synthetic")
    ax1.plot(grid, dist.pdf(grid), color="black", lw=1.5, label="Target")
    ax1.set_xlabel(col)
    ax1.set_ylabel("Density")
    ax1.legend(frameon=False)
    xs = np.sort(s.values)
    ax2.step(xs, np.arange(1, len(xs) + 1) / len(xs), where="post", color="C1", label="Synthetic ECDF")
    ax2.plot(grid, dist.cdf(grid), color="black", lw=1.5, label="Target CDF")
    ax2.set_xlabel(col)
    ax2.set_ylabel("Cumulative share")
    ax2.legend(frameon=False)
    fig.suptitle(f"{col}: shift check\nKS distance to target = {ks.statistic:.3f}, p = {ks.pvalue:.3g}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / f"shift_{safe_name(col)}.png", dpi=150)
    plt.close(fig)
    return {"column": col, "type": "numerical", "metric": "KS distance", "value": ks.statistic, "p_value": ks.pvalue}
 
def check_shift(real: pd.DataFrame, synth: pd.DataFrame, cfg: dict, out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for col in cfg["conditional_columns"]:
        print(f"\n[shift] {col}")
        spec = (cfg.get("conditions") or {}).get(col)
        if not spec:
            print("  no target distribution in the config; skipped")
            continue
        if col in cfg["categorical"]:
            rows.append(shift_categorical(real, synth, col, spec, out_dir))
        else:
            rows.append(shift_continuous(real, synth, col, spec, out_dir))
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "shift_summary.csv", index=False, float_format="%.4g")
    return summary
 
 
## 2. Real vs synthetic inside each level of the condition
def condition_groups(real: pd.DataFrame, synth: pd.DataFrame, col: str, categ: list[str]) -> tuple[pd.Series, pd.Series, list[str]]:
    """Group label per row. Categorical: the level. Numerical: quantile bins of the real data
    (N_COND_BINS of them); synthetic values outside the real range go into the end bins."""
    if col in categ:
        r, s = labels_of(real, col), labels_of(synth, col)
        return r, s, sorted(set(r) | set(s))
    edges = np.unique(np.quantile(real[col].dropna(), np.linspace(0, 1, N_COND_BINS + 1)))
    names = [f"{lo:.3g} to {hi:.3g}" for lo, hi in zip(edges[:-1], edges[1:])]
    r = pd.cut(real[col], edges, include_lowest=True, labels=names).astype(object)
    s = pd.cut(synth[col].clip(edges[0], edges[-1]), edges, include_lowest=True, labels=names).astype(object)
    return r, s, names
 
def per_class_analysis(real: pd.DataFrame, synth: pd.DataFrame, col: str, categ: list[str],
                       cond_cols: list[str], out_dir: Path, seed: int) -> pd.DataFrame:
    """For each level of `col`: split the real rows of that level into halves A and B.
      synthetic = A vs synthetic rows of that level
      baseline  = A vs B (what perfect synthetic data would score at this sample size)
    B and the synthetic rows are cut to the same size, so the two scores are comparable.
    All conditional columns are left out of the comparison: `col` defines the group, and the
    others were shifted on purpose, so they would differ from the real data by design."""
    feats = [c for c in real.columns if c not in cond_cols]
    sub_categ = [c for c in categ if c in feats]
    r_grp, s_grp, order = condition_groups(real, synth, col, categ)
    rows = []
 
    print(f"\n[per class] {col}")
    for lvl in order:
        r = real.loc[r_grp == lvl, feats]
        s = synth.loc[s_grp == lvl, feats]
        if len(r) // 2 < MIN_ROWS or len(s) < MIN_ROWS:
            print(f"  {lvl}: skipped ({len(r)} real, {len(s)} synthetic rows)")
            continue
        a, b = split_real(r, seed)
        n = min(len(b), len(s))
        b_n, s_n = b.sample(n, random_state=seed), s.sample(n, random_state=seed)
 
        one_syn = score_one_dimensional(a, s_n, sub_categ).set_index("column")
        one_base = score_one_dimensional(a, b_n, sub_categ).set_index("column")
        two_syn = score_two_dimensional(a, s_n, sub_categ, COEF)["score"].mean()
        two_base = score_two_dimensional(a, b_n, sub_categ, COEF)["score"].mean()
        for f in feats:
            rows.append({"column": col, "level": lvl, "feature": f, "metric": one_syn.loc[f, "metric"],
                         "score_synthetic": one_syn.loc[f, "score"], "score_baseline": one_base.loc[f, "score"],
                         "n_real": len(r), "n_synthetic": len(s), "n_compared": n})
        rows.append({"column": col, "level": lvl, "feature": "mean 2D", "metric": "mean 2D score",
                     "score_synthetic": two_syn, "score_baseline": two_base,
                     "n_real": len(r), "n_synthetic": len(s), "n_compared": n})
        print(f"  {lvl:>12}: mean 1D {one_syn['score'].mean():.3f} (baseline {one_base['score'].mean():.3f})   "
              f"mean 2D {two_syn:.3f} (baseline {two_base:.3f})   [{len(r)} real, {len(s)} synthetic]")
 
        if PER_CLASS_PLOTS:  ## all rows of the level, real vs synthetic
            plot_distribution(r, s, sub_categ, score_one_dimensional(r, s, sub_categ),
                              out_dir / safe_name(lvl), labels=(f"Real {lvl}", f"Synthetic {lvl}"))
 
    result = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "per_class_scores.csv", index=False, float_format="%.4f")
    if not result.empty:
        plot_per_class_scores(result, col, out_dir)
    return result
 
def plot_per_class_scores(result: pd.DataFrame, col: str, out_dir: Path) -> Path:
    """Written with CLAUDE: one panel per level; each row is a feature (last row the mean 2D score).
    Filled dot = real vs synthetic, open dot = real vs real baseline, joined by a line."""
    levels = list(pd.unique(result["level"]))
    feats = list(pd.unique(result["feature"]))
    y = np.arange(len(feats))
    lo = max(0.0, np.floor(10 * result[["score_synthetic", "score_baseline"]].min().min()) / 10 - 0.05)
 
    fig, axes = plt.subplots(1, len(levels), figsize=(2.6 * len(levels) + 2.5, 0.32 * len(feats) + 1.8),
                             sharey=True, squeeze=False)
    for ax, lvl in zip(axes[0], levels):
        g = result[result["level"] == lvl].set_index("feature").reindex(feats)
        ax.hlines(y, g["score_synthetic"], g["score_baseline"], color="grey", lw=1)
        ax.scatter(g["score_baseline"], y, facecolors="white", edgecolors="black", s=28, zorder=3,
                   label="Baseline (real vs real)")
        ax.scatter(g["score_synthetic"], y, color="C1", s=28, zorder=3, label="Real vs synthetic")
        ax.axhline(len(feats) - 1.5, color="grey", lw=0.5)  ## separates the 2D row
        ax.set_xlim(lo, 1.0)
        ax.set_title(f"{lvl}\nn = {int(g['n_compared'].iloc[0])} per side", fontsize=9)
        ax.set_xlabel("Score")
        ax.grid(axis="x", lw=0.3)
    axes[0][0].set_yticks(y, feats)
    axes[0][0].invert_yaxis()
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.suptitle(f"Per-class scores by {col}", y=0.995, fontsize=10, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fpath = out_dir / "per_class_scores.png"
    fig.savefig(fpath, dpi=150)
    plt.close(fig)
    print(f"Saved to {fpath}")
    return fpath
 
 
def conditional_analysis(real: pd.DataFrame, synth: pd.DataFrame, cfg: dict, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    check_shift(real, synth, cfg, out_dir / "shift")
    for col in cfg["conditional_columns"]:
        per_class_analysis(real, synth, col, cfg["categorical"], cfg["conditional_columns"],
                           out_dir / "per_class" / safe_name(col), cfg["seed"])
 
def main():
    cfg = load_config()
    real_df, synth_df = load_data(cfg)
    out_dir = Path(cfg["out_dir"])
 
    ## Real vs synthetic
    one_result, two_result = run_analysis(real_df, synth_df, cfg["categorical"], out_dir, labels = ("Real", "Synthetic"))
 
    ## Baseline: one half of the real data vs the other half
    if BASELINE:
        half_a, half_b = split_real(real_df, cfg["seed"])
        base_one, base_two = run_analysis(half_a, half_b, cfg["categorical"], out_dir / "baseline", labels=("Real half A", "Real half B"))
 
    ## Conditional checks: only meaningful when generation was conditional
    if cfg["conditional"] and cfg["conditional_columns"]:
        conditional_analysis(real_df, synth_df, cfg, out_dir / "conditional")
 
 
if __name__ == "__main__":
    main()