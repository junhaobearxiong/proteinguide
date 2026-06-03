from matplotlib import pyplot as plt
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import torch
from typing import Dict, List, Optional
from loguru import logger
from pdg.pmpnn_stability.utils.generate_utils import (
    compute_per_sample_metrics,
    compute_aggregate_metrics,
    get_rocklin_single_cluster_df,
    get_cond_extra_inputs,
    load_stability_model,
)
from pdg.fold_class.utils.globals import ESM_LOGIN_TOKEN
from esm.models.esm3 import ESM3
from pdg.esm_utils import format_coords_to_esm3, pairwise_hamming
from Bio import SeqIO
from pdg.pmpnn_stability.utils import BASE_DIR
from huggingface_hub import login

from matplotlib.patches import Patch
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import matplotlib.colors as mcolors
import seaborn as sns

from pdg.utils.plotting_config import (
    apply_pub_rcparams,
    figsize_from_full_width,
    save_pdf_png,
    STANDARD_HATCH_PATTERN,
    STANDARD_HATCH_PATTERN_DENSE,
    STANDARD_REFERENCE_LINE_WIDTH,
    STANDARD_BAR_EDGE_WIDTH,
    STANDARD_BAR_ALPHA,
    STANDARD_BAR_ALPHA_OVERLAY,
    STANDARD_BAR_ALPHA_SOLID,
    STANDARD_LEGEND_PATCH_ALPHA,
    STANDARD_REFERENCE_LINE_ALPHA,
    STANDARD_GRID_ALPHA,
    STANDARD_GRID_LINESTYLE,
    STANDARD_GRID_LINEWIDTH,
    STANDARD_SCATTER_MARKER_SIZE,
    STANDARD_JOINTPLOT_MARKER_SIZE,
    STANDARD_LEGEND_MARKER_SIZE,
    STANDARD_ERRORBAR_CAPSIZE,
    STANDARD_ERRORBAR_LINEWIDTH,
    STANDARD_SCATTER_MARKER_ALPHA_OVERLAY,
)

# Apply publication-quality plotting defaults
apply_pub_rcparams()

# Global configs
clusters = ["105", "146", "89", "102", "191", "107", "9", "94"]
cluster_to_name = {
    "105": "2K5N",
    "146": "5KPH",
    "89": "2JN4",
    "102": "2D1U",
    "191": "2LYQ",
    "107": "2MA4",
    "9": "1W4G",
    "94": "1URF",
}
basedir = BASE_DIR / "outputs/stability_guided_inverse_folding/release_dt0.2_plot"
figures_outdir = Path(__file__).parent / "release_dt0.2"

# clusters = ["105", "129", "146", "230", "7", "87", "89", "92"]
# cluster_to_name = {
#     "105": "2K5N",
#     "146": "5KPH",
#     "7": "1F0M",
#     "87": "6M3N",
#     "129": "1O6X",
#     "230": "2JT1",
#     "89": "2JN4",
#     "92": "6ACV",
# }


def _validate_methods_config_and_palette(
    methods_config: dict,
    palette: dict,
) -> None:
    """Fail fast if plotting config is inconsistent.

    Expects:
    - methods_config keys are internal method keys (e.g. 'guided')
    - each methods_config[method_key] has 'glob_pattern' and 'display_name'
    - palette maps method_key -> color
    - display_name values are unique
    """

    if not isinstance(methods_config, dict) or len(methods_config) == 0:
        raise ValueError(f"methods_config must be a non-empty dict; got {type(methods_config)}")
    if not isinstance(palette, dict) or len(palette) == 0:
        raise ValueError(f"palette must be a non-empty dict; got {type(palette)}")

    missing_colors = [k for k in methods_config.keys() if k not in palette]
    if len(missing_colors) > 0:
        raise ValueError(
            "palette missing colors for method keys: "
            + ", ".join(map(str, missing_colors))
        )

    display_names: list[str] = []
    for method_key, cfg in methods_config.items():
        if not isinstance(cfg, dict):
            raise TypeError(
                f"methods_config[{method_key!r}] must be a dict; got {type(cfg)}"
            )
        if "glob_pattern" not in cfg:
            raise KeyError(f"methods_config[{method_key!r}] missing 'glob_pattern'")
        if "display_name" not in cfg:
            raise KeyError(f"methods_config[{method_key!r}] missing 'display_name'")
        display_names.append(str(cfg["display_name"]))

    if len(set(display_names)) != len(display_names):
        # Fail fast: using display_name as plotted label requires uniqueness.
        raise ValueError(
            "methods_config contains duplicate display_name values: "
            + ", ".join(display_names)
        )


def _method_keys_in_order(methods_config: dict) -> list[str]:
    """Return method keys in plotting order (dict insertion order)."""
    return list(methods_config.keys())


def _display_names_in_order(methods_config: dict) -> list[str]:
    """Return display_name list aligned with _method_keys_in_order."""
    return [methods_config[k]["display_name"] for k in _method_keys_in_order(methods_config)]


def _display_palette(methods_config: dict, palette: dict) -> dict[str, str]:
    """Map display_name -> color for seaborn's `palette=`."""
    return {methods_config[k]["display_name"]: palette[k] for k in _method_keys_in_order(methods_config)}


def _select_subsample_topk(per_df, num_subsample=None, top_k=None, seed: int = 0):
    """Return the exact per-sample subset that compute_aggregate_metrics scores.

    Mirrors the selection in compute_aggregate_metrics (deterministic shuffle
    with `seed`, take first `num_subsample`, then top-`top_k` by ddg_pred) so
    that distribution plots (violins) show the same samples the barplot's
    success rate is computed on. With both None, returns per_df unchanged.
    """
    if per_df is None or len(per_df) == 0 or (num_subsample is None and top_k is None):
        return per_df
    N = len(per_df)
    rng = np.random.default_rng(seed)
    n = N if (num_subsample is None) else max(1, min(int(num_subsample), N))
    indices = np.arange(N)
    rng.shuffle(indices)
    sub = per_df.iloc[indices[:n]].copy()
    k = n if (top_k is None) else max(1, min(int(top_k), n))
    sub = sub.sort_values("ddg_pred", ascending=False).iloc[:k].copy()
    return sub


def _build_param_metrics_path(
    result_dir: Path,
    num_subsample: int | None = None,
    top_k: int | None = None,
) -> Path:
    """Build path to parameterized metrics file, or default metrics.json.
    
    Returns:
        Path to metrics.{suffix}.json if params provided, else metrics.json
    """
    if (num_subsample is not None) or (top_k is not None):
        parts = []
        if num_subsample is not None:
            parts.append(f"num_{int(num_subsample)}")
        if top_k is not None:
            parts.append(f"topk_{int(top_k)}")
        suffix = "_".join(parts)
        return result_dir / f"metrics.{suffix}.json"
    return result_dir / "metrics.json"


def _log_experiment_dir(context: str) -> None:
    """Log which experiment directory is being plotted."""
    try:
        exp_dir = basedir.resolve()
    except Exception:
        exp_dir = basedir
    logger.info(f"[{context}] Plotting experiment directory: {exp_dir}")


def load_per_sample_metrics(
    result_dir: Path,
    cluster: str,
    recompute_metrics: bool = False,
    esm_model=None,
    stability_model=None,
) -> pd.DataFrame | None:
    """Load per-sample metrics from CSV, or recompute if missing or requested.
    
    Args:
        result_dir: Directory containing per_sample_metrics.csv or sequences.fa
        cluster: Cluster identifier for loading conditional inputs
        recompute_metrics: If True, recompute metrics even if CSV exists
        esm_model: Optional ESM3 model for recomputation
        stability_model: Optional stability model for recomputation
        
    Returns:
        DataFrame with per-sample metrics, or None if data unavailable
    """
    per_csv = result_dir / "per_sample_metrics.csv"
    
    if per_csv.exists() and not recompute_metrics:
        return pd.read_csv(per_csv)
    
    # Need to recompute - requires models and cluster data
    if esm_model is None or stability_model is None:
        logger.warning(
            f"Cannot recompute metrics for {result_dir.name}: models not provided"
        )
        return None
    
    logger.info(f"Recomputing per-sample metrics for {result_dir.name}")
    single_df = get_rocklin_single_cluster_df(cluster)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cond_inputs = get_cond_extra_inputs(
        single_df,
        batch_size=100,
        device=device,
    )
    wt_coords = format_coords_to_esm3(cond_inputs["X"][0])
    
    # Load sequences
    fa_path = result_dir / "sequences.fa"
    if not fa_path.exists():
        logger.warning(f"sequences.fa not found in {result_dir}")
        return None
    
    seqs = [str(rec.seq) for rec in SeqIO.parse(fa_path, "fasta")]
    per_df = compute_per_sample_metrics(
        samples={"seqs": seqs},
        esm_model=esm_model,
        stability_model=stability_model,
        cond_inputs=cond_inputs,
        wt_coords=wt_coords,
        batch_size=100,
        output_dir=result_dir,
    )
    return per_df

def make_inverse_folding_barplot(
    *,
    methods_config: dict,
    palette: dict,
    recompute_metrics: bool = False,
    save_path=None,
    dpi: int = 300,
    width_frac: float = 0.5,
    aspect: float = 4 / 7,
    cached_csv: Optional[str] = None,
    save_csv: Optional[str] = None,
):
    """Make inverse folding success/stability bar plot.

    Args:
        methods_config: Dict of method_key -> config with 'glob_pattern' and 'display_name'.
        palette: Dict of method_key -> color.
        recompute_metrics: Whether to recompute metrics if missing.
        save_path: Optional output path; defaults to BASE_DIR/figures/inverse_folding_barplot_default_cluster.png
        dpi: Figure DPI if saving.
        cached_csv: If provided, load data from this CSV instead of collecting from experiments.
        save_csv: If provided, save the collected DataFrame to this CSV path.
    """
    _validate_methods_config_and_palette(methods_config, palette)

    if cached_csv is not None:
        logger.info(f"Loading cached data from {cached_csv}")
        df = pd.read_csv(cached_csv)
        df["Cluster"] = df["Cluster"].astype(str)
    else:
        _log_experiment_dir("inverse_folding_barplot")

        # Collect results from all experiments
        logger.info("Collecting experiment results...")
        all_results = collect_experiment_results(
            basedir, clusters, methods_config, recompute_metrics=recompute_metrics
        )

        if not all_results:
            logger.error("No results found!")
            return

        # Create DataFrame
        df = pd.DataFrame(
            all_results, columns=["Cluster", "Method", "Success", "Stability_Success"]
        )

    if save_csv is not None:
        Path(save_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_csv, index=False)
        logger.info(f"Saved data to {save_csv}")

    logger.info(f"Created DataFrame with {len(df)} rows")

    # Create and save the figure
    logger.info("Creating inverse folding success rates figure...")
    if save_path is None:
        save_path = (
            BASE_DIR / "figures" / "inverse_folding_barplot_default_cluster.png"
        )
    fig = plot_inverse_folding_success_rates(
        df=df,
        clusters=clusters,
        cluster_to_name=cluster_to_name,
        methods_config=methods_config,
        palette=palette,
        save_path=save_path,
        dpi=dpi,
        width_frac=width_frac,
        aspect=aspect,
    )

    logger.info(f"Figure saved as '{save_path}'")


def resolve_dir_metrics(
    result_dirs: list[Path],
    num_subsample: int | None = None,
    top_k: int | None = None,
    recompute_metrics: bool = False,
    esm_model=None,
    stability_model=None,
) -> tuple[Path | None, dict]:
    """Resolve the single result directory for a method and return (dir, metrics).

    Each method maps to exactly one hyperparameter setting, so exactly one
    directory should match its glob. Raises if more than one matches (a stray
    dir would otherwise be silently picked); returns (None, {}) if none. Metrics
    come from the cached metrics file, else are recomputed from
    per_sample_metrics.csv (or, last resort, from sequences.fa via ESM).
    """
    if len(result_dirs) == 0:
        return None, {}
    if len(result_dirs) > 1:
        raise ValueError(
            f"Expected exactly one directory per method, got "
            f"{[d.name for d in result_dirs]}; remove stray dirs so each method "
            f"resolves unambiguously."
        )
    result_dir = result_dirs[0]
    metrics_path = _build_param_metrics_path(result_dir, num_subsample, top_k)
    if metrics_path.exists() and not recompute_metrics:
        results = json.load(open(metrics_path))
    else:
        per_csv = result_dir / "per_sample_metrics.csv"
        if per_csv.exists():
            results = compute_aggregate_metrics(
                per_sample_df=per_csv,
                cond_inputs=None,
                num_subsample=num_subsample,
                top_k=top_k,
                seed=0,
                output_dir=result_dir,
            )
        elif esm_model is not None and stability_model is not None:
            cluster = result_dir.parent.name
            single_df = get_rocklin_single_cluster_df(cluster)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            cond_inputs = get_cond_extra_inputs(
                single_df, batch_size=100, device=device
            )
            wt_coords = format_coords_to_esm3(cond_inputs["X"][0])
            fa_path = result_dir / "sequences.fa"
            if not fa_path.exists():
                return None, {}
            seqs = [str(rec.seq) for rec in SeqIO.parse(fa_path, "fasta")]
            per_df = compute_per_sample_metrics(
                samples={"seqs": seqs},
                esm_model=esm_model,
                stability_model=stability_model,
                cond_inputs=cond_inputs,
                wt_coords=wt_coords,
                batch_size=100,
                output_dir=result_dir,
            )
            results = compute_aggregate_metrics(
                per_sample_df=per_df,
                cond_inputs=cond_inputs,
                num_subsample=num_subsample,
                top_k=top_k,
                seed=0,
                output_dir=result_dir,
            )
        else:
            logger.warning(f"Cannot load or recompute metrics for {result_dir.name}")
            return None, {}
    return result_dir, {
        "success": results.get("success", 0.0),
        "ddg_success": results.get("ddg_success", np.nan),
        "avg_ddg": results.get("avg_ddg", np.nan),
        "avg_rmsd": results.get("avg_rmsd", np.nan),
    }


def collect_experiment_results(
    base_dir, clusters, methods_config, recompute_metrics=False
):
    """
    Collect results from all experiments and clusters.

    Args:
        base_dir: Base directory to search for results
        clusters: List of cluster identifiers
        methods_config: Dictionary mapping method names to their configuration
                       Format: {'method_name': {'glob_pattern': 'pattern', 'display_name': 'name'}}

    Returns:
        List of results with format [cluster, method, success, stability_success]
    """
    all_results = []
    # Load ESM and stability for computing metrics
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if recompute_metrics:
        stability_model = load_stability_model(
            ckpt_path=BASE_DIR / "pretrained_weights" / "stability_regression.pt",
            vocab_size=21,
            device=device,
        )
        login(ESM_LOGIN_TOKEN)
        esm_model = ESM3.from_pretrained("esm3_sm_open_v1", device=device)
    else:
        stability_model = None
        esm_model = None

    for cluster in clusters:
        logger.info(f"Processing cluster {cluster}")
        cluster_dir = base_dir / cluster

        if not cluster_dir.exists():
            logger.warning(f"Cluster directory {cluster_dir} does not exist, skipping")
            continue

        # Process each method configuration
        for method_name, config in methods_config.items():
            glob_pattern = config["glob_pattern"]
            display_name = config["display_name"]

            # Find directories matching the pattern
            matching_dirs = list(cluster_dir.glob(glob_pattern))
            if matching_dirs:
                logger.info(
                    f"  Searching best success over {len(matching_dirs)} directories "
                    f"for method={display_name} (key={method_name}) in cluster={cluster}: "
                    f"{cluster_dir}"
                )
                eval_params = config.get("eval_params", {})
                best_dir, metrics = resolve_dir_metrics(
                    matching_dirs,
                    num_subsample=eval_params.get("num_subsample", None),
                    top_k=eval_params.get("top_k", None),
                    recompute_metrics=recompute_metrics,
                    esm_model=esm_model,
                    stability_model=stability_model,
                )
                if best_dir is None:
                    continue
                success = metrics["success"]
                ddg_success = metrics["ddg_success"]
                data = [cluster, display_name, success, ddg_success]
                all_results.append(data)
                logger.info(
                    f"  {display_name}: success={success:.3f}, stability_success={ddg_success:.3f}"
                )
            else:
                logger.warning(
                    f"  No directories found for {display_name} in cluster {cluster}"
                )

    return all_results


def plot_inverse_folding_success_rates(
    df,
    clusters,
    methods_config: dict,
    cluster_to_name=None,
    palette: dict | None = None,
    width_frac: float = 0.5,
    aspect: float = 4 / 7,
    save_path=None,
    dpi: int = 300,
):
    """
    Create a bar plot comparing inverse folding success rates across different methods and clusters.

    Args:
        df: DataFrame with columns ['Cluster', 'Method', 'Success', 'Stability_Success']
        clusters: List of cluster identifiers
        cluster_to_name: Dictionary mapping cluster IDs to display names
        methods_config: Dict of method_key -> {'glob_pattern': ..., 'display_name': ..., ...}
        palette: Dict of method_key -> color
        width_frac: Fraction of full width for figure (default: 1.0)
        save_path: Optional path to save the figure
        dpi: Resolution of the figure (for PNG output)

    Returns:
        matplotlib Figure object
    """
    if palette is None:
        raise ValueError("palette must be provided as a dict of method_key -> color")
    _validate_methods_config_and_palette(methods_config, palette)
    if cluster_to_name is None:
        cluster_to_name = {c: c for c in clusters}

    method_keys = _method_keys_in_order(methods_config)
    display_names = _display_names_in_order(methods_config)

    # Set style for a professional look
    sns.set_style("whitegrid")

    # Set up the plot with publication-quality sizing
    fig_w, fig_h = figsize_from_full_width(width_frac=width_frac, aspect=aspect)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # Set the width of each bar and the positions of the bar
    bar_width = 0.8
    r = np.arange(len(clusters))

    n_methods = len(method_keys)

    # Add grid for readability
    ax.grid(axis="y", linestyle=STANDARD_GRID_LINESTYLE, alpha=STANDARD_GRID_ALPHA, linewidth=STANDARD_GRID_LINEWIDTH)

    # Plot the Success bars first (with hatching)
    hatches = [STANDARD_HATCH_PATTERN_DENSE] * n_methods

    for i, (method_key, display_name) in enumerate(zip(method_keys, display_names)):
        sub_df = df.loc[df["Method"] == display_name]

        # Get x positions for this method's bars
        x_positions = (
            (r * n_methods) + (i * bar_width) - ((n_methods - 1) * bar_width / 2)
        )

        # Get stability success data
        cluster_to_stability_success = {
            c: s
            for c, s in zip(
                sub_df["Cluster"].values, sub_df["Stability_Success"].values
            )
        }
        stability_data = [cluster_to_stability_success.get(c, 0) for c in clusters]

        # Calculate standard error for stability success
        n_samples = 100
        p = np.asarray(stability_data) / 100
        std_dev = np.sqrt(p * (1 - p) / n_samples) * 100

        # Plot solid bars for stability success
        stability_bars = ax.bar(
            x_positions,
            stability_data,
            bar_width,
            color=palette[method_key],
            alpha=STANDARD_BAR_ALPHA_SOLID,
            edgecolor="white",
            linewidth=STANDARD_BAR_EDGE_WIDTH,
            yerr=std_dev,
            capsize=STANDARD_ERRORBAR_CAPSIZE,
            error_kw={"elinewidth": STANDARD_ERRORBAR_LINEWIDTH, "capthick": STANDARD_ERRORBAR_LINEWIDTH},
        )

        # Get overall success data
        cluster_to_success = {
            c: s for c, s in zip(sub_df["Cluster"].values, sub_df["Success"].values)
        }
        data_to_plot = [cluster_to_success.get(c, 0) for c in clusters]

        # Calculate standard error for overall success
        p = np.asarray(data_to_plot) / 100
        std_dev = np.sqrt(p * (1 - p) / n_samples) * 100

        # Plot hatched bars for overall success
        success_bars = ax.bar(
            x_positions,
            data_to_plot,
            bar_width,
            color=palette[method_key],
            alpha=STANDARD_BAR_ALPHA_OVERLAY,
            hatch=hatches[i % len(hatches)],
            edgecolor="white",
            linewidth=STANDARD_BAR_EDGE_WIDTH,
        )

    # Customize the plot
    ax.set_ylabel("Success (%)")
    ax.set_xticks(r * n_methods + (n_methods - 1) * bar_width / 2)
    ax.set_xticklabels([cluster_to_name[c] for c in clusters])

    # Set y-axis limits with some padding
    ax.set_ylim(0, max([df["Success"].max(), df["Stability_Success"].max()]) * 1.05)

    # Create custom legend
    handles = []
    labels = []

    # Add method entries with their respective colors
    for method_key, display_name in zip(method_keys, display_names):
        success_patch = Patch(
            facecolor=palette[method_key],
            alpha=STANDARD_LEGEND_PATCH_ALPHA,
            edgecolor="white",
            linewidth=STANDARD_BAR_EDGE_WIDTH,
        )
        handles.append(success_patch)
        labels.append(display_name)

    # Add the legend just below the x-axis labels (anchored to the axes, so the
    # gap to the x-ticks is controlled directly regardless of figure margins).
    ax.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        fancybox=True,
        shadow=False,
        ncol=len(handles),
        columnspacing=0.8,  # Reduce spacing between columns
        handletextpad=0.4,   # Reduce spacing between handle and text
        borderpad=0.3,        # Reduce padding around legend
    )

    # Adjust layout: reserve a little bottom margin for x-tick labels + legend
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.18)

    # Save the figure if a path is provided
    if save_path:
        save_pdf_png(fig, save_path, dpi_png=dpi)

    return fig


def make_figure_ddg_violinplot(
    *,
    methods_config: dict,
    palette: dict,
    recompute_metrics: bool = False,
    save_path=None,
    dpi: int = 300,
    width_frac: float = 0.5,
    aspect: float = 4 / 7,
):
    """Create a violin plot comparing predicted ddg distributions across clusters and methods.
    
    Uses the same methods_config as make_inverse_folding_barplot, finds the best directory
    for each method/cluster combination based on success rate, and plots ddg distributions
    using violin plots.
    
    Args:
        recompute_metrics: Whether to recompute per-sample metrics if missing
        save_path: Optional path to save the figure. If None, saves to BASE_DIR/figures.
        dpi: Resolution of the output figure if saved.
        width_frac: Fraction of full width in inches. Must be > 0.
        aspect: Height/width ratio. Must be > 0.
    Returns:
        matplotlib Figure object
    """
    _validate_methods_config_and_palette(methods_config, palette)
    _log_experiment_dir("ddg_violinplot")
    method_keys = _method_keys_in_order(methods_config)
    display_names = _display_names_in_order(methods_config)
    display_pal = _display_palette(methods_config, palette)

    # Load models if needed for recomputation
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if recompute_metrics:
        stability_model = load_stability_model(
            ckpt_path=BASE_DIR / "pretrained_weights" / "stability_regression.pt",
            vocab_size=21,
            device=device,
        )
        login(ESM_LOGIN_TOKEN)
        esm_model = ESM3.from_pretrained("esm3_sm_open_v1", device=device)
    else:
        stability_model = None
        esm_model = None

    # Collect per-sample ddg data
    records = []
    for cluster in clusters:
        logger.info(f"Processing cluster {cluster} for ddg violin plot")
        cluster_dir = basedir / cluster

        if not cluster_dir.exists():
            logger.warning(f"Cluster directory {cluster_dir} does not exist, skipping")
            continue

        # Process each method configuration
        for method_name, config in methods_config.items():
            glob_pattern = config["glob_pattern"]
            display_name = config["display_name"]

            # Find directories matching the pattern
            matching_dirs = list(cluster_dir.glob(glob_pattern))
            if not matching_dirs:
                logger.warning(
                    f"  No directories found for {display_name} in cluster {cluster}"
                )
                continue

            eval_params = config.get("eval_params", {})
            best_dir, metrics = resolve_dir_metrics(
                matching_dirs,
                num_subsample=eval_params.get("num_subsample", None),
                top_k=eval_params.get("top_k", None),
                recompute_metrics=recompute_metrics,
                esm_model=esm_model,
                stability_model=stability_model,
            )

            if best_dir is None:
                logger.warning(
                    f"  No valid directory found for {display_name} in cluster {cluster}"
                )
                continue

            # Load per-sample metrics
            per_df = load_per_sample_metrics(
                result_dir=best_dir,
                cluster=cluster,
                recompute_metrics=recompute_metrics,
                esm_model=esm_model,
                stability_model=stability_model,
            )

            if per_df is None:
                logger.warning(
                    f"  Could not load per-sample metrics for {display_name} in cluster {cluster}"
                )
                continue

            # Plot the SAME samples the barplot scores (apply subsample+top_k).
            per_df = _select_subsample_topk(
                per_df,
                num_subsample=eval_params.get("num_subsample", None),
                top_k=eval_params.get("top_k", None),
            )

            # Extract ddg column (handle both column name variants)
            ddg_col = per_df["ddg_pred"] if "ddg_pred" in per_df.columns else per_df["ddgs"]
            # Apply sign flip: Rocklin convention (higher = more stable) -> manuscript convention (lower = more stable)
            ddg_values = -1.0 * ddg_col.values

            # Add records for each sample
            for ddg_val in ddg_values:
                records.append(
                    {
                        "Cluster": cluster_to_name.get(cluster, cluster),
                        "Method": display_name,
                        "ddg": ddg_val,
                    }
                )

    if len(records) == 0:
        logger.error("No ddg data found to plot.")
        return None

    df = pd.DataFrame.from_records(records)

    # Set style consistent with plot_inverse_folding_success_rates
    sns.set_style("whitegrid")

    fig_w, fig_h = figsize_from_full_width(width_frac=width_frac, aspect=aspect)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # Order clusters and methods
    ordered_clusters = [cluster_to_name.get(c, c) for c in clusters]
    ordered_methods = display_names

    # Create violin plot
    # scale='width' makes all violins the same width regardless of data range
    # scale='area' (default) scales by area, which can make violins with larger ranges narrower
    # Using 'width' ensures consistent visual width, or we can use 'count' to scale by sample count
    violin_plot = sns.violinplot(
        data=df,
        x="Cluster",
        y="ddg",
        hue="Method",
        palette=display_pal,
        order=ordered_clusters,
        hue_order=ordered_methods,
        ax=ax,
        inner="quart",
        cut=0,
        scale="width",  # Makes all violins the same width regardless of data range
        inner_kws=dict(linewidth=0.7),
        linewidth=0.5,
        width=0.7,
    )

    # Remove the default legend created by seaborn
    ax.legend_.remove()

    # Add reference line at ddg=0
    ax.axhline(0.0, color="black", linestyle="--", linewidth=STANDARD_REFERENCE_LINE_WIDTH, alpha=STANDARD_REFERENCE_LINE_ALPHA)

    # Customize plot
    ax.set_ylabel(r"Predicted $\Delta \Delta G$" + " (Lower Better)")
    ax.set_xlabel("")
    ax.grid(axis="y", linestyle=STANDARD_GRID_LINESTYLE, alpha=STANDARD_GRID_ALPHA, linewidth=STANDARD_GRID_LINEWIDTH)

    # Create custom legend at bottom
    handles = []
    labels = []
    for method_key, display_name in zip(method_keys, ordered_methods):
        handles.append(
            Patch(
                facecolor=palette[method_key],
                alpha=STANDARD_LEGEND_PATCH_ALPHA,
                edgecolor="white",
                linewidth=STANDARD_BAR_EDGE_WIDTH,
            )
        )
        labels.append(display_name)

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.15),
        fancybox=True,
        shadow=False,
        ncol=len(handles),
        columnspacing=0.8,  # Reduce spacing between columns
        handletextpad=0.4,   # Reduce spacing between handle and text
        borderpad=0.3,        # Reduce padding around legend
    )

    # Adjust layout
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.2)

    # Save figure
    if save_path is None:
        save_path = BASE_DIR / "figures" / "ddg_violinplot"
    save_pdf_png(fig, save_path, dpi_png=dpi)
    logger.info(f"ddG violin plot saved as '{save_path}'")

    return fig


def make_figure_rmsd(
    *,
    methods_config: dict,
    palette: dict,
    recompute_metrics: bool = False,
    save_path=None,
    dpi: int = 300,
    width_frac: float = 1.0,
    aspect: float = 4 / 7,
):
    """Create a violin plot comparing RMSD distributions across clusters and methods.
    
    Uses the same methods_config as make_inverse_folding_barplot, finds the best directory
    for each method/cluster combination based on success rate, and plots RMSD distributions
    using violin plots.
    
    Args:
        recompute_metrics: Whether to recompute per-sample metrics if missing
        save_path: Optional path to save the figure. If None, saves to BASE_DIR/figures.
        dpi: Resolution of the output figure if saved.
        width_frac: Fraction of full width in inches. Must be > 0.
        aspect: Height/width ratio. Must be > 0.
    Returns:
        matplotlib Figure object
    """
    _validate_methods_config_and_palette(methods_config, palette)
    _log_experiment_dir("rmsd_violinplot")
    method_keys = _method_keys_in_order(methods_config)
    display_names = _display_names_in_order(methods_config)
    display_pal = _display_palette(methods_config, palette)

    # Load models if needed for recomputation
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if recompute_metrics:
        stability_model = load_stability_model(
            ckpt_path=BASE_DIR / "pretrained_weights" / "stability_regression.pt",
            vocab_size=21,
            device=device,
        )
        login(ESM_LOGIN_TOKEN)
        esm_model = ESM3.from_pretrained("esm3_sm_open_v1", device=device)
    else:
        stability_model = None
        esm_model = None

    # Collect per-sample rmsd data
    records = []
    for cluster in clusters:
        logger.info(f"Processing cluster {cluster} for rmsd violin plot")
        cluster_dir = basedir / cluster

        if not cluster_dir.exists():
            logger.warning(f"Cluster directory {cluster_dir} does not exist, skipping")
            continue

        # Process each method configuration
        for method_name, config in methods_config.items():
            glob_pattern = config["glob_pattern"]
            display_name = config["display_name"]

            # Find directories matching the pattern
            matching_dirs = list(cluster_dir.glob(glob_pattern))
            if not matching_dirs:
                logger.warning(
                    f"  No directories found for {display_name} in cluster {cluster}"
                )
                continue

            eval_params = config.get("eval_params", {})
            best_dir, metrics = resolve_dir_metrics(
                matching_dirs,
                num_subsample=eval_params.get("num_subsample", None),
                top_k=eval_params.get("top_k", None),
                recompute_metrics=recompute_metrics,
                esm_model=esm_model,
                stability_model=stability_model,
            )

            if best_dir is None:
                logger.warning(
                    f"  No valid directory found for {display_name} in cluster {cluster}"
                )
                continue

            # Load per-sample metrics
            per_df = load_per_sample_metrics(
                result_dir=best_dir,
                cluster=cluster,
                recompute_metrics=recompute_metrics,
                esm_model=esm_model,
                stability_model=stability_model,
            )

            if per_df is None:
                logger.warning(
                    f"  Could not load per-sample metrics for {display_name} in cluster {cluster}"
                )
                continue

            # Plot the SAME samples the barplot scores (apply subsample+top_k).
            per_df = _select_subsample_topk(
                per_df,
                num_subsample=eval_params.get("num_subsample", None),
                top_k=eval_params.get("top_k", None),
            )

            # Extract rmsd column (handle both column name variants)
            rmsd_col = per_df["rmsd"] if "rmsd" in per_df.columns else per_df["rmsds"]
            rmsd_values = rmsd_col.values

            # Add records for each sample
            for rmsd_val in rmsd_values:
                records.append(
                    {
                        "Cluster": cluster_to_name.get(cluster, cluster),
                        "Method": display_name,
                        "rmsd": rmsd_val,
                    }
                )

    if len(records) == 0:
        logger.error("No rmsd data found to plot.")
        return None

    df = pd.DataFrame.from_records(records)

    # Set style consistent with plot_inverse_folding_success_rates
    sns.set_style("whitegrid")

    fig_w, fig_h = figsize_from_full_width(width_frac=width_frac, aspect=aspect)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # Order clusters and methods
    ordered_clusters = [cluster_to_name.get(c, c) for c in clusters]
    ordered_methods = display_names

    # Create violin plot
    # scale='width' makes all violins the same width regardless of data range
    # scale='area' (default) scales by area, which can make violins with larger ranges narrower
    # Using 'width' ensures consistent visual width, or we can use 'count' to scale by sample count
    violin_plot = sns.violinplot(
        data=df,
        x="Cluster",
        y="rmsd",
        hue="Method",
        palette=display_pal,
        order=ordered_clusters,
        hue_order=ordered_methods,
        ax=ax,
        inner="quart",
        cut=0,
        # Compute the KDE in log space so the violin vertices live on the log axis.
        # (Drawing on a linear axis and calling set_yscale("log") afterward sent the
        # KDE skirt near rmsd=0 to ~-1e5 pt, which Illustrator rejects as "too large".)
        log_scale=True,
        scale="width",  # Makes all violins the same width regardless of data range
        inner_kws=dict(linewidth=0.7),
        linewidth=0.5,
        width=0.7,
    )

    # Remove the default legend created by seaborn
    ax.legend_.remove()

    # Add reference line at rmsd=2.0
    ax.axhline(2.0, color="black", linestyle="--", linewidth=STANDARD_REFERENCE_LINE_WIDTH, alpha=STANDARD_REFERENCE_LINE_ALPHA)

    # Customize plot
    ax.set_ylabel("Refolded RMSD (Å) (Lower Better)")
    ax.set_xlabel("")
    ax.grid(axis="y", linestyle=STANDARD_GRID_LINESTYLE, alpha=STANDARD_GRID_ALPHA, linewidth=STANDARD_GRID_LINEWIDTH)

    # Create custom legend at bottom
    handles = []
    labels = []
    for method_key, display_name in zip(method_keys, ordered_methods):
        handles.append(
            Patch(
                facecolor=palette[method_key],
                alpha=STANDARD_LEGEND_PATCH_ALPHA,
                edgecolor="white",
                linewidth=STANDARD_BAR_EDGE_WIDTH,
            )
        )
        labels.append(display_name)

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.15),
        fancybox=True,
        shadow=False,
        ncol=len(handles),
        columnspacing=0.8,  # Reduce spacing between columns
        handletextpad=0.4,   # Reduce spacing between handle and text
        borderpad=0.3,        # Reduce padding around legend
    )

    # Adjust layout
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.2)

    # Save figure
    if save_path is None:
        save_path = BASE_DIR / "figures" / "rmsd_violinplot"
    save_pdf_png(fig, save_path, dpi_png=dpi)
    logger.info(f"RMSD violin plot saved as '{save_path}'")

    return fig


# Cache file for reference diversity (persists across runs)
_REFERENCE_DIVERSITY_CACHE_FILE = BASE_DIR / "figures" / "reference_diversity_cache.json"


def _add_novelty_to_dataframe(
    per_df: pd.DataFrame,
    cluster: str,
) -> pd.DataFrame:
    """Add novelty column to an existing per-sample dataframe.
    
    Only computes novelty, does not recompute other metrics.
    
    Args:
        per_df: Existing per-sample dataframe with 'sequence' column
        cluster: Cluster identifier for getting reference sequences
        
    Returns:
        DataFrame with novelty column added
    """
    from pdg.pmpnn_stability.utils.generate_utils import (
        compute_novelty_to_reference_set,
        get_rocklin_single_cluster_df,
    )
    
    # Get reference sequences for this cluster
    reference_df = get_rocklin_single_cluster_df(cluster)
    reference_seqs = reference_df["aa_seq"].tolist()
    
    # Compute novelty for each sequence
    logger.info(f"    Computing novelty for {len(per_df)} sequences...")
    novelties = [
        compute_novelty_to_reference_set(seq, reference_seqs)
        for seq in per_df["sequence"].tolist()
    ]
    
    # Add novelty column
    per_df = per_df.copy()
    per_df["novelty"] = novelties
    
    return per_df


def _load_per_sample_df_for_dir(
    result_dir: Path,
    cluster: str,
    esm_model,
    stability_model,
    recompute_metrics: bool,
    device,
    ensure_novelty: bool = False,
) -> pd.DataFrame | None:
    """Load per-sample metrics CSV or recompute if needed.
    
    Args:
        result_dir: Directory containing results
        cluster: Cluster identifier
        esm_model: ESM3 model (optional, needed for recomputation)
        stability_model: Stability model (optional, needed for recomputation)
        recompute_metrics: Whether to recompute metrics
        device: Device to use
        ensure_novelty: If True, ensure novelty column exists (compute only novelty if missing)
    """
    per_csv = result_dir / "per_sample_metrics.csv"
    if per_csv.exists() and not recompute_metrics:
        per_df = pd.read_csv(per_csv)
        # Check if novelty column exists if needed
        if ensure_novelty and "novelty" not in per_df.columns:
            logger.info(f"    Novelty column missing, computing only novelty...")
            # Compute only novelty and add to dataframe (no models needed)
            per_df = _add_novelty_to_dataframe(per_df, cluster)
            # Save updated dataframe back to CSV
            per_df.to_csv(per_csv, index=False)
            logger.info(f"    Added novelty column and saved updated CSV")
        return per_df
    
    # Recompute if needed
    if esm_model is None or stability_model is None:
        logger.warning(f"Cannot recompute metrics for {result_dir.name}: models not provided")
        return None
    
    single_df = get_rocklin_single_cluster_df(cluster)
    cond_inputs = get_cond_extra_inputs(
        single_df, batch_size=100, device=device
    )
    wt_coords = format_coords_to_esm3(cond_inputs["X"][0])
    fa_path = result_dir / "sequences.fa"
    if not fa_path.exists():
        return None
    seqs = [str(rec.seq) for rec in SeqIO.parse(fa_path, "fasta")]
    per_df = compute_per_sample_metrics(
        samples={"seqs": seqs},
        esm_model=esm_model,
        stability_model=stability_model,
        cond_inputs=cond_inputs,
        wt_coords=wt_coords,
        batch_size=100,
        output_dir=result_dir,
        cluster_name=cluster if ensure_novelty else None,
    )
    return per_df


def _load_reference_diversity_cache() -> dict[str, float | None]:
    """Load reference diversity cache from disk."""
    if _REFERENCE_DIVERSITY_CACHE_FILE.exists():
        try:
            with open(_REFERENCE_DIVERSITY_CACHE_FILE, "r") as f:
                cache = json.load(f)
                # Convert None strings back to None
                return {k: (None if v is None else float(v)) for k, v in cache.items()}
        except Exception as e:
            logger.warning(f"Failed to load reference diversity cache: {e}")
            return {}
    return {}


def _save_reference_diversity_cache(cache: dict[str, float | None]):
    """Save reference diversity cache to disk."""
    try:
        _REFERENCE_DIVERSITY_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(_REFERENCE_DIVERSITY_CACHE_FILE, "w") as f:
            json.dump(cache, f, indent=2)
    except Exception as e:
        logger.warning(f"Failed to save reference diversity cache: {e}")


def _compute_reference_diversity(cluster: str, max_seqs: int = 500) -> float | None:
    """Compute average pairwise Hamming distance for reference set sequences.
    
    Uses file-based caching to persist across runs.
    
    Args:
        cluster: Cluster identifier
        max_seqs: Maximum number of sequences to use for diversity computation (default: 500)
                  If reference set has more sequences, randomly subsample to this number.
    """
    # Load cache from disk
    cache = _load_reference_diversity_cache()
    cache_key = f"{cluster}_max{max_seqs}"
    
    # Check cache first
    if cache_key in cache:
        logger.debug(f"Using cached reference diversity for cluster {cluster} (max_seqs={max_seqs})")
        return cache[cache_key]
    
    try:
        reference_df = get_rocklin_single_cluster_df(cluster)
        reference_seqs = reference_df["aa_seq"].tolist()
        if len(reference_seqs) < 2:
            cache[cache_key] = None
            _save_reference_diversity_cache(cache)
            return None
        
        # Subsample if needed
        if len(reference_seqs) > max_seqs:
            rng = np.random.default_rng(seed=0)
            indices = np.arange(len(reference_seqs))
            rng.shuffle(indices)
            reference_seqs = [reference_seqs[i] for i in indices[:max_seqs]]
            logger.info(f"Subsampled reference set for cluster {cluster} from {len(reference_df)} to {max_seqs} sequences")
        
        # Compute raw avg pairwise Hamming distance (not normalized by length)
        avg_pairwise_hamming = float(pairwise_hamming(reference_seqs))
        logger.info(f"Computed reference diversity for cluster {cluster}: {avg_pairwise_hamming:.2f} (using {len(reference_seqs)} sequences)")
        
        # Cache the result and save to disk
        cache[cache_key] = avg_pairwise_hamming
        _save_reference_diversity_cache(cache)
        return avg_pairwise_hamming
    except Exception as e:
        logger.warning(f"Failed to compute reference diversity for cluster {cluster}: {e}")
        cache[cache_key] = None
        _save_reference_diversity_cache(cache)
        return None


def _load_diversity_from_metrics(
    result_dir: Path,
    num_subsample: int | None = None,
    top_k: int | None = None,
    recompute_metrics: bool = False,
) -> float | None:
    """Load diversity (pairwise_hamming) from metrics.json file.
    
    Respects the same parameterized metrics file pattern as resolve_dir_metrics.
    
    Args:
        result_dir: Directory containing metrics.json
        num_subsample: Number of samples used (for parameterized metrics filename)
        top_k: Top-k used (for parameterized metrics filename)
        recompute_metrics: If True, recompute metrics even if file exists
        
    Returns:
        Diversity value (pairwise_hamming) or None if not found
    """
    result_fn = result_dir / "metrics.json"
    # Try parameterized metrics first when non-defaults requested
    if (num_subsample is not None) or (top_k is not None):
        parts = []
        if num_subsample is not None:
            parts.append(f"num_{int(num_subsample)}")
        if top_k is not None:
            parts.append(f"topk_{int(top_k)}")
        suffix = "_".join(parts)
        param_metrics_fn = result_dir / f"metrics.{suffix}.json"
    else:
        param_metrics_fn = result_fn

    if param_metrics_fn.exists() and not recompute_metrics:
        results = json.load(open(param_metrics_fn))
        diversity = results.get("pairwise_hamming")
        if diversity is not None:
            return float(diversity)
    
    return None


def make_figure_diversity(
    *,
    methods_config: dict,
    palette: dict,
    recompute_metrics: bool = False, save_path=None, dpi: int = 300
):
    """Create a bar plot showing average pairwise Hamming distance per method per protein.
    
    Creates a 4x2 subplot figure with one subplot per protein, showing diversity
    (avg pairwise Hamming distance) as bars colored by method.
    Uses the same directory selection as make_inverse_folding_barplot (best success rate).
    """
    logger.info("Starting diversity figure generation...")
    _validate_methods_config_and_palette(methods_config, palette)
    _log_experiment_dir("diversity_barplot")
    method_keys = _method_keys_in_order(methods_config)
    display_names = _display_names_in_order(methods_config)
    display_to_color = {methods_config[k]["display_name"]: palette[k] for k in method_keys}

    # Optionally load models for recomputation
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if recompute_metrics:
        logger.info("Loading models for recomputation...")
        stability_model = load_stability_model(
            ckpt_path=BASE_DIR / "pretrained_weights" / "stability_regression.pt",
            vocab_size=21,
            device=device,
        )
        login(ESM_LOGIN_TOKEN)
        esm_model = ESM3.from_pretrained("esm3_sm_open_v1", device=device)
        logger.info("Models loaded successfully")
    else:
        stability_model = None
        esm_model = None

    # Collect records across clusters/methods using best directory by success
    logger.info("Collecting diversity data across clusters and methods...")
    records = []
    reference_diversities = {}
    for cluster in clusters:
        logger.info(f"Processing cluster {cluster} ({cluster_to_name.get(cluster, cluster)})...")
        cluster_dir = basedir / cluster
        if not cluster_dir.exists():
            logger.warning(f"Cluster directory {cluster_dir} does not exist, skipping")
            continue

        # Compute reference set diversity
        ref_diversity = _compute_reference_diversity(cluster)
        if ref_diversity is not None:
            reference_diversities[cluster] = ref_diversity

        for method_name, config in methods_config.items():
            glob_pattern = config["glob_pattern"]
            display_name = config["display_name"]
            eval_params = config.get("eval_params", {})
            
            # Get best directory (same as make_inverse_folding_barplot)
            matching_dirs = list(cluster_dir.glob(glob_pattern))
            if not matching_dirs:
                logger.debug(f"  No directories found for {display_name} in cluster {cluster}")
                continue
            best_dir, _ = resolve_dir_metrics(
                matching_dirs,
                num_subsample=eval_params.get("num_subsample", None),
                top_k=eval_params.get("top_k", None),
                recompute_metrics=recompute_metrics,
                esm_model=esm_model,
                stability_model=stability_model,
            )
            if best_dir is None:
                logger.debug(f"  No best directory found for {display_name} in cluster {cluster}")
                continue
            
            logger.info(f"  Processing {display_name} (best dir: {best_dir.name})...")
            
            # Load normalized diversity from metrics.json
            num_subsample = eval_params.get("num_subsample", None)
            top_k = eval_params.get("top_k", None)
            normalized_pairwise_hamming = _load_diversity_from_metrics(
                best_dir, num_subsample=num_subsample, top_k=top_k, recompute_metrics=recompute_metrics
            )
            
            if normalized_pairwise_hamming is None:
                logger.warning(f"    Could not load diversity from metrics.json for {display_name} in cluster {cluster}")
                continue
            
            # Get sequence length from per-sample dataframe to convert normalized to raw Hamming distance
            per_df = _load_per_sample_df_for_dir(
                best_dir, cluster, esm_model, stability_model, recompute_metrics, device
            )
            if per_df is None or len(per_df) == 0:
                logger.warning(f"    Could not load per-sample metrics to get sequence length for {display_name} in cluster {cluster}")
                continue
            
            seq_len = len(per_df["sequence"].iloc[0])
            # Convert normalized (per-residue) diversity to raw Hamming distance
            avg_pairwise_hamming = normalized_pairwise_hamming * seq_len
            
            logger.info(f"    Loaded diversity from metrics.json: {normalized_pairwise_hamming:.4f} (normalized), {avg_pairwise_hamming:.2f} (raw, seq_len={seq_len})")
            
            records.append(
                {
                    "Cluster": cluster,
                    "Method": display_name,
                    "Diversity": avg_pairwise_hamming,
                }
            )

    if len(records) == 0:
        logger.error("No results found to plot diversity.")
        return None

    logger.info(f"Collected {len(records)} diversity records across {len(set(r['Cluster'] for r in records))} clusters")
    df = pd.DataFrame.from_records(records)

    # Plot
    sns.set_style("whitegrid")

    # Determine cluster order present in data
    present_clusters = [c for c in clusters if c in set(df["Cluster"])]
    n_clusters = len(present_clusters)

    ncols, nrows = 4, 2
    # Calculate figure size: original was (4.5 * 4, 4.2 * 2) = (18, 8.4)
    # Aspect ratio = 8.4 / 18 ≈ 0.467
    fig_w, fig_h = figsize_from_full_width(width_frac=1.0, aspect=(4.2 * nrows) / (4.5 * ncols))
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(fig_w, fig_h),
        sharex=True,
        sharey=True,
    )

    # Ensure consistent color mapping per method
    methods_in_order = display_names
    color_cycle = display_to_color

    # Plot each cluster in its subplot
    for idx, cluster in enumerate(present_clusters):
        row = idx // ncols
        col = idx % ncols
        ax = axes[row, col]
        
        cluster_data = df[df["Cluster"] == cluster]
        if len(cluster_data) == 0:
            continue
        
        # Prepare data for bar plot
        methods = []
        diversities = []
        colors = []
        labels = []
        
        for m in methods_in_order:
            method_data = cluster_data[cluster_data["Method"] == m]
            if len(method_data) > 0:
                methods.append(m)
                diversities.append(method_data["Diversity"].iloc[0])
                colors.append(color_cycle[m])
                labels.append(m)
        
        # Add reference set diversity if available
        ref_diversity = reference_diversities.get(cluster)
        n_methods = len(methods)
        if ref_diversity is not None:
            # Position reference bar after methods with a gap
            methods.append("Reference Set")
            diversities.append(ref_diversity)
            colors.append("gray")  # Use gray for reference set
            labels.append("Reference Set")
        
        if len(methods) > 0:
            x_pos = np.arange(len(methods))
            ax.bar(x_pos, diversities, color=colors, alpha=STANDARD_BAR_ALPHA, edgecolor="white", linewidth=STANDARD_BAR_EDGE_WIDTH)
            
            # Add dotted vertical line separating methods from reference set
            if ref_diversity is not None and n_methods > 0:
                separator_x = n_methods - 0.5
                ax.axvline(separator_x, color="black", linestyle=":", linewidth=STANDARD_REFERENCE_LINE_WIDTH, alpha=STANDARD_REFERENCE_LINE_ALPHA)
            
            ax.set_xticks(x_pos)
            ax.set_xticklabels(labels, rotation=45, ha="right")
        
        ax.set_title(cluster_to_name.get(cluster, cluster))
        ax.grid(True, linestyle=STANDARD_GRID_LINESTYLE, alpha=STANDARD_GRID_ALPHA, linewidth=STANDARD_GRID_LINEWIDTH, axis="y")

    # Turn off any unused axes
    total_axes = nrows * ncols
    for j in range(n_clusters, total_axes):
        row = j // ncols
        col = j % ncols
        axes[row, col].axis("off")

    # Global axis labels
    fig.text(
        0.5,
        0.04,
        "Method",
        ha="center",
        va="center",
    )
    fig.text(
        0.06,
        0.5,
        "Diversity",
        ha="center",
        va="center",
        rotation="vertical",
    )

    plt.tight_layout(rect=(0.08, 0.08, 0.98, 0.98))
    if save_path is None:
        save_path = BASE_DIR / "figures" / "diversity_barplot"
    save_pdf_png(fig, save_path, dpi_png=dpi)
    logger.info(f"Diversity bar plot saved as '{save_path}'")
    plt.close()
    
    return fig


def make_figure_novelty(
    *,
    methods_config: dict,
    palette: dict,
    recompute_metrics: bool = False, save_path=None, dpi: int = 300
):
    """Create a bar plot showing mean novelty (min Hamming distance to reference set) per method per protein.
    
    Creates a 4x2 subplot figure with one subplot per protein, showing novelty
    (mean min Hamming distance to reference set) as bars colored by method.
    Uses the same directory selection as make_inverse_folding_barplot (best success rate).
    """
    logger.info("Starting novelty figure generation...")
    _validate_methods_config_and_palette(methods_config, palette)
    _log_experiment_dir("novelty_barplot")
    method_keys = _method_keys_in_order(methods_config)
    display_names = _display_names_in_order(methods_config)
    display_to_color = {methods_config[k]["display_name"]: palette[k] for k in method_keys}

    # Load models only if recomputing metrics (not needed for adding novelty column to existing CSVs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if recompute_metrics:
        logger.info("Loading models for recomputation...")
        stability_model = load_stability_model(
            ckpt_path=BASE_DIR / "pretrained_weights" / "stability_regression.pt",
            vocab_size=21,
            device=device,
        )
        login(ESM_LOGIN_TOKEN)
        esm_model = ESM3.from_pretrained("esm3_sm_open_v1", device=device)
        logger.info("Models loaded successfully")
    else:
        stability_model = None
        esm_model = None

    # Collect records across clusters/methods using best directory by success
    logger.info("Collecting novelty data across clusters and methods...")
    records = []
    for cluster in clusters:
        logger.info(f"Processing cluster {cluster} ({cluster_to_name.get(cluster, cluster)})...")
        cluster_dir = basedir / cluster
        if not cluster_dir.exists():
            logger.warning(f"Cluster directory {cluster_dir} does not exist, skipping")
            continue

        for method_name, config in methods_config.items():
            glob_pattern = config["glob_pattern"]
            display_name = config["display_name"]
            eval_params = config.get("eval_params", {})
            
            # Get best directory (same as make_inverse_folding_barplot)
            matching_dirs = list(cluster_dir.glob(glob_pattern))
            if not matching_dirs:
                logger.debug(f"  No directories found for {display_name} in cluster {cluster}")
                continue
            best_dir, _ = resolve_dir_metrics(
                matching_dirs,
                num_subsample=eval_params.get("num_subsample", None),
                top_k=eval_params.get("top_k", None),
                recompute_metrics=recompute_metrics,
                esm_model=esm_model,
                stability_model=stability_model,
            )
            if best_dir is None:
                logger.debug(f"  No best directory found for {display_name} in cluster {cluster}")
                continue
            
            logger.info(f"  Processing {display_name} (best dir: {best_dir.name})...")
            
            # Load per-sample metrics for the best directory, ensuring novelty column exists
            per_df = _load_per_sample_df_for_dir(
                best_dir, cluster, esm_model, stability_model, recompute_metrics, device, ensure_novelty=True
            )
            if per_df is None or len(per_df) == 0:
                logger.warning(f"  Could not load per-sample metrics for {display_name} in cluster {cluster}")
                continue
            
            # Check if novelty column exists
            if "novelty" not in per_df.columns:
                logger.warning(f"  Novelty column missing in {best_dir.name}, skipping")
                continue
            
            # Apply subsampling and top-k if specified (same as aggregate metrics)
            num_subsample = eval_params.get("num_subsample", None)
            top_k = eval_params.get("top_k", None)
            original_len = len(per_df)
            
            if num_subsample is not None:
                rng = np.random.default_rng(0)
                n = min(int(num_subsample), len(per_df))
                indices = np.arange(len(per_df))
                rng.shuffle(indices)
                per_df = per_df.iloc[indices[:n]].copy()
                logger.debug(f"    Subsampled from {original_len} to {len(per_df)} sequences")
            
            if top_k is not None:
                k = min(int(top_k), len(per_df))
                per_df = per_df.sort_values("ddg_pred", ascending=False).iloc[:k].copy()
                logger.debug(f"    Selected top-k {k} sequences")
            
            # Compute mean novelty
            mean_novelty = float(per_df["novelty"].mean())
            logger.info(f"    Computed mean novelty: {mean_novelty:.2f} (using {len(per_df)} sequences)")
            
            records.append(
                {
                    "Cluster": cluster,
                    "Method": display_name,
                    "Novelty": mean_novelty,
                }
            )

    if len(records) == 0:
        logger.error("No results found to plot novelty.")
        return None

    logger.info(f"Collected {len(records)} novelty records across {len(set(r['Cluster'] for r in records))} clusters")
    df = pd.DataFrame.from_records(records)

    # Plot
    sns.set_style("whitegrid")

    # Determine cluster order present in data
    present_clusters = [c for c in clusters if c in set(df["Cluster"])]
    n_clusters = len(present_clusters)

    # Fixed 2x4 layout
    ncols, nrows = 4, 2
    # Calculate figure size: original was (4.5 * 4, 4.2 * 2) = (18, 8.4)
    # Aspect ratio = 8.4 / 18 ≈ 0.467
    fig_w, fig_h = figsize_from_full_width(width_frac=1.0, aspect=(4.2 * nrows) / (4.5 * ncols))
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(fig_w, fig_h),
        sharex=True,
        sharey=True,
    )

    # Ensure consistent color mapping per method
    methods_in_order = display_names
    color_cycle = display_to_color

    # Plot each cluster in its subplot
    for idx, cluster in enumerate(present_clusters):
        row = idx // ncols
        col = idx % ncols
        ax = axes[row, col]
        
        cluster_data = df[df["Cluster"] == cluster]
        if len(cluster_data) == 0:
            continue
        
        # Prepare data for bar plot
        methods = []
        novelties = []
        colors = []
        labels = []
        
        for m in methods_in_order:
            method_data = cluster_data[cluster_data["Method"] == m]
            if len(method_data) > 0:
                methods.append(m)
                novelties.append(method_data["Novelty"].iloc[0])
                colors.append(color_cycle[m])
                labels.append(m)
        
        if len(methods) > 0:
            x_pos = np.arange(len(methods))
            ax.bar(x_pos, novelties, color=colors, alpha=STANDARD_BAR_ALPHA, edgecolor="white", linewidth=STANDARD_BAR_EDGE_WIDTH)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(labels, rotation=45, ha="right")
        
        ax.set_title(cluster_to_name.get(cluster, cluster))
        ax.grid(True, linestyle=STANDARD_GRID_LINESTYLE, alpha=STANDARD_GRID_ALPHA, linewidth=STANDARD_GRID_LINEWIDTH, axis="y")

    # Turn off any unused axes
    total_axes = nrows * ncols
    for j in range(n_clusters, total_axes):
        row = j // ncols
        col = j % ncols
        axes[row, col].axis("off")

    # Global axis labels
    fig.text(
        0.5,
        0.04,
        "Method",
        ha="center",
        va="center",
    )
    fig.text(
        0.06,
        0.5,
        "Novelty",
        ha="center",
        va="center",
        rotation="vertical",
    )

    plt.tight_layout(rect=(0.08, 0.08, 0.98, 0.98))
    if save_path is None:
        save_path = BASE_DIR / "figures" / "novelty_barplot"
    save_pdf_png(fig, save_path, dpi_png=dpi)
    logger.info(f"Novelty bar plot saved as '{save_path}'")
    plt.close()
    
    return fig


def _make_set_methods_config(prefix: str, filter_budget: int) -> dict:
    """Methods config for one base-sampler set ('fm' or 'ar').

    All four methods are sampled with the SAME base sampler (the set), so the
    comparison isolates guidance/filtering/FT from the sampler. Filtered baselines
    use the wall-clock-matched budget for that set (num_subsample -> top_k=100);
    'Unguided' is the raw difficulty gauge (random 100, no filter); guided uses its 100.
    """
    return {
        # Plot/legend order: unguided, unguided-filtered, FT, guided.
        "unguided": {
            "glob_pattern": f"{prefix}-unguided-*",
            "display_name": "Unguided",
            "eval_params": {"num_subsample": 100},
        },
        "unguided_filtered": {
            "glob_pattern": f"{prefix}-unguided-*",
            "display_name": "Unguided (filtered)",
            "eval_params": {"num_subsample": filter_budget, "top_k": 100},
        },
        "ft": {
            "glob_pattern": f"{prefix}-ft-*",
            "display_name": "FT",
            "eval_params": {"num_subsample": filter_budget, "top_k": 100},
        },
        "guided": {
            "glob_pattern": f"{prefix}-guided-*",
            "display_name": "ProteinGuide",
            "eval_params": {},
        },
    }


def main():
    """Create the two-set (FM and AR) figures from a generation run.

    --experiment_name must match the --experiment_name passed to
    experiment/generate.py; figures are read from
    outputs/stability_guided_inverse_folding/<experiment_name>/ and written to
    figures/<experiment_name>/. Filtered baselines are subsampled to a
    wall-clock-matched budget measured by experiment/benchmark.py: FM 150,
    AR 300 (see the README "Timing" note).
    """
    parser = argparse.ArgumentParser(
        description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--experiment_name", default="two_set_v1",
        help="Generation run to plot; must match generate.py's --experiment_name.")
    args = parser.parse_args()

    global basedir
    basedir = BASE_DIR / "outputs/stability_guided_inverse_folding" / args.experiment_name

    palette = {
        "unguided": "teal",
        "unguided_filtered": "orange",
        "ft": "slateblue",
        "guided": "hotpink",
    }
    sets = {
        "set_fm": _make_set_methods_config("fm", filter_budget=150),
        "set_ar": _make_set_methods_config("ar", filter_budget=300),
    }

    width_frac = 0.6
    aspect = 4.5 / 7
    base_outdir = Path(__file__).parent / args.experiment_name
    for set_name, methods_config in sets.items():
        outdir = base_outdir / set_name
        outdir.mkdir(parents=True, exist_ok=True)
        logger.info(f"===== Producing figures for {set_name} -> {outdir} =====")
        make_inverse_folding_barplot(
            methods_config=methods_config, palette=palette,
            save_path=outdir / "inverse_folding_barplot.png",
        )
        make_figure_ddg_violinplot(
            methods_config=methods_config, palette=palette,
            width_frac=width_frac, aspect=aspect, save_path=outdir / "ddg_violinplot",
        )
        make_figure_rmsd(
            methods_config=methods_config, palette=palette,
            width_frac=width_frac, aspect=aspect, save_path=outdir / "rmsd_violinplot",
        )
        make_figure_diversity(
            methods_config=methods_config, palette=palette,
            save_path=outdir / "diversity_barplot",
        )
        make_figure_novelty(
            methods_config=methods_config, palette=palette,
            recompute_metrics=False, save_path=outdir / "novelty_barplot",
        )


if __name__ == "__main__":
    main()
