from dataclasses import dataclass
import numpy as np
import torch
from huggingface_hub import login
import itertools
import json
import pandas as pd
from pathlib import Path
import re
import os
import matplotlib.pyplot as plt
import seaborn as sns
from esm.models.esm3 import ESM3

from pdg.esm_utils import *
from pdg.inverse_folding.utils import *
from pdg.tadA.utils import *
from pdg.tadA.sampling.predictor import (
    get_predictor_log_prob,
    get_predictor_probs_of_sequences,
)


@dataclass
class SamplingConfig:
    # Basic sampling parameters (defaults match the paper's TadA settings:
    # Euler dt=0.002, temperature 0.5, stochasticity eta=20, exact guidance gamma=100)
    dt: float = 0.002
    num_samples: int = 10
    batch_size: int = 10
    x1_temp: float = 0.5
    stochasticity: int = 20
    constraint_type: str = "cond_inputs"
    region_to_redesign: int | None = 2
    wt_weight: float = 0.0
    guided: bool = False
    guide_temp: float = 0.01  # = 1 / gamma, gamma=100
    use_tag: bool = False

    # Output configuration
    output_dir: str | None = None
    experiment_name: str = "esm3_sampling"
    which_protein: str = "tadA"


def check_output_files(output_dir):
    """Check if output files already exist."""
    metrics_file = output_dir / "metrics.csv"
    sequences_file = output_dir / "sequences.fa"
    return metrics_file.exists() and sequences_file.exists()


def save_outputs(
    output_dir: str, sequences: list[str], metrics: dict | pd.DataFrame | None = None
):
    """Save metrics and sequences to output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save metrics
    if metrics is not None:
        if isinstance(metrics, dict):
            with open(output_dir / "metrics.json", "w") as f:
                json.dump(metrics, f)
        else:
            metrics.to_csv(output_dir / "metrics.csv", index=False)

    # Save sequences
    output_path = output_dir / "sequences.fasta"
    # Create dictionary for writing out the sequences of the complex
    seq_dict = {"A": sequences, "B": sequences}
    write_complex_fasta(seq_dict, output_path)


def run_sampling(model, data: dict, config: SamplingConfig):
    indices_to_fix = get_indices_to_fix(
        which_protein=config.which_protein, region_to_redesign=config.region_to_redesign
    )
    predictor_log_prob = get_predictor_log_prob()

    if config.guided:
        sampled_seqs = esm_if_fm_sample_homodimer(
            model=model,
            bb_coords=data["bb_coords"],
            wt_seqs=data["seqs"],
            residue_indices_to_fix=indices_to_fix,
            dt=config.dt,
            x1_temp=config.x1_temp,
            num_samples=config.num_samples,
            batch_size=config.batch_size,
            stochasticity=config.stochasticity,
            constraint_type=config.constraint_type,
            wt_weight=config.wt_weight,
            predictor_log_prob=predictor_log_prob,
            guide_temp=config.guide_temp,
            use_tag=config.use_tag,
        )
    else:
        sampled_seqs = esm_if_fm_sample_homodimer(
            model=model,
            bb_coords=data["bb_coords"],
            wt_seqs=data["seqs"],
            residue_indices_to_fix=indices_to_fix,
            dt=config.dt,
            x1_temp=config.x1_temp,
            num_samples=config.num_samples,
            batch_size=config.batch_size,
            stochasticity=config.stochasticity,
            constraint_type=config.constraint_type,
            wt_weight=config.wt_weight,
        )

    # Compute hamming distance metrics
    hamming_distance_stats = get_hamming_distance_stats(
        seqs=sampled_seqs, verbose=False, which_protein=config.which_protein
    )
    # Compute predictor log prob
    pred_probs = get_predictor_probs_of_sequences(
        seqs=sampled_seqs, model=model, predictor_log_prob=predictor_log_prob
    )
    hamming_distance_stats["pred_probs"] = pred_probs

    # Create a unique experiment name that includes hyperparameter settings
    # Convert floats to strings without decimal points for easier parsing
    dt_str = f"{config.dt:.5f}".replace(".", "p")  # e.g., 0.01 -> 0p01
    x1_temp_str = f"{config.x1_temp}".replace(".", "p")  # e.g., 0.1 -> 0p1
    wt_weight_str = str(config.wt_weight).replace(".", "p")  # e.g., 0.5 -> 0p5
    guide_temp_str = f"{config.guide_temp}".replace(".", "p")

    # Directory for a particular hyperparameter setting
    dirname = (
        f"dt_{dt_str}-x1temp_{x1_temp_str}-"
        f"eta_{config.stochasticity}-wt_{wt_weight_str}"
    )
    if config.guided:
        dirname += f"-guidetemp_{guide_temp_str}"

    output_dir = Path(config.output_dir) / config.experiment_name / dirname
    save_outputs(
        output_dir=output_dir, sequences=sampled_seqs, metrics=hamming_distance_stats
    )


def parse_hyperparams_from_dirname(dirname):
    """
    Parse hyperparameters from directory name formatted as:
    dt_0p002-x1temp_0p5-eta_5-wt_0
    """
    # Extract parameters using regex
    dt_match = re.search(r"dt_([^-]+)", dirname)
    x1temp_match = re.search(r"x1temp_([^-]+)", dirname)
    eta_match = re.search(r"eta_([^-]+)", dirname)
    wt_match = re.search(r"wt_([^-]+)", dirname)
    guidetemp_match = re.search(r"guidetemp_([^-]+)", dirname)

    # Convert to appropriate types
    dt = float(dt_match.group(1).replace("p", ".")) if dt_match else None
    x1temp = float(x1temp_match.group(1).replace("p", ".")) if x1temp_match else None
    eta = int(eta_match.group(1)) if eta_match else None
    wt_weight = float(wt_match.group(1).replace("p", ".")) if wt_match else None
    guide_temp = (
        float(guidetemp_match.group(1).replace("p", ".")) if guidetemp_match else None
    )
    return {
        "dt": dt,
        "x1_temp": x1temp,
        "stochasticity": eta,
        "wt_weight": wt_weight,
        "guide_temp": guide_temp,
    }


def get_aggregate_metrics_from_per_sequence_stats(
    metrics_df: pd.DataFrame, metrics_cols: list[str] | None = None
):
    """
    Compute aggregates (mean and std) for each metrics from the per-sequence
    statistics
    """
    if metrics_cols is None:
        metrics_cols = [c for c in metrics_df.columns if c != "seq"]
    avg_metrics = metrics_df[metrics_cols].mean().to_dict()
    std_metrics = {
        f"{col}_std": metrics_df[col].std()
        for col in metrics_cols
        if metrics_df[col].dtype in [int, float]
    }

    # Load sequences and compute additional metrics
    sequences = metrics_df["seq"].values.tolist()
    seq_metrics = {}
    pairwise_hamming_values = pairwise_hamming(sequences, mean=False)
    seq_metrics["avg_pairwise_hamming"] = np.mean(pairwise_hamming_values)
    seq_metrics["avg_pairwise_hamming_std"] = np.std(pairwise_hamming_values)
    if "pred_probs" in metrics_cols:
        seq_metrics["avg_success"] = (metrics_df["pred_probs"] > 0.5).mean()

    metrics = {**seq_metrics, **avg_metrics, **std_metrics}
    return metrics

    # # Check the fraction of times specific mutations are made
    # mutations_to_check = [
    #     "L84F",
    #     "A106V",
    #     "D108N",
    #     "H123Y",
    #     "A142N",
    #     "S146C",
    #     "D147Y",
    #     "R152P",
    #     "E155V",
    #     "I156F",
    #     "K157N",
    # ]
    # for mutation in mutations_to_check:
    #     wt_aa, pos, mt_aa = mutation[0], int(mutation[1:-1]), mutation[-1]
    #     seq_metrics[f"frac_{mutation}"] = sum(
    #         [seq[pos - 1] == mt_aa for seq in sequences]
    #     ) / len(sequences)
    #     # Fraction of times the wildtypes are changed
    #     seq_metrics[f"frac_{wt_aa}{pos}_nonwt"] = sum(
    #         [seq[pos - 1] != wt_aa for seq in sequences]
    #     ) / len(sequences)


def compute_summary_stats(experiment_dir):
    """
    Compute summary statistics for an experiment directory.

    Args:
        experiment_dir: Path to the experiment directory containing hyperparameter folders

    Returns:
        DataFrame with summary statistics
    """
    results = []

    # Walk through all directories in the experiment directory
    for root, dirs, files in os.walk(experiment_dir):
        path = Path(root)

        # Check if this directory contains metrics and sequences files
        metrics_file = path / "metrics.csv"
        sequences_file = path / "sequences.fasta"

        if metrics_file.exists() and sequences_file.exists():
            try:
                # Get directory name (last part of the path)
                dirname = path.name

                # Parse hyperparameters from directory name
                hyperparams = parse_hyperparams_from_dirname(dirname)

                # Load and compute average metrics from the CSV
                metrics_df = pd.read_csv(metrics_file)
                metrics_cols = [c for c in metrics_df.columns if c != "seq"]
                metrics = get_aggregate_metrics_from_per_sequence_stats(
                    metrics_df, metrics_cols=metrics_cols
                )

                # Combine all metrics
                result = {
                    **hyperparams,
                    **metrics,
                }

                results.append(result)

            except Exception as e:
                print(f"Error processing {path}: {e}")

    # Convert to DataFrame
    return (
        pd.DataFrame(results)
        .sort_values(by=["dt", "x1_temp", "stochasticity", "wt_weight"])
        .reset_index(drop=True)
    )


def compile_sequences_to_fasta(
    experiment_dir: str,
    output_fasta_path: str,
    hyperparams_vals_to_include: dict[str, list[float]] | None = None,
):
    """
    Compile all sequences from an experiment directory into a single FASTA file.
    The header for each sequence will be the experiment directory name followed by the sequence index.
    Sequences are extracted from the metrics.csv files.

    Args:
        experiment_dir: Path to the experiment directory containing hyperparameter folders
        output_fasta_path: Path to the output FASTA file

    Returns:
        int: Number of sequences written to the FASTA file
    """
    all_sequences = []
    all_headers = []

    # Walk through all directories in the experiment directory
    for root, dirs, files in os.walk(experiment_dir):
        path = Path(root)

        # Check if this directory contains a metrics file
        metrics_file = path / "metrics.csv"

        if metrics_file.exists():
            try:
                # Get directory name (last part of the path)
                dirname = path.name

                if hyperparams_vals_to_include is not None:
                    # Only include certain values of hyperparameters
                    hyperparams = parse_hyperparams_from_dirname(dirname)
                    include_this_dir = True
                    for k, v in hyperparams.items():
                        if (
                            k in hyperparams_vals_to_include
                            and v not in hyperparams_vals_to_include[k]
                        ):
                            include_this_dir = False
                            break
                    if not include_this_dir:
                        continue

                # Read sequences from the metrics CSV
                metrics_df = pd.read_csv(metrics_file)
                if "seq" in metrics_df.columns:
                    sequences = metrics_df["seq"].values.tolist()

                    # Create headers for each sequence
                    headers = [f"{dirname}-{idx}" for idx in range(len(sequences))]

                    # Add to our collection
                    all_sequences.extend(sequences)
                    all_headers.extend(headers)

                    print(f"Added {len(sequences)} sequences from {dirname}")
                else:
                    print(f"No 'seq' column found in {metrics_file}")

            except Exception as e:
                print(f"Error processing {path}: {e}")

    # Write all sequences to a single FASTA file
    if all_sequences:
        num_written = write_fasta(all_sequences, all_headers, output_fasta_path)
        print(f"Successfully wrote {num_written} sequences to {output_fasta_path}")
        return num_written
    else:
        print("No sequences found in the experiment directory.")
        return 0


def get_sequences_stats_from_fasta(
    fasta_path: str,
    which_protein: str,
    parse_header: bool = False,
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    """
    Compute per sequence statistics from sequences in a fasta file
    If parse_header, assume the sequence header indicates the hyperparameters used
    """
    seqs = read_fasta(fasta_path)

    seq_stats = pd.DataFrame(
        get_hamming_distance_stats(list(seqs.values()), which_protein=which_protein)
    )
    if parse_header:
        # Parse dirname to get values of hyperparameters
        hyperparams = pd.DataFrame(
            [parse_hyperparams_from_dirname(header) for header in list(seqs.keys())]
        )
        seq_stats = pd.concat([hyperparams, seq_stats], axis=1)
    if drop_duplicates:
        seq_stats = seq_stats.drop_duplicates().reset_index(drop=True)
    return seq_stats


def plot_metric_by_wt_weight(
    df, y_column="num_mt", output_path=None, title=None, figsize=(10, 6), ax=None
):
    """
    Create a scatter plot with lines where:
    - Each stochasticity level is a separate line with different color
    - x-axis is wt_weight
    - y-axis is the specified column (default: 'num_mt')

    Args:
        df: DataFrame containing the summary statistics
        y_column: Name of the column to plot on y-axis (default: 'num_mt')
        output_path: Path to save the figure (optional)
        title: Custom title for the plot (optional)
        figsize: Figure size as (width, height) tuple
        ax: Matplotlib axis to plot on (if None, a new figure and axis will be created)

    Returns:
        matplotlib Figure object and Axes object
    """
    # Check if required columns exist
    required_columns = ["stochasticity", "wt_weight", y_column]
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found in DataFrame. Available columns: {df.columns.tolist()}"
            )

    # Check for standard deviation column
    std_column = f"{y_column}_std"
    has_std = std_column in df.columns

    if y_column == "num_mt":
        ylabel = "Number of Mutations"
    elif y_column == "avg_pairwise_hamming":
        ylabel = "Avg. Pairwise Hamming Distance"
    elif y_column == "is_functional":
        ylabel = "Fraction Predicted Functional"
    else:
        ylabel = y_column

    # Set up the figure and axis if not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, dpi=120)

    # Use seaborn for nicer styling
    sns.set_style("whitegrid")

    # Get unique stochasticity values and create a color palette
    stoch_values = sorted(df["stochasticity"].unique())
    palette = sns.color_palette("viridis", len(stoch_values))

    # Create line plots for each stochasticity value
    for i, stoch in enumerate(stoch_values):
        subset = df[df["stochasticity"] == stoch].sort_values("wt_weight")

        # Plot with both lines and markers
        line = ax.plot(
            subset["wt_weight"],
            subset[y_column],
            "o-",
            color=palette[i],
            label=f"{stoch}",
            markersize=8,
            linewidth=2,
            alpha=0.8,
        )

        # Add error bars if standard deviation column exists
        if has_std:
            ax.errorbar(
                subset["wt_weight"],
                subset[y_column],
                yerr=subset[std_column],
                fmt="none",  # No line connecting points
                ecolor=palette[i],
                elinewidth=1.5,
                capsize=4,
                alpha=0.6,
            )

    # Set labels and title
    ax.set_xlabel("Wild-type Weight")
    ax.set_ylabel(ylabel)

    if title:
        ax.set_title(title)
    else:
        ax.set_title(f"{ylabel} vs. Wild-type Weight")

    # Add legend
    ax.legend(title="Stochasticity")

    # Adjust x-axis ticks to match actual wt_weight values
    ax.set_xticks(sorted(df["wt_weight"].unique()))

    # Add grid
    ax.grid(True, linestyle="--", alpha=0.7)

    # Save the figure if output path is provided
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to {output_path}")


def main():
    import time
    import warnings

    warnings.simplefilter(action="ignore", category=FutureWarning)
    start_time = time.time()

    # #### Set experiment settings ####
    which_protein = "tadA"
    experiment_name = which_protein + "-" + "dt_0p002-x1temp_0p5-eta_20"
    dt = 0.002
    num_samples = 150
    batch_size = 25
    guided = True
    if which_protein == "tadA":
        region_to_redesign = 2
    elif which_protein == "abe8":
        region_to_redesign = 1
    else:
        raise NotImplementedError
    # Define hyperparameter sweep values
    x1_temp_values = [0.5]
    stochasticity_values = [20]
    wt_weight_values = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5]
    guide_temps = [0.01]  # = 1 / gamma, paper used exact guidance with gamma=100

    # Load ESM3
    login(token=os.environ["HF_TOKEN"])
    model = ESM3.from_pretrained("esm3_sm_open_v1", device=torch.device("cuda"))

    # Load data
    data = load_data(which_protein=which_protein)

    # Define base configuration
    base_config = SamplingConfig(
        dt=dt,  # fixed
        num_samples=num_samples,  # fixed
        batch_size=batch_size,  # fixed
        x1_temp=0.5,  # will be swept
        constraint_type="cond_inputs",  # fixed
        region_to_redesign=region_to_redesign,  # fixed
        stochasticity=20,  # will be swept
        wt_weight=0.0,  # will be swept
        output_dir=base_dir_tadA / "outputs" / "round2",  # fixed
        experiment_name=experiment_name,  # fixed but will be modified with hyperparams
        which_protein=which_protein,
        guided=guided,
        guide_temp=0.01,  # will be swept
        use_tag=False,
    )

    # Create all combinations of hyperparameters to sweep
    hyperparameter_combinations = list(
        itertools.product(
            x1_temp_values, stochasticity_values, wt_weight_values, guide_temps
        )
    )

    print(
        f"Running {len(hyperparameter_combinations)} experiments with different hyperparameter combinations"
    )

    # Run experiments for each hyperparameter combination
    for x1_temp, stochasticity, wt_weight, guide_temp in hyperparameter_combinations:
        print(
            f"\nRunning experiment with x1_temp={x1_temp}, stochasticity={stochasticity}, wt_weight={wt_weight}, guide_temp={guide_temp}"
        )

        # Update config with current hyperparameters
        config = SamplingConfig(**vars(base_config))
        config.stochasticity = stochasticity
        config.wt_weight = wt_weight
        config.x1_temp = x1_temp
        config.guide_temp = guide_temp

        # Run sampling with the current configuration
        run_sampling(model=model, data=data, config=config)

    print("All experiments completed successfully!")
    end_time = time.time()
    elapsed_seconds = end_time - start_time
    elapsed_hours = elapsed_seconds / 3600
    print(
        f"Execution time: {int(elapsed_hours)}h {int((elapsed_hours % 1) * 60)}m {int(elapsed_seconds % 60)}s"
    )


if __name__ == "__main__":
    main()
