from __future__ import annotations

import argparse
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import yaml
from loguru import logger

import torch

from pdg.utils.model_utils import (
    load_esm3_pretrained,
    attach_lora_adapters,
    infer_adapter_dir_from_ckpt,
)
from pdg.fitness.constants import get_wt_seq, get_mutated_region
from pdg.fitness.utils import (
    create_esm_x1_cond,
    esm_sequence_default_sample,
    esm_sequence_fm_sample,
    load_predictor_models,
    load_predictor_models_from_run_dir,
    get_guidance_log_prob,
    get_predicted_fitness_prob,
    get_predicted_family_prob,
    get_mean_predicted_fitness_from_tokens,
    map_esm_to_default_alphabet,
    load_cif_backbone_to_atom37,
    prepare_sequence_and_fixed_positions,
)
from esm.sdk.api import ESMProtein
from pdg.fitness.metrics import (
    compute_and_cache as compute_metrics,
)


def _write_fasta(seqs: List[str], out_path: Path) -> None:
    with open(out_path, "w") as fh:
        for i, s in enumerate(seqs):
            fh.write(f">sample_{i+1}\n")
            fh.write(s + "\n")


def _prepare_run_dir(
    base_out: str,
    sampler_name: str,
    run_name: Optional[str],
    full_length_input: bool = False,
) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if run_name is not None:
        run_name = f"{ts}_{run_name}"
    else:
        run_name = ts
    if full_length_input:
        run_name = f"{run_name}_full_length"
    run_dir = Path(base_out) / sampler_name / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _resolve_lora_adapter_dir_from_run(run_dir: Path) -> Path:
    ckpt_dir = run_dir / "checkpoints"
    if not ckpt_dir.exists() or not ckpt_dir.is_dir():
        raise FileNotFoundError(
            f"Checkpoints directory not found under run_dir: {str(run_dir)}"
        )
    # Select newest non-last checkpoint
    ckpts = [
        p for p in ckpt_dir.glob("*.ckpt") if p.is_file() and p.name != "last.ckpt"
    ]
    if not ckpts:
        raise FileNotFoundError(f"No non-last checkpoint found in {str(ckpt_dir)}")
    ckpt = max(ckpts, key=lambda p: p.stat().st_mtime)
    adapter_dir = infer_adapter_dir_from_ckpt(str(ckpt))
    if adapter_dir is None:
        raise FileNotFoundError(
            f"Could not infer LoRA adapter directory from checkpoint: {str(ckpt)}"
        )
    return Path(adapter_dir)


def _resolve_latest_lora_adapter_dir_from_run(run_dir: Path) -> Path:
    """Resolve latest available LoRA adapter directory directly from a run dir.

    Preference order:
      1) <run_dir>/lora_adapters/step_* (highest step)
      2) <run_dir>/lora_adapter
      3) <run_dir>/adapters
    """
    step_root = run_dir / "lora_adapters"
    if step_root.exists() and step_root.is_dir():
        candidates = [d for d in step_root.glob("step_*") if d.is_dir()]
        if candidates:

            def step_num_from_dir(d: Path) -> int:
                try:
                    return int(d.name.split("_")[-1])
                except Exception:
                    return -1

            candidates.sort(key=step_num_from_dir)
            return candidates[-1]

    final_dir = run_dir / "lora_adapter"
    if final_dir.exists() and final_dir.is_dir():
        return final_dir

    legacy_dir = run_dir / "adapters"
    if legacy_dir.exists() and legacy_dir.is_dir():
        return legacy_dir

    raise FileNotFoundError(f"No adapter directory found under run_dir: {str(run_dir)}")


def _resolve_step_lora_adapter_dir_from_run(run_dir: Path, target_step: int) -> Path:
    """Resolve LoRA adapter directory from a run dir for a specific step number.

    Finds the step_* directory with step number closest to target_step.
    If there's a tie (e.g., target_step=100, steps=[95, 105]), prefers the higher step.

    Args:
        run_dir: Run directory containing lora_adapters/
        target_step: Target step number to find closest match for

    Returns:
        Path to the step directory closest to target_step

    Raises:
        FileNotFoundError: If no step_* directories exist under lora_adapters/
    """
    step_root = run_dir / "lora_adapters"
    if not step_root.exists() or not step_root.is_dir():
        raise FileNotFoundError(
            f"lora_adapters directory not found under run_dir: {str(run_dir)}"
        )

    candidates = [d for d in step_root.glob("step_*") if d.is_dir()]
    if not candidates:
        raise FileNotFoundError(
            f"No step_* directories found under {str(step_root)}"
        )

    def step_num_from_dir(d: Path) -> int:
        try:
            return int(d.name.split("_")[-1])
        except Exception:
            return -1

    # Find candidate with step number closest to target_step
    # On tie, prefer higher step number
    best_candidate = None
    best_distance = float("inf")
    best_step_num = -1

    for candidate in candidates:
        step_num = step_num_from_dir(candidate)
        if step_num < 0:
            continue  # Skip invalid step directories
        distance = abs(step_num - target_step)
        # Prefer closer, or if same distance, prefer higher step
        if distance < best_distance or (
            distance == best_distance and step_num > best_step_num
        ):
            best_distance = distance
            best_step_num = step_num
            best_candidate = candidate

    if best_candidate is None:
        raise FileNotFoundError(
            f"No valid step directories found under {str(step_root)}"
        )

    return best_candidate


def plot_predictor_log_probs_over_time(
    log_prob_history: Dict[float, Dict[str, torch.Tensor]],
    run_dir: Path,
    suffix: str,
    is_joint_predictor: bool,
) -> None:
    """Plot predictor log probabilities over time.

    Args:
        log_prob_history: Dict mapping t values to dicts with "aggregate", "regression", "classification" keys
        run_dir: Directory to save the figure
        suffix: Suffix for the filename
        is_joint_predictor: Whether using joint predictor (determines which subplots to show)
    """
    if not log_prob_history:
        logger.warning("No log prob history to plot")
        return

    # Prepare data for plotting
    t_values = sorted(log_prob_history.keys())

    # Determine number of subplots
    num_subplots = 1  # Always aggregate
    if is_joint_predictor:
        num_subplots += 2  # regression and classification

    fig, axes = plt.subplots(1, num_subplots, figsize=(6 * num_subplots, 6))
    if num_subplots == 1:
        axes = [axes]

    plot_idx = 0

    # Aggregate log prob subplot
    ax = axes[plot_idx]
    aggregate_data = []
    for t in t_values:
        if "aggregate" in log_prob_history[t]:
            vals = log_prob_history[t]["aggregate"].cpu().numpy()
            for val in vals:
                aggregate_data.append({"t": f"{t:.3f}", "log_prob": val})

    if aggregate_data:
        df_agg = pd.DataFrame(aggregate_data)
        sns.boxplot(data=df_agg, x="t", y="log_prob", ax=ax)
        ax.set_title("Aggregate log prob")
        ax.set_xlabel("Time t")
        ax.set_ylabel("log p(y > y* | x)")
        ax.tick_params(axis="x", rotation=45)
    plot_idx += 1

    # Regression and classification subplots if joint predictor
    if is_joint_predictor:
        # Regression prob subplot
        ax = axes[plot_idx]
        regression_data = []
        for t in t_values:
            if "regression" in log_prob_history[t]:
                vals = log_prob_history[t]["regression"].cpu().numpy()
                for val in vals:
                    regression_data.append({"t": f"{t:.3f}", "prob": val})

        if regression_data:
            df_reg = pd.DataFrame(regression_data)
            sns.boxplot(data=df_reg, x="t", y="prob", ax=ax)
            ax.set_title("Regression prob")
            ax.set_xlabel("Time t")
            ax.set_ylabel("p(y > y* | x, in-family = 1)")
            ax.tick_params(axis="x", rotation=45)
        plot_idx += 1

        # Classification prob subplot
        ax = axes[plot_idx]
        classification_data = []
        for t in t_values:
            if "classification" in log_prob_history[t]:
                vals = log_prob_history[t]["classification"].cpu().numpy()
                for val in vals:
                    classification_data.append({"t": f"{t:.3f}", "prob": val})

        if classification_data:
            df_clf = pd.DataFrame(classification_data)
            sns.boxplot(data=df_clf, x="t", y="prob", ax=ax)
            ax.set_title("Classification prob")
            ax.set_xlabel("Time t")
            ax.set_ylabel("p(in-family = 1 | x)")
            ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    fig_path = run_dir / f"predictor_log_probs{suffix}.png"
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    logger.info(f"Saved predictor log prob figure to {str(fig_path)}")


def plot_mean_fitness_over_time(
    mean_fitness_history: Dict[float, torch.Tensor],
    run_dir: Path,
    suffix: str,
) -> None:
    """Plot mean predicted fitness over time.

    Args:
        mean_fitness_history: Dict mapping t values to mean fitness tensors
        run_dir: Directory to save the figure
        suffix: Suffix for the filename
    """
    if not mean_fitness_history:
        logger.warning("No mean fitness history to plot")
        return

    # Prepare data for plotting
    t_values = sorted(mean_fitness_history.keys())
    fitness_data = []
    for t in t_values:
        vals = mean_fitness_history[t].cpu().numpy()
        for val in vals:
            fitness_data.append({"t": f"{t:.3f}", "mean_fitness": val})

    if not fitness_data:
        logger.warning("No fitness data to plot")
        return

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    df_fitness = pd.DataFrame(fitness_data)
    sns.boxplot(data=df_fitness, x="t", y="mean_fitness", ax=ax)
    ax.set_title("Mean Predicted Fitness Over Time")
    ax.set_xlabel("Time t")
    ax.set_ylabel("Mean Predicted Fitness")
    ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    fig_path = run_dir / f"mean_fitness{suffix}.png"
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    logger.info(f"Saved mean fitness figure to {str(fig_path)}")


def run_generation(cfg_path: str) -> Tuple[str, float]:
    """Run generation and return (run_dir, sampling_time_seconds).
    
    Returns:
        Tuple of (run_dir_path, sampling_time_seconds). sampling_time_seconds
        measures only the time spent on actual sequence sampling, excluding
        metrics computation.
    """
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    pl.seed_everything(cfg.get("seed", 42))
    sampler_name: str = cfg["sampler_name"]
    dataset_name: str = cfg["dataset_name"]
    base_out: str = cfg["output_dir"]
    run_name: Optional[str] = cfg.get("run_name")
    num_samples: int = int(cfg.get("num_samples", 256))
    batch_size: int = int(cfg.get("batch_size", 64))
    mask_fraction_cfg = cfg.get("mask_fraction", 0.2)
    # Support scalar or list of floats
    if isinstance(mask_fraction_cfg, list):
        mask_fractions = [float(x) for x in mask_fraction_cfg]
    else:
        mask_fractions = [float(mask_fraction_cfg)]
    sampling_cfg: Dict = cfg.get("sampling", {})
    sft_cfg: Dict = cfg.get("sft", {}) or {}
    metrics_cfg_path: str = cfg.get("metrics_config_path")
    full_length_input = bool(sampling_cfg.get("full_length_input", False))

    run_dir = _prepare_run_dir(base_out, sampler_name, run_name, full_length_input)

    # Persist resolved generation config
    resolved_gen_cfg = dict(cfg)
    resolved_gen_cfg["output_dir"] = str(base_out)
    with open(run_dir / "generation.yaml", "w") as f:
        yaml.safe_dump(resolved_gen_cfg, f)

    # Load base ESM3
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Loading base ESM3 model to {device}")
    model = load_esm3_pretrained()

    # Optional SFT via LoRA adapter
    if sampler_name == "sft":
        adapter_dir = sft_cfg.get("adapter_dir")
        run_dir_hint = sft_cfg.get("run_dir")
        adapter_mode = sft_cfg.get(
            "adapter_dir_mode", "from_ckpt"
        )  # "from_ckpt" | "latest" | "from_step"
        if run_dir_hint and not adapter_dir:
            if adapter_mode == "latest":
                resolved = _resolve_latest_lora_adapter_dir_from_run(Path(run_dir_hint))
            elif adapter_mode == "from_step":
                adapter_step = sft_cfg.get("adapter_step")
                if adapter_step is None:
                    raise ValueError(
                        "For adapter_dir_mode='from_step', sft.adapter_step must be provided"
                    )
                resolved = _resolve_step_lora_adapter_dir_from_run(
                    Path(run_dir_hint), int(adapter_step)
                )
            else:
                resolved = _resolve_lora_adapter_dir_from_run(Path(run_dir_hint))
            adapter_dir = str(resolved)
        if not adapter_dir:
            raise ValueError(
                "For sampler_name='sft', provide either sft.run_dir or sft.adapter_dir"
            )
        model = attach_lora_adapters(model, str(adapter_dir), is_trainable=False)
        model.eval()

    wt_seq = get_wt_seq(dataset_name)

    # Prepare input sequence and fixed positions based on full_length_input
    input_seq, fixed_positions, mutated_region = prepare_sequence_and_fixed_positions(
        dataset_name=dataset_name,
        full_length_input=full_length_input,
        wt_seq=wt_seq,
    )

    if full_length_input:
        logger.info(
            f"Using full-length input with fixed positions (mutated region: {mutated_region})"
        )
    else:
        logger.info(f"Using mutated-region-only input (length: {len(input_seq)})")

    x1_temp = float(sampling_cfg.get("x1_temp", 0.7))
    structure_cif_path: Optional[str] = sampling_cfg.get("structure_cif_path")
    structure_tokens = None
    if structure_cif_path:
        coords37 = load_cif_backbone_to_atom37(structure_cif_path, device=device)
        tokens_struct = model.encode(ESMProtein(coordinates=coords37))
        structure_tokens = tokens_struct.structure.to(device=device)
    _num_steps_raw = sampling_cfg.get("num_steps", None)
    num_steps = int(_num_steps_raw) if _num_steps_raw is not None else None
    if structure_cif_path is not None:
        logger.info(f"Using structure CIF file: {structure_cif_path}")
    else:
        logger.info("Using sequence-only conditioning")

    # Start timing for sampling (excludes metrics computation)
    sampling_start_time = time.time()

    for mf in mask_fractions:
        # Build conditioning for this mask fraction
        x1_cond = create_esm_x1_cond(
            wt_seq=input_seq,
            fixed_positions=fixed_positions if fixed_positions is not None else [],
            mask_fraction=mf,
            batch_size=batch_size,
        )
        # Remove BOS/EOS for guided xt inputs
        x1_cond_seq_only = x1_cond[:, 1:-1]

        # Sample sequences
        if sampler_name == "fm":
            dt = float(sampling_cfg.get("dt", 0.01))
            save_every_n_step = int(sampling_cfg.get("save_every_n_step", 5))
            return_trajectory = bool(sampling_cfg.get("return_trajectory", True))

            # Optional predictor models for fitness computation
            predictor_run_dir = sampling_cfg.get("predictor_run_dir")
            predictor_ckpts = sampling_cfg.get("predictor_ckpts")
            predictor_models = None

            if predictor_run_dir is not None or predictor_ckpts is not None:
                if predictor_run_dir is not None and predictor_ckpts is not None:
                    raise ValueError(
                        "Cannot specify both predictor_run_dir and predictor_ckpts; use only one"
                    )
                if predictor_run_dir is not None:
                    predictor_models = load_predictor_models_from_run_dir(
                        run_dir=predictor_run_dir
                    )
                else:
                    if isinstance(predictor_ckpts, str):
                        predictor_ckpts = [predictor_ckpts]
                    if (
                        not isinstance(predictor_ckpts, list)
                        or len(predictor_ckpts) == 0
                    ):
                        raise ValueError(
                            "predictor_ckpts must be a non-empty string or list"
                        )
                    predictor_models = load_predictor_models(predictor_ckpts)

            result = esm_sequence_fm_sample(
                model=model,
                x1_cond=x1_cond_seq_only,
                num_samples=num_samples,
                dt=dt,
                x1_temp=x1_temp,
                batch_size=batch_size,
                structure_tokens=structure_tokens,
                save_every_n_step=save_every_n_step,
                return_trajectory=return_trajectory,
            )

            # Handle trajectory return
            if return_trajectory and isinstance(result, dict):
                seqs = result["sequences"]
                xt_history = result[
                    "xt_history"
                ]  # Shape: [num_time_steps, num_samples, D]
                t_history = result["t_history"]

                # Compute mean fitness history
                mean_fitness_history = {}
                for i, t_val in enumerate(t_history):
                    # Extract xt_t for this time step: shape [num_samples, D]
                    xt_t = xt_history[i]

                    # Subset to mutated region if full_length_input
                    xt_to_use = xt_t
                    if full_length_input:
                        start_idx, end_idx = mutated_region
                        xt_to_use = xt_t[:, start_idx:end_idx]

                    # Convert from ESM to default alphabet
                    xt_tokens = map_esm_to_default_alphabet(xt_to_use, dataset_name)

                    # Compute mean fitness using predictor models or oracle models
                    mean_fitness = get_mean_predicted_fitness_from_tokens(
                        tokens=xt_tokens,
                        models=predictor_models,
                        batch_size=batch_size,
                        dataset_name=dataset_name,
                    )
                    mean_fitness_history[t_val] = torch.tensor(
                        mean_fitness, device=xt_tokens.device
                    )

                # Plot mean fitness history
                suffix = f"_mf_{mf:.2f}".replace(".", "_")
                if mean_fitness_history:
                    plot_mean_fitness_over_time(
                        mean_fitness_history=mean_fitness_history,
                        run_dir=run_dir,
                        suffix=suffix,
                    )
            else:
                seqs = result
        elif sampler_name == "guided":
            dt = float(sampling_cfg.get("dt", 0.01))
            stochasticity = float(sampling_cfg.get("stochasticity", 0.0))
            guide_temp = float(sampling_cfg.get("guide_temp", 1.0))
            use_tag = bool(sampling_cfg.get("use_tag", False))
            y_star = float(sampling_cfg.get("y_star", 0.0))

            # Get joint predictor schedule (replaces joint_predictor_cls_weight)
            joint_predictor_schedule = sampling_cfg.get("joint_predictor_schedule")
            save_every_n_step = int(sampling_cfg.get("save_every_n_step", 5))
            return_trajectory = bool(sampling_cfg.get("return_trajectory", True))

            # Support either predictor_run_dir or predictor_ckpts
            predictor_run_dir = sampling_cfg.get("predictor_run_dir")
            predictor_ckpts = sampling_cfg.get("predictor_ckpts")

            if predictor_run_dir is None and predictor_ckpts is None:
                raise ValueError(
                    "guided sampler requires either sampling.predictor_run_dir or sampling.predictor_ckpts"
                )

            if predictor_run_dir is not None and predictor_ckpts is not None:
                raise ValueError(
                    "Cannot specify both predictor_run_dir and predictor_ckpts; use only one"
                )

            if predictor_run_dir is not None:
                models = load_predictor_models_from_run_dir(run_dir=predictor_run_dir)
            else:
                if isinstance(predictor_ckpts, str):
                    predictor_ckpts = [predictor_ckpts]
                if not isinstance(predictor_ckpts, list) or len(predictor_ckpts) == 0:
                    raise ValueError(
                        "predictor_ckpts must be a non-empty string or list"
                    )
                models = load_predictor_models(predictor_ckpts)

            # Check if using joint predictor
            from pdg.fitness.models import JointPredictor

            is_joint_predictor = (
                isinstance(models[0], JointPredictor) if models else False
            )

            predictor_log_prob = lambda xt, t: get_guidance_log_prob(
                models=models,
                xt=xt,
                y_star=y_star,
                t=t,
                dataset_name=dataset_name,
                full_length_input=full_length_input,
                mutated_region=mutated_region,
                joint_predictor_schedule=joint_predictor_schedule,
            )

            result = esm_sequence_fm_sample(
                model=model,
                x1_cond=x1_cond_seq_only,
                num_samples=num_samples,
                dt=dt,
                x1_temp=x1_temp,
                stochasticity=stochasticity,
                predictor_log_prob=predictor_log_prob,
                guide_temp=guide_temp,
                use_tag=use_tag,
                batch_size=batch_size,
                structure_tokens=structure_tokens,
                save_every_n_step=save_every_n_step,
                return_trajectory=return_trajectory,
                verbose=True,
            )

            # Handle trajectory return
            if return_trajectory and isinstance(result, dict):
                seqs = result["sequences"]
                xt_history = result[
                    "xt_history"
                ]  # Shape: [num_time_steps, num_samples, D]
                t_history = result["t_history"]
                log_prob_xt_history = result.get(
                    "log_prob_xt_history", None
                )  # Shape: [num_time_steps, num_samples] or None

                # Compute post-hoc log probs for each saved xt
                log_prob_history = {}
                mean_fitness_history = {}
                for i, t_val in enumerate(t_history):
                    # Extract xt_t for this time step: shape [num_samples, D]
                    xt_t = xt_history[i]

                    # Subset to mutated region if full_length_input
                    xt_to_use = xt_t
                    if full_length_input:
                        start_idx, end_idx = mutated_region
                        xt_to_use = xt_t[:, start_idx:end_idx]

                    # Convert from ESM to default alphabet
                    xt_tokens = map_esm_to_default_alphabet(xt_to_use, dataset_name)

                    # Use log_prob_xt_history directly instead of recomputing
                    if log_prob_xt_history is not None:
                        aggregate_log_prob = log_prob_xt_history[
                            i
                        ]  # Shape: [num_samples]
                    else:
                        # Fallback: recompute if not available (shouldn't happen with predictor_log_prob)
                        t_tensor = torch.tensor(t_val, device=xt_tokens.device).expand(
                            xt_tokens.shape[0]
                        )
                        aggregate_log_prob = get_guidance_log_prob(
                            models=models,
                            xt=xt_tokens,
                            y_star=y_star,
                            t=t_tensor,
                            dataset_name=dataset_name,
                            full_length_input=False,  # Already subsetted
                            mutated_region=None,  # Already subsetted
                            joint_predictor_schedule=joint_predictor_schedule,
                        )

                    log_prob_history[t_val] = {"aggregate": aggregate_log_prob}

                    # Compute separate regression and classification probs if joint predictor
                    if is_joint_predictor:
                        regression_prob, mean_fitness = get_predicted_fitness_prob(
                            models=models,
                            y_star=y_star,
                            batch_size=batch_size,
                            dataset_name=dataset_name,
                            tokens=xt_tokens,
                        )
                        classification_prob = get_predicted_family_prob(
                            models=models,
                            batch_size=batch_size,
                            dataset_name=dataset_name,
                            tokens=xt_tokens,
                        )
                        log_prob_history[t_val]["regression"] = torch.tensor(
                            regression_prob, device=xt_tokens.device
                        )
                        log_prob_history[t_val]["classification"] = torch.tensor(
                            classification_prob, device=xt_tokens.device
                        )
                        mean_fitness_history[t_val] = torch.tensor(
                            mean_fitness, device=xt_tokens.device
                        )
                    else:
                        # For non-joint predictors, compute mean fitness directly
                        mean_fitness = get_mean_predicted_fitness_from_tokens(
                            tokens=xt_tokens,
                            models=models,
                            batch_size=batch_size,
                            dataset_name=dataset_name,
                        )
                        mean_fitness_history[t_val] = torch.tensor(
                            mean_fitness, device=xt_tokens.device
                        )

                # Plot log prob history
                suffix = f"_mf_{mf:.2f}".replace(".", "_")
                plot_predictor_log_probs_over_time(
                    log_prob_history=log_prob_history,
                    run_dir=run_dir,
                    suffix=suffix,
                    is_joint_predictor=is_joint_predictor,
                )

                # Plot mean fitness history
                if mean_fitness_history:
                    plot_mean_fitness_over_time(
                        mean_fitness_history=mean_fitness_history,
                        run_dir=run_dir,
                        suffix=suffix,
                    )
            else:
                seqs = result
        elif sampler_name in ["default", "sft"]:
            seqs = esm_sequence_default_sample(
                model=model,
                x1_cond=x1_cond,
                num_samples=num_samples,
                x1_temp=x1_temp,
                num_steps=num_steps,
                structure_tokens=structure_tokens,
            )
        else:
            raise ValueError(f"Unsupported sampler_name: {sampler_name}")

        # If full_length_input=True, subset sequences to mutated region before saving
        if full_length_input:
            start_idx, end_idx = mutated_region
            seqs = [seq[start_idx:end_idx] for seq in seqs]
            logger.info(
                f"Subset {len(seqs)} sequences to mutated region [{start_idx}:{end_idx}]"
            )

        # Save sequences with mask-fraction suffix
        suffix = f"_mf_{mf:.2f}".replace(".", "_")
        fasta_name = f"sequences{suffix}.fasta"
        fasta_path = run_dir / fasta_name
        _write_fasta(seqs, fasta_path)
        logger.info(f"Saved sequences to {str(fasta_path)}")

    # End timing for sampling
    sampling_time = time.time() - sampling_start_time
    logger.info(f"Sampling completed in {sampling_time:.2f}s")

    # Metrics computation (outside of timing, but for each mask fraction)
    if metrics_cfg_path:
        with open(metrics_cfg_path, "r") as f:
            base_metrics_cfg = yaml.safe_load(f)

        for mf in mask_fractions:
            suffix = f"_mf_{mf:.2f}".replace(".", "_")
            metrics_cfg = dict(base_metrics_cfg)
            metrics_cfg["sample_dir"] = str(run_dir)
            metrics_cfg.setdefault("dataset_name", dataset_name)
            metrics_cfg["fasta_suffix"] = suffix
            metrics_cfg["filename_suffix"] = suffix

            # Persist resolved metrics config in run dir for this mf (optional overwrite)
            with open(run_dir / "metrics.yaml", "w") as f:
                yaml.safe_dump(metrics_cfg, f)

            compute_metrics(metrics_cfg, str(run_dir))
            logger.info(f"Metrics computed and saved under {str(run_dir)} for mf={mf}")

    return str(run_dir), sampling_time


def main():
    parser = argparse.ArgumentParser(description="Fitness sequence generation")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to generation YAML"
    )
    args = parser.parse_args()

    run_dir, sampling_time = run_generation(cfg_path=args.config)
    logger.info(f"Generation complete. Run directory: {run_dir}, Sampling time: {sampling_time:.2f}s")


if __name__ == "__main__":
    main()
