"""
Utility functions for masking and schedules used in fitness-guided generation.

Implements mask_x1_to_xt as an absorbing masking process that never masks special tokens.
This mirrors the masking behavior used in fm_utils while adding explicit special-token
protection and a simple linear/cosine schedule interface.
"""

from __future__ import annotations
from pathlib import Path
from typing import Iterable, Optional, List, Union, Callable, Dict, Tuple

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import pandas as pd
from tqdm import tqdm
from loguru import logger

from esm.utils import generation
from esm.sdk.api import (
    ESMProtein,
    LogitsConfig,
    ESMProteinTensor,
    GenerationConfig,
)
from esm.utils.constants.esm3 import (
    SEQUENCE_MASK_TOKEN,
    SEQUENCE_BOS_TOKEN,
    SEQUENCE_EOS_TOKEN,
    SEQUENCE_PAD_TOKEN,
)
from pdg.esm_utils.globals import amino_acids, ESM3_ALPHABET_SIZE, ESM3_ALPHABET
from pdg.utils import flow_matching_sampling_with_constraints

from pdg.fitness.constants import (
    CHECKPOINTS_DIR,
    OUTPUT_DIR,
    get_default_alphabet,
    get_esm_to_default_mapping,
    get_mutated_region,
    get_wt_seq,
)
from pdg.fitness.models import (
    Conv1dPredictor,
    MLPPredictor,
    PredictorRegressor,
    JointPredictor,
)
from pdg.fitness.model_utils import mask_x1_to_xt
from pdg.inverse_folding.utils.structure import (
    load_structure,
    extract_coords_from_structure,
)
from pdg.esm_utils.inverse_folding_utils import format_coords_to_esm3

# ------------------------------
# Oracle model loading and inference
# ------------------------------


def _tokenize_with_alphabet(seqs: List[str], alphabet: str) -> torch.Tensor:
    idx = {c: i for i, c in enumerate(alphabet)}
    tokens = [torch.tensor([idx[ch] for ch in s], dtype=torch.long) for s in seqs]
    return torch.stack(tokens, dim=0)


def load_oracle_model_gfp(
    model_dir: Path = CHECKPOINTS_DIR / "gfp" / "oracle",
) -> List[nn.Module]:
    """Load GFP oracle Conv1d predictor (single model).

    Assumes a single checkpoint file cnn_oracle.ckpt and config.yaml in the directory.
    Returns a singleton list of models for a uniform interface.
    """
    ckpt_path = model_dir / "cnn_oracle.ckpt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"GFP oracle checkpoint not found at {ckpt_path}")

    # Hardcode minimal hyperparams consistent with our Conv1dBackbone
    model = Conv1dPredictor(
        n_tokens=20,
        kernel_size=5,
        input_size=256,
        dropout=0.0,
        activation="relu",
        linear=True,
    )
    state_dict = torch.load(ckpt_path, weights_only=True)["state_dict"]
    # Strip the prefix from the lightning module
    state_dict = {k.replace("predictor.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    return [model]


def load_oracle_model_creilov(
    model_dir: Path = CHECKPOINTS_DIR / "creilov" / "oracle",
) -> List[nn.Module]:
    """Load CreiLOV oracle ensemble (10 MLP predictors).

    Expects model0.pth ... model9.pth as plain state_dicts for PooledMLPBackbone.
    """
    models: List[nn.Module] = []
    for i in range(10):
        path = model_dir / f"model{i}.pth"
        if not path.exists():
            raise FileNotFoundError(f"CreiLOV oracle checkpoint not found: {path}")
        model = MLPPredictor(
            input_dim=2380,
            hidden_dim=400,
            dropout_rate=0.1,
            num_classes=20,
        )
        # Older checkpoints used 2-layer MLP with keys 'fc1.*' and 'fc2.*'.
        # Map them to the current MLPPredictor keys.
        sd = torch.load(path)
        if isinstance(sd, dict):
            remapped = {}
            for k, v in sd.items():
                if k.startswith("fc1."):
                    remapped[k.replace("fc1.", "layers.0.")] = v
                elif k.startswith("fc2."):
                    remapped[k.replace("fc2.", "output_layer.")] = v
                else:
                    # Ignore unknown keys; keep if they already match expected
                    remapped[k] = v
            sd = remapped
        model.load_state_dict(sd, strict=False)
        model.eval()
        models.append(model)
    return models


def load_oracle_model_pabp(
    model_dir: Path = OUTPUT_DIR
    / "predictors_pabp"
    / "20251118_172956_predictor_pabp_mlp_clean_mean_only",
) -> List[nn.Module]:
    """Load PABP oracle ensemble"""
    models = load_predictor_models_from_run_dir(run_dir=model_dir)
    return models


def load_oracle_model_ube4b(
    model_dir: Path = OUTPUT_DIR
    / "predictors_ube4b"
    / "20251103_123014_predictor_ube4b_mlp_clean_mean_only",
) -> List[nn.Module]:
    """Load UBE4B oracle ensemble"""
    models = load_predictor_models_from_run_dir(run_dir=model_dir)
    return models


@torch.no_grad()
def get_predicted_fitness(
    seqs: List[str],
    models: Optional[List[nn.Module]] = None,
    batch_size: int = 128,
    dataset_name: Optional[str] = None,
) -> np.ndarray:
    """Get predicted fitness for sequences.

    Args:
        seqs: List of protein sequences.
        models: Optional list of models. If None, loads oracle models for the dataset.
        batch_size: Batch size for prediction.

    Returns:
        NumPy array of predicted fitness values.
    """
    if dataset_name is None:
        raise ValueError("dataset_name must be provided")
    if models is None:
        if dataset_name.lower() == "gfp":
            models = load_oracle_model_gfp()
        elif dataset_name.lower() == "creilov":
            models = load_oracle_model_creilov()
        elif dataset_name.lower() == "aav":
            models = load_oracle_model_aav()
        elif dataset_name.lower() == "ube4b":
            models = load_oracle_model_ube4b()
        elif dataset_name.lower() == "pabp":
            models = load_oracle_model_pabp()
        else:
            raise ValueError(f"Unknown dataset_name: {dataset_name}")

    assert len(models) >= 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    alphabet = get_default_alphabet(dataset_name)
    tokens = _tokenize_with_alphabet(seqs, alphabet).to(device)
    preds_all: List[torch.Tensor] = []
    for model in models:
        model = model.to(device).eval()
        preds = []
        for i in range(0, len(tokens), batch_size):
            batch_tokens = tokens[i : i + batch_size]
            out = model(batch_tokens)
            # Handle variance types
            if isinstance(out, tuple) and len(out) == 2:
                mu, _ = out
                y = mu
            else:
                y = out
            preds.append(y.detach().cpu())
        preds = torch.cat(preds, dim=0).view(-1)
        preds_all.append(preds)
    if len(preds_all) == 1:
        return preds_all[0].numpy()
    return torch.stack(preds_all, dim=0).mean(dim=0).numpy()


def load_oracle_model_aav(
    model_dir: Path = CHECKPOINTS_DIR / "aav" / "oracle",
) -> List[nn.Module]:
    """Load AAV oracle Conv1d predictor (single model), GFP-like format.

    Expects cnn_oracle.ckpt with lightning state dict under predictor.* keys.
    """
    ckpt_path = model_dir / "cnn_oracle.ckpt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"AAV oracle checkpoint not found at {ckpt_path}")

    model = Conv1dPredictor(
        n_tokens=20,
        kernel_size=5,
        input_size=256,
        dropout=0.0,
        activation="relu",
        linear=True,
    )
    state = torch.load(ckpt_path, weights_only=True)["state_dict"]
    state = {k.replace("predictor.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return [model]


def load_predictor_models(
    ckpt_paths: List[str] | str,
    device: torch.device | None = None,
) -> List[nn.Module]:
    """
    Load predictor models trained via train_predictor.py or train_joint_predictor.py from Lightning checkpoints.

    Assumptions:
    - Checkpoints are Lightning .ckpt produced by PredictorRegressor or JointPredictor
    - Models reconstruct from saved `hyper_parameters` (specifically the saved `predictor_cfg` and module-level settings)
    - Predictor weights live under keys starting with 'predictor.' in state_dict
    - JointPredictor checkpoints are detected by presence of `loss_weight_mse` and `loss_weight_ce` in hyper_parameters

    Args:
        ckpt_paths: path or list of paths to .ckpt files (absolute paths recommended)
        device: torch.device (default: cuda if available else cpu)

    Returns:
        list of loaded PredictorRegressor or JointPredictor modules moved to device and set to eval()
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(ckpt_paths, str):
        paths = [ckpt_paths]
    else:
        paths = list(ckpt_paths)
    if not paths:
        raise ValueError("ckpt_paths must be a non-empty path or list of paths")

    models: List[nn.Module] = []
    for p in paths:
        sd_obj = torch.load(p, weights_only=False, map_location=device)
        if not isinstance(sd_obj, dict) or "state_dict" not in sd_obj:
            raise RuntimeError(
                f"Expected Lightning checkpoint with 'state_dict' at {p}"
            )
        state_dict: Dict[str, torch.Tensor] = sd_obj["state_dict"]
        hparams: Dict = sd_obj.get("hyper_parameters", {})
        # Detect JointPredictor from checkpoint hyper_parameters
        is_joint = "loss_weight_mse" in hparams and "loss_weight_ce" in hparams
        if is_joint:
            predictor = JointPredictor(**hparams)
        else:
            predictor = PredictorRegressor(**hparams)
        predictor.load_state_dict(state_dict, strict=False)
        predictor.to(device)
        predictor.eval()
        models.append(predictor)

    return models


def load_predictor_models_from_run_dir(
    run_dir: Union[str, Path],
    device: torch.device | None = None,
) -> List[nn.Module]:
    """Load predictor models from a training run directory.

    Finds checkpoints stored by train_predictor.py and loads the latest (non-last)
    checkpoint for each ensemble member. Members are sorted by their index (member_0,
    member_1, etc.).

    Args:
        run_dir: Path to the run directory containing checkpoints/ subdirectory
        device: torch.device (default: cuda if available else cpu)

    Returns:
        list of loaded PredictorRegressor modules, one per ensemble member, in order
    """
    run_path = Path(run_dir).resolve()
    checkpoints_dir = run_path / "checkpoints"

    if not checkpoints_dir.exists():
        raise FileNotFoundError(
            f"checkpoints directory not found at {str(checkpoints_dir)}"
        )

    # Find all member directories (member_0, member_1, etc.)
    member_dirs = sorted(
        [
            d
            for d in checkpoints_dir.iterdir()
            if d.is_dir() and d.name.startswith("member_")
        ],
        key=lambda x: (
            int(x.name.split("_")[1]) if x.name.split("_")[1].isdigit() else -1
        ),
    )

    if not member_dirs:
        raise FileNotFoundError(
            f"No member directories found in {str(checkpoints_dir)}"
        )

    ckpt_paths: List[str] = []
    for member_dir in member_dirs:
        # Find all .ckpt files in this member directory, excluding "last.ckpt"
        ckpt_files = [f for f in member_dir.glob("*.ckpt") if f.name != "last.ckpt"]

        if not ckpt_files:
            raise FileNotFoundError(
                f"No checkpoint files (excluding last.ckpt) found in {str(member_dir)}"
            )

        # Parse epoch and step from filenames to find the latest
        # Format: epoch={epoch}-step={step}.ckpt
        def parse_epoch_step(fname: Path) -> Tuple[int, int]:
            name = fname.stem  # e.g., "epoch=149-step=750"
            try:
                parts = name.split("-")
                epoch = int(parts[0].split("=")[1])
                step = int(parts[1].split("=")[1])
                return (epoch, step)
            except (ValueError, IndexError):
                # Fallback: use modification time if parsing fails
                return (0, int(fname.stat().st_mtime))

        latest_ckpt = max(ckpt_files, key=parse_epoch_step)
        ckpt_paths.append(str(latest_ckpt.resolve()))

    logger.info(
        f"Loading {len(ckpt_paths)} predictor models from run_dir: {str(run_path)}"
    )
    for i, path in enumerate(ckpt_paths):
        logger.debug(f"  member_{i}: {Path(path).name}")

    return load_predictor_models(ckpt_paths=ckpt_paths, device=device)


@torch.no_grad()
def get_predicted_logprob(
    seqs: List[str],
    models: List[nn.Module],
    batch_size: int,
    dataset_name: str,
    y_star: float,
    t: Optional[torch.Tensor] = None,
    joint_predictor_cls_weight: float = 1.0,
) -> np.ndarray:
    """Compute log p(y > y* | x) for sequences.

    Similar to get_guidance_log_prob but works with sequences (strings) instead of ESM tokens.
    Handles different variance prediction types: hetero_var, homo_var, mean_only.

    Args:
        seqs: List of protein sequences.
        models: List of predictor models (must be provided, no oracle loading).
        batch_size: Batch size for prediction.
        dataset_name: Dataset name ("gfp", "creilov", or "aav").
        y_star: Threshold fitness value.
        t: Optional time values for homo_var models (defaults to None for unnoised).
        joint_predictor_cls_weight: Weight for the classification component of the joint predictor.
    Returns:
        NumPy array of log probabilities.
    """
    if not models:
        raise ValueError("models list cannot be empty")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    alphabet = get_default_alphabet(dataset_name)
    tokens = _tokenize_with_alphabet(seqs, alphabet).to(device)

    for model in models:
        model.to(device)

    # Extract variance_prediction_type from first model
    # Handle both PredictorRegressor (has .predictor) and plain predictor backbones
    first_model = models[0]

    # Check if models are JointPredictor
    is_joint_predictor = isinstance(first_model, JointPredictor)

    variance_pred_type = getattr(first_model, "variance_prediction_type", None)
    # If not found on model, check underlying predictor (for PredictorRegressor)
    if variance_pred_type is None and hasattr(first_model, "predictor"):
        variance_pred_type = getattr(
            first_model.predictor, "variance_prediction_type", "mean_only"
        )
    if variance_pred_type is None:
        variance_pred_type = "mean_only"

    # Helper to extract predictor for accessing get_sigma_t
    def _get_predictor(m):
        return m.predictor if hasattr(m, "predictor") else m

    all_log_probs: List[torch.Tensor] = []

    # Process in batches
    for i in range(0, len(tokens), batch_size):
        batch_tokens = tokens[i : i + batch_size]

        # Case: JointPredictor (regression + classification)
        if is_joint_predictor:
            # Get regression and classification outputs
            if len(models) == 1:
                reg_preds, clf_logits = models[0](batch_tokens)
                # Compute p(y > y* | x, in-family = 1) using ensemble variance estimation
                # For single model, use a fixed variance (can't compute from single model)
                # In practice, JointPredictor should use ensemble
                raise ValueError(
                    "JointPredictor requires ensemble for variance estimation. "
                    "Please provide multiple models."
                )
            else:  # Ensemble
                outputs = [m(batch_tokens) for m in models]
                reg_preds_list, clf_logits_list = zip(*outputs)
                reg_preds = torch.stack(reg_preds_list)  # (M, B)
                clf_logits = torch.stack(clf_logits_list)  # (M, B)

                # Compute p(y > y* | x, in-family = 1) using ensemble variance
                mu_hat = reg_preds.mean(dim=0)  # (B,)
                s2_emp = reg_preds.var(dim=0, unbiased=False)  # (B,)
                z = (y_star - mu_hat) / torch.sqrt(s2_emp + 1e-9)
                log_p_y_above = standard_normal_logsf(z)  # (B,)

                # Compute log p(in-family = 1 | x) by averaging log probabilities
                # Use log-sum-exp trick for numerical stability: log(mean(exp(x))) = log(sum(exp(x))) - log(n)
                log_p_in_family_per_model = F.logsigmoid(clf_logits)  # (M, B)
                log_p_in_family = torch.logsumexp(
                    log_p_in_family_per_model, dim=0
                ) - math.log(
                    len(models)
                )  # (B,)

                # Combined log probability: log p(y > y*, in-family = 1 | x) = log p(y > y* | x, in-family = 1) + log p(in-family = 1 | x)
                batch_log_probs = (
                    log_p_y_above + joint_predictor_cls_weight * log_p_in_family
                )

        # Case: Heteroscedastic variance prediction
        elif variance_pred_type == "hetero_var":
            if len(models) == 1:  # Single network
                mu, log_var = models[0](batch_tokens)
                s2 = torch.exp(log_var)
                z = (y_star - mu) / torch.sqrt(s2 + 1e-9)
                batch_log_probs = standard_normal_logsf(z)
            else:  # Ensemble
                pairs = [m(batch_tokens) for m in models]
                mus, log_vars = zip(*pairs)
                mus = torch.stack(mus)
                s2s = torch.exp(torch.stack(log_vars))
                zs = (y_star - mus) / torch.sqrt(s2s + 1e-9)
                logs = standard_normal_logsf(zs)
                batch_log_probs = torch.logsumexp(logs, dim=0) - math.log(len(models))

        # Case: Homoscedastic variance prediction
        elif variance_pred_type == "homo_var":
            mus = torch.stack([m(batch_tokens) for m in models])  # (M, B)
            predictor = _get_predictor(models[0])
            if t is not None:
                # Broadcast t if needed
                if t.shape[0] == 1:
                    t_batch = t.expand(batch_tokens.shape[0])
                else:
                    t_batch = (
                        t[i : i + batch_size] if t.shape[0] >= i + batch_size else t
                    )
                sigma = predictor.get_sigma_t(t_batch)
            else:
                sigma = torch.exp(predictor.log_sigma_unnoised)
            s2 = sigma.pow(2)

            if len(models) == 1:
                z = (y_star - mus.squeeze(0)) / torch.sqrt(s2 + 1e-9)
                batch_log_probs = standard_normal_logsf(z)
            else:  # Ensemble as mixture of Gaussians with shared variance
                zs = (y_star - mus) / torch.sqrt(s2 + 1e-9)
                logs = standard_normal_logsf(zs)
                batch_log_probs = torch.logsumexp(logs, dim=0) - math.log(len(models))

        # Case: Mean-only prediction
        elif variance_pred_type == "mean_only":
            mus = torch.stack([m(batch_tokens) for m in models])
            if len(models) == 1:
                raise ValueError("Cannot compute variance for single mean-only model.")
            mu_hat = mus.mean(dim=0)
            s2_emp = mus.var(dim=0, unbiased=False)
            z = (y_star - mu_hat) / torch.sqrt(s2_emp + 1e-9)
            batch_log_probs = standard_normal_logsf(z)

        else:
            raise ValueError(f"Unknown variance_prediction_type: {variance_pred_type}")

        all_log_probs.append(batch_log_probs.detach().cpu())

    log_probs = torch.cat(all_log_probs, dim=0)
    return log_probs.numpy()


@torch.no_grad()
def get_predicted_family_prob(
    models: List[nn.Module],
    batch_size: int,
    dataset_name: str,
    seqs: Optional[List[str]] = None,
    tokens: Optional[torch.Tensor] = None,
) -> np.ndarray:
    """Compute p(in-family = 1 | x) for sequences using JointPredictor.

    Args:
        models: List of JointPredictor models (must be JointPredictor instances).
        batch_size: Batch size for prediction.
        dataset_name: Dataset name for alphabet mapping (used only if seqs provided).
        seqs: Optional list of protein sequences. Required if tokens not provided.
        tokens: Optional tensor of tokens already in default alphabet, shape (N, L).
                Required if seqs not provided. Assumes tokens are already subsetted to mutated region.

    Returns:
        NumPy array of classification probabilities (between 0 and 1).
    """
    if not models:
        raise ValueError("models list cannot be empty")

    # Check if models are JointPredictor
    first_model = models[0]
    if not isinstance(first_model, JointPredictor):
        raise ValueError(
            "get_predicted_family_prob requires JointPredictor models. "
            f"Got {type(first_model).__name__}"
        )

    if tokens is None and seqs is None:
        raise ValueError("Either seqs or tokens must be provided")
    if tokens is not None and seqs is not None:
        raise ValueError("Provide either seqs or tokens, not both")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if tokens is None:
        alphabet = get_default_alphabet(dataset_name)
        tokens = _tokenize_with_alphabet(seqs, alphabet).to(device)
    else:
        tokens = tokens.to(device)

    for model in models:
        model.to(device)

    all_probs: List[torch.Tensor] = []

    # Process in batches
    for i in range(0, len(tokens), batch_size):
        batch_tokens = tokens[i : i + batch_size]

        if len(models) == 1:
            _, clf_logits = models[0](batch_tokens)
            batch_probs = torch.sigmoid(clf_logits)
        else:  # Ensemble - average probabilities
            outputs = [m(batch_tokens) for m in models]
            _, clf_logits_list = zip(*outputs)
            clf_logits = torch.stack(clf_logits_list)  # (M, B)
            # Average probabilities across ensemble
            batch_probs = torch.sigmoid(clf_logits).mean(dim=0)

        all_probs.append(batch_probs.detach().cpu())

    probs = torch.cat(all_probs, dim=0)
    return probs.numpy()


@torch.no_grad()
def get_predicted_fitness_prob(
    models: List[nn.Module],
    y_star: float,
    batch_size: int,
    dataset_name: str,
    seqs: Optional[List[str]] = None,
    tokens: Optional[torch.Tensor] = None,
    t: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute p(y > y* | x, in-family = 1) for sequences using JointPredictor.

    Only handles joint predictor case. Returns probabilities (not log probabilities) and mean predicted fitness.

    Args:
        models: List of JointPredictor models (must be JointPredictor instances).
        y_star: Threshold fitness value.
        batch_size: Batch size for prediction.
        dataset_name: Dataset name for alphabet mapping (used only if seqs provided).
        seqs: Optional list of protein sequences. Required if tokens not provided.
        tokens: Optional tensor of tokens already in default alphabet, shape (N, L).
                Required if seqs not provided. Assumes tokens are already subsetted to mutated region.
        t: Optional time values (not used for joint predictors, but kept for interface consistency).

    Returns:
        Tuple of (NumPy array of fitness probabilities (between 0 and 1), NumPy array of mean predicted fitness values).
    """
    if not models:
        raise ValueError("models list cannot be empty")

    # Check if models are JointPredictor
    first_model = models[0]
    if not isinstance(first_model, JointPredictor):
        raise ValueError(
            "get_predicted_fitness_prob requires JointPredictor models. "
            f"Got {type(first_model).__name__}"
        )

    if tokens is None and seqs is None:
        raise ValueError("Either seqs or tokens must be provided")
    if tokens is not None and seqs is not None:
        raise ValueError("Provide either seqs or tokens, not both")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if tokens is None:
        alphabet = get_default_alphabet(dataset_name)
        tokens = _tokenize_with_alphabet(seqs, alphabet).to(device)
    else:
        tokens = tokens.to(device)

    for model in models:
        model.to(device)

    all_probs: List[torch.Tensor] = []
    all_mean_fitness: List[torch.Tensor] = []

    # Process in batches
    for i in range(0, len(tokens), batch_size):
        batch_tokens = tokens[i : i + batch_size]

        if len(models) == 1:
            raise ValueError(
                "JointPredictor requires ensemble for variance estimation. "
                "Please provide multiple models."
            )
        else:  # Ensemble
            outputs = [m(batch_tokens) for m in models]
            reg_preds_list, _ = zip(*outputs)
            reg_preds = torch.stack(reg_preds_list)  # (M, B)

            # Compute p(y > y* | x, in-family = 1) using ensemble variance
            mu_hat = reg_preds.mean(dim=0)  # (B,)
            s2_emp = reg_preds.var(dim=0, unbiased=False)  # (B,)
            z = (y_star - mu_hat) / torch.sqrt(s2_emp + 1e-9)
            batch_probs = standard_normal_sf(z)  # (B,)

        all_probs.append(batch_probs.detach().cpu())
        all_mean_fitness.append(mu_hat.detach().cpu())

    probs = torch.cat(all_probs, dim=0)
    mean_fitness = torch.cat(all_mean_fitness, dim=0)
    return probs.numpy(), mean_fitness.numpy()


@torch.no_grad()
def get_mean_predicted_fitness_from_tokens(
    tokens: torch.Tensor,
    models: Optional[List[nn.Module]],
    batch_size: int,
    dataset_name: str,
) -> np.ndarray:
    """Compute mean predicted fitness from tokens.

    Works with both JointPredictor and regular predictor models. If models is None, uses oracle models.

    Args:
        tokens: Tensor of tokens in default alphabet, shape (N, L).
        models: Optional list of predictor models. If None, loads oracle models for the dataset.
        batch_size: Batch size for prediction.
        dataset_name: Dataset name for oracle model loading.

    Returns:
        NumPy array of mean predicted fitness values.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokens = tokens.to(device)

    if models is None:
        if dataset_name.lower() == "gfp":
            models = load_oracle_model_gfp()
        elif dataset_name.lower() == "creilov":
            models = load_oracle_model_creilov()
        elif dataset_name.lower() == "aav":
            models = load_oracle_model_aav()
        elif dataset_name.lower() == "ube4b":
            models = load_oracle_model_ube4b()
        elif dataset_name.lower() == "pabp":
            models = load_oracle_model_pabp()
        else:
            raise ValueError(f"Unknown dataset_name: {dataset_name}")

    for model in models:
        model.to(device).eval()

    preds_all: List[torch.Tensor] = []
    for model in models:
        preds = []
        for i in range(0, len(tokens), batch_size):
            batch_tokens = tokens[i : i + batch_size]
            out = model(batch_tokens)
            # Handle variance types
            if isinstance(out, tuple) and len(out) == 2:
                mu, _ = out
                y = mu
            else:
                y = out
            preds.append(y.detach().cpu())
        preds = torch.cat(preds, dim=0).view(-1)
        preds_all.append(preds)

    if len(preds_all) == 1:
        return preds_all[0].numpy()
    return torch.stack(preds_all, dim=0).mean(dim=0).numpy()


# ------------------------------
# Guidance Utilities
# ------------------------------


def standard_normal_logsf(x: torch.Tensor) -> torch.Tensor:
    """
    Computes log(1 - CDF(x)) for a standard normal distribution in a numerically stable way.
    log(1 - Phi(z)) = log(0.5 * erfc(z / sqrt(2)))
    """
    return torch.log(0.5 * torch.erfc(x / math.sqrt(2.0)) + 1e-9)


def standard_normal_sf(x: torch.Tensor) -> torch.Tensor:
    """
    Computes 1 - CDF(x) for a standard normal distribution (survival function).
    P(Z > z) = 0.5 * erfc(z / sqrt(2))
    """
    return 0.5 * torch.erfc(x / math.sqrt(2.0))


def map_esm_to_default_alphabet(xt: torch.Tensor, dataset_name: str) -> torch.Tensor:
    """
    Map ESM3 tokens to the dataset's default alphabet.

    - If xt is 2D: assumed integer token ids of shape (B, L). Returns integer ids in default alphabet.
    - If xt is 3D: assumed one-hot or probabilities of shape (B, L, V_esm). Returns (B, L, V_default)
      via a linear mapping so gradients w.r.t. xt are preserved.
    """
    mapping = get_esm_to_default_mapping(dataset_name)
    # Default alphabet size and fallback index ('X' → mask)
    default_alphabet = get_default_alphabet(dataset_name)
    V_default = len(default_alphabet)
    try:
        fallback_idx = default_alphabet.index("X")
    except ValueError:
        fallback_idx = V_default - 1

    if xt.dim() == 2:
        # Integer token mapping: build full-size map over ESM vocab for safety
        V_esm = ESM3_ALPHABET_SIZE
        map_tensor = torch.full(
            (V_esm,), fallback_idx, dtype=torch.long, device=xt.device
        )
        for esm_idx, def_idx in mapping.items():
            if 0 <= esm_idx < V_esm:
                map_tensor[esm_idx] = int(def_idx)
        return map_tensor[xt.to(torch.long)]

    if xt.dim() == 3:
        # One-hot/probabilities mapping: linear map to preserve gradients
        # xt: (B, L, V_esm)  ->  M: (V_esm, V_default)  ->  (B, L, V_default)
        V_esm = xt.shape[-1]
        M = xt.new_zeros((max(V_esm, ESM3_ALPHABET_SIZE), V_default))
        # Initialize each row to fallback one-hot
        M[:, fallback_idx] = 1.0
        for esm_idx, def_idx in mapping.items():
            if 0 <= esm_idx < M.shape[0]:
                M[esm_idx, :] = 0.0
                M[esm_idx, int(def_idx)] = 1.0
        M_use = M[:V_esm, :]
        return torch.matmul(xt, M_use)

    raise ValueError(f"xt must be 2D or 3D, got shape {tuple(xt.shape)}")


def _get_joint_predictor_weight_from_schedule(t: float, schedule: List[Dict]) -> float:
    """Get weight from schedule based on time t.

    Args:
        t: Current time value (0.0 to 1.0)
        schedule: List of dicts with keys "t_min", "t_max", "weight"

    Returns:
        Weight value for the interval containing t
    """
    for interval in schedule:
        t_min = float(interval["t_min"])
        t_max = float(interval["t_max"])
        if t_min <= t < t_max or (t == 1.0 and t_max == 1.0 and t_min <= t):
            return float(interval["weight"])
    raise ValueError(f"Time {t} not found in any schedule interval")


def get_guidance_log_prob(
    models: List[nn.Module],
    xt: torch.Tensor,
    y_star: float,
    t: Optional[torch.Tensor] = None,
    dataset_name: str = "creilov",
    full_length_input: bool = False,
    mutated_region: Optional[Tuple[int, int]] = None,
    joint_predictor_schedule: Optional[Dict[str, List[Dict]]] = None,
) -> torch.Tensor:
    """
    Computes log p(y > y* | xt) for guidance.
    Handles three cases based on model's variance_prediction_type:
    1. "hetero_var": Single network predicting mean & variance (Gaussian NLL)
    2. "mean_only": Ensemble of M networks, mean-only (MSE)
    3. "hetero_var" ensemble: Ensemble of M networks, mean & variance (Gaussian NLL)
    4. "homo_var": Single or ensemble with shared learned variance.

    Args:
        models: List of predictor models.
        xt: ESM tokens of shape (B, L) (without BOS/EOS).
        y_star: Threshold fitness value.
        t: Optional time values for homo_var models.
        dataset_name: Dataset name for alphabet mapping.
        full_length_input: If True, xt is full-length and needs subsetting to mutated region.
        mutated_region: Tuple (start_idx, end_idx) of mutated region. If None and dataset_name
                       is provided, will be inferred from dataset_name.
        joint_predictor_schedule: Optional dict with "regression" and "classification" keys,
                                  each containing a list of intervals with "t_min", "t_max", "weight".
                                  If None, defaults to weight 1.0 for both components.
    """
    if not models:
        raise ValueError("models list cannot be empty")

    # Get mutated region if needed
    if full_length_input:
        if mutated_region is None:
            mutated_region_list = get_mutated_region(dataset_name)
            if mutated_region_list is None:
                raise ValueError(
                    f"Cannot determine mutated region for dataset '{dataset_name}'. "
                    f"Please provide mutated_region explicitly."
                )
            if (
                not isinstance(mutated_region_list, (list, tuple))
                or len(mutated_region_list) != 2
            ):
                raise ValueError(
                    f"get_mutated_region('{dataset_name}') returned invalid format: {mutated_region_list}"
                )
            mutated_region = (mutated_region_list[0], mutated_region_list[1])

        start_idx, end_idx = mutated_region
        # Subset xt to mutated region before mapping to default alphabet
        xt = xt[:, start_idx:end_idx]

    # Map to the default alphabet
    xt = map_esm_to_default_alphabet(xt, dataset_name)
    device = xt.device
    for model in models:
        model.to(device)

    # Check if models are JointPredictor
    is_joint_predictor = isinstance(models[0], JointPredictor)

    variance_pred_type = getattr(models[0], "variance_prediction_type", "mean_only")

    # Case: JointPredictor (regression + classification)
    if is_joint_predictor:
        if len(models) == 1:
            reg_preds, clf_logits = models[0](xt)
            # For single model, use a fixed variance (can't compute from single model)
            raise ValueError(
                "JointPredictor requires ensemble for variance estimation. "
                "Please provide multiple models."
            )
        else:  # Ensemble
            outputs = [m(xt) for m in models]
            reg_preds_list, clf_logits_list = zip(*outputs)
            reg_preds = torch.stack(reg_preds_list)  # (M, B)
            clf_logits = torch.stack(clf_logits_list)  # (M, B)

            # Compute p(y > y* | x, in-family = 1) using ensemble variance
            mu_hat = reg_preds.mean(dim=0)  # (B,)
            s2_emp = reg_preds.var(dim=0, unbiased=False)  # (B,)
            z = (y_star - mu_hat) / torch.sqrt(s2_emp + 1e-9)
            log_p_y_above = standard_normal_logsf(z)  # (B,)

            # Compute log p(in-family = 1 | x) by averaging log probabilities
            # Use log-sum-exp trick for numerical stability: log(mean(exp(x))) = log(sum(exp(x))) - log(n)
            log_p_in_family_per_model = F.logsigmoid(clf_logits)  # (M, B)
            log_p_in_family = torch.logsumexp(
                log_p_in_family_per_model, dim=0
            ) - math.log(
                len(models)
            )  # (B,)

            # Combined log probability: log p(y > y*, in-family = 1 | x) = log p(y > y* | x, in-family = 1) + log p(in-family = 1 | x)
            # Get weights from schedule if provided, otherwise default to 1.0
            if joint_predictor_schedule is not None:
                # Extract scalar t from tensor if needed
                if t is not None:
                    if isinstance(t, torch.Tensor):
                        t_scalar = (
                            float(t.mean().item()) if t.numel() > 1 else float(t.item())
                        )
                    else:
                        t_scalar = float(t)
                else:
                    t_scalar = 1.0  # Default to t=1.0 if not provided

                reg_weight = _get_joint_predictor_weight_from_schedule(
                    t_scalar, joint_predictor_schedule["regression"]
                )
                cls_weight = _get_joint_predictor_weight_from_schedule(
                    t_scalar, joint_predictor_schedule["classification"]
                )
                logger.debug(
                    f"t={t_scalar:.4f}, regression_weight={reg_weight:.4f}, classification_weight={cls_weight:.4f}"
                )
            else:
                reg_weight = 1.0
                cls_weight = 1.0

            return reg_weight * log_p_y_above + cls_weight * log_p_in_family

    # Case: Heteroscedastic variance prediction
    if variance_pred_type == "hetero_var":
        if len(models) == 1:  # Single network
            mu, log_var = models[0](xt)
            s2 = torch.exp(log_var)
            z = (y_star - mu) / torch.sqrt(s2 + 1e-9)
            return standard_normal_logsf(z)
        else:  # Ensemble
            pairs = [m(xt) for m in models]
            mus, log_vars = zip(*pairs)
            mus = torch.stack(mus)
            s2s = torch.exp(torch.stack(log_vars))
            zs = (y_star - mus) / torch.sqrt(s2s + 1e-9)
            logs = standard_normal_logsf(zs)
            return torch.logsumexp(logs, dim=0) - math.log(len(models))

    # Case: Homoscedastic variance prediction
    elif variance_pred_type == "homo_var":
        mus = torch.stack([m(xt) for m in models])  # (M, B)
        if t is not None:
            sigma = models[0].predictor.get_sigma_t(t)
        else:
            sigma = torch.exp(models[0].predictor.log_sigma_unnoised)
        s2 = sigma.pow(2)

        if len(models) == 1:
            z = (y_star - mus.squeeze(0)) / torch.sqrt(s2 + 1e-9)
            return standard_normal_logsf(z)
        else:  # Ensemble as mixture of Gaussians with shared variance
            zs = (y_star - mus) / torch.sqrt(s2 + 1e-9)
            logs = standard_normal_logsf(zs)
            return torch.logsumexp(logs, dim=0) - math.log(len(models))

    # Case: Mean-only prediction
    elif variance_pred_type == "mean_only":
        mus = torch.stack([m(xt) for m in models])
        if len(models) == 1:
            raise ValueError("Cannot compute variance for single mean-only model.")
        mu_hat = mus.mean(dim=0)
        s2_emp = mus.var(dim=0, unbiased=False)
        z = (y_star - mu_hat) / torch.sqrt(s2_emp + 1e-9)
        return standard_normal_logsf(z)

    else:
        raise ValueError(f"Unknown variance_prediction_type: {variance_pred_type}")


def esm_tokenize_seqs_with_model(
    seqs: List[str], model: nn.Module, device: torch.device = torch.device("cuda")
) -> torch.Tensor:
    """Tokenize a list of sequences using ESM3.

    Args:
        seqs: List of sequences to tokenize.
        model: ESM3 model to use for tokenization.
        device: Device to use for tokenization.
    Returns:
        Tensor of shape (B, L+2) containing the tokenized sequences with <cls> and <eos> tokens.
    """
    proteins = [ESMProtein(sequence=seq) for seq in seqs]
    tokens_list = [model.encode(protein) for protein in proteins]
    batched_tokens = generation._stack_protein_tensors(
        tokens_list, [len(tokens) for tokens in tokens_list], model.tokenizers, device
    )
    # Return only the sequence track tensor of shape (B, L+2)
    return batched_tokens.sequence


def esm_tokenize_seqs(
    seqs: List[str], device: torch.device = torch.device("cuda")
) -> torch.Tensor:
    """
    Tokenize a list of sequences using the local ESM3 alphabet mapping.
    No need to load the ESM3 model

    - Maps each residue char to its index in ESM3_ALPHABET (falls back to <unk>).
    - Prepends SEQUENCE_BOS_TOKEN and appends SEQUENCE_EOS_TOKEN per sequence.
    - Pads batch with SEQUENCE_PAD_TOKEN using pad_sequence (batch_first=True).
    """
    # Build vocabulary mapping from symbol to index
    vocab = {sym: i for i, sym in enumerate(ESM3_ALPHABET)}
    unk_idx = vocab.get("<unk>")
    if unk_idx is None:
        raise RuntimeError("<unk> token not found in ESM3_ALPHABET")

    # Per-sequence tokenization (without padding)
    tokens_list: List[torch.Tensor] = []
    for s in seqs:
        # Map residues (uppercased) to indices; unknowns -> <unk>
        core_ids = [vocab.get(ch.upper(), unk_idx) for ch in s]
        # Add BOS/EOS from esm constants
        seq_ids = [int(SEQUENCE_BOS_TOKEN)] + core_ids + [int(SEQUENCE_EOS_TOKEN)]
        tokens_list.append(torch.tensor(seq_ids, dtype=torch.long, device=device))

    batched = torch.nn.utils.rnn.pad_sequence(
        tokens_list,
        batch_first=True,
        padding_value=int(SEQUENCE_PAD_TOKEN),
    )
    return batched


def load_cif_backbone_to_atom37(
    cif_path: str, device: torch.device = torch.device("cuda")
) -> torch.Tensor:
    """
    Load an mmCIF file (assumed monomer, chain 'A'), extract backbone N/CA/C/O,
    and convert to ESM3 atom37 coordinates tensor of shape (L, 37, 3).
    """
    structure = load_structure(cif_path, chain="A")
    coords, _ = extract_coords_from_structure(
        structure=structure, atoms=["N", "CA", "C", "O"], as_list=False
    )
    coords = torch.as_tensor(coords, dtype=torch.float32, device=device)
    coords37 = format_coords_to_esm3(coords, device=str(device))
    return coords37


def esm_sequence_forward(
    model, xt: torch.Tensor, structure_tokens: Optional[torch.Tensor] = None
):
    """
    Wrapper function for a forward pass of ESM3 for the sequence tokens track
    Returns the predicted logits for the unmasked sequence tokens

    Args:
        model: ESM3
        xt (torch.tensor): Partially masked sequence, shape (B, D)
            If xt does not include <bos>/<eos>, they will be added dynamically.
    Returns:
        logits (torch.tensor): Output logits of the predicted clean sequence tokens

    """
    B, D = xt.shape
    # If inputs do not include <bos>/<eos>, prepend/append them per sample
    needs_bos_eos = True
    if D >= 2:
        has_bos = (xt[:, 0] == int(SEQUENCE_BOS_TOKEN)).all().item()
        has_eos = (xt[:, -1] == int(SEQUENCE_EOS_TOKEN)).all().item()
        needs_bos_eos = not (has_bos and has_eos)

    if needs_bos_eos:
        bos_col = torch.full(
            (B, 1), int(SEQUENCE_BOS_TOKEN), dtype=xt.dtype, device=xt.device
        )
        eos_col = torch.full(
            (B, 1), int(SEQUENCE_EOS_TOKEN), dtype=xt.dtype, device=xt.device
        )
        xt_eff = torch.cat([bos_col, xt, eos_col], dim=1)
    else:
        xt_eff = xt

    if structure_tokens is not None:
        struct_tok = structure_tokens.to(device=xt.device)
        struct_len = int(struct_tok.shape[0])
        input_tokens = []
        for i in range(B):
            if len(xt_eff[i]) != struct_len:
                raise ValueError(
                    f"Length mismatch between sequence tokens ({len(xt_eff[i])}) and structure tokens ({struct_len})."
                )
            input_tokens.append(
                ESMProteinTensor(sequence=xt_eff[i], structure=struct_tok)
            )
        batched_tokens = generation._stack_protein_tensors(
            input_tokens=input_tokens,
            sequence_lengths=[len(xt_eff[i]) for i in range(B)],
            tokenizers=model.tokenizers,
            device=xt.device,
        )
    else:
        batched_tokens = generation._stack_protein_tensors(
            input_tokens=[ESMProteinTensor(sequence=xt_eff[i]) for i in range(B)],
            sequence_lengths=[len(xt_eff[i]) for i in range(B)],
            tokenizers=model.tokenizers,
            device=xt.device,
        )
    forward_output = model.logits(batched_tokens, LogitsConfig(sequence=True))
    vocab = model.tokenizers.sequence.get_vocab()
    zero_idx = torch.tensor(
        [vocab[t] for t in vocab.keys() if t not in amino_acids], dtype=torch.long
    )
    # Only need to go up to vocab size, default logit output is 64 but vocab size is 23
    logits = forward_output.logits.sequence[..., : model.tokenizers.sequence.vocab_size]
    # Set logits for all non-amino acid states to -np.inf
    if zero_idx.numel() > 0:
        logits[:, :, zero_idx.to(device=logits.device)] = -np.inf
    # Return the sequence logits only, remove the BOS/EOS tokens
    logits_seq_only = logits[:, 1:-1, :]
    return logits_seq_only


def esm_sequence_fm_sample(
    model,
    x1_cond: torch.Tensor,
    num_samples: int = 100,
    dt: float = 0.01,
    x1_temp: float = 0.7,
    stochasticity: float = 0.0,
    predictor_log_prob: Callable | None = None,
    guide_temp: float = 1.0,
    use_tag: bool = True,
    batch_size: int = 100,
    device: torch.device = torch.device("cuda"),
    save_every_n_step: int = 5,
    return_trajectory: bool = False,
    **kwargs,
):
    """
    Main entry function for flow-matching sampling of ESM3 for the sequence tokens track
    Returns the predicted clean sequence tokens

    Args:
        model: ESM3
        x1_input_tokens: Initial input tokens to be conditioned on, shape (B, L+2)
        num_samples: Number of samples to generate.
        save_every_n_step: Save trajectory every N steps (default 5)
        return_trajectory: If True, return dict with trajectory data; else return sequences
    """
    structure_tokens: Optional[torch.Tensor] = kwargs.pop("structure_tokens", None)
    denoising_model_func = lambda xt, t: esm_sequence_forward(
        model=model, xt=xt, structure_tokens=structure_tokens
    )
    D = x1_cond.shape[1]
    sampled_result = flow_matching_sampling_with_constraints(
        num_samples=num_samples,
        denoising_model=denoising_model_func,
        S=ESM3_ALPHABET_SIZE,
        D=D,
        device=device,
        dt=dt,
        mask_idx=SEQUENCE_MASK_TOKEN,
        pad_idx=SEQUENCE_PAD_TOKEN,
        batch_size=batch_size,
        stochasticity=stochasticity,
        x1_temp=x1_temp,
        predictor_log_prob=predictor_log_prob,
        guide_temp=guide_temp,
        use_tag=use_tag,
        constraint_type="cond_inputs",
        x1_cond=x1_cond,
        save_every_n_step=save_every_n_step,
        return_trajectory=return_trajectory,
        **kwargs,
    )

    # Handle trajectory return
    if return_trajectory and isinstance(sampled_result, dict):
        # Convert samples to sequences
        sampled_tokens = sampled_result["samples"]
        sequences = [
            model.tokenizers.sequence.decode(torch.tensor(tokens, dtype=int)).replace(
                " ", ""
            )
            for tokens in sampled_tokens
        ]
        return {
            "sequences": sequences,
            "xt_history": sampled_result["xt_history"],
            "t_history": sampled_result["t_history"],
            "log_prob_xt_history": sampled_result.get("log_prob_xt_history", None),
        }
    else:
        sampled_tokens = sampled_result
        sequences = [
            model.tokenizers.sequence.decode(torch.tensor(tokens, dtype=int)).replace(
                " ", ""
            )
            for tokens in sampled_tokens
        ]
        return sequences


def esm_sequence_default_sample(
    model,
    x1_cond: torch.Tensor,
    num_samples: int = 100,
    x1_temp: float = 0.7,
    num_steps: int = None,
    structure_tokens: Optional[torch.Tensor] = None,
):
    B, D = x1_cond.shape
    if num_steps is None:
        num_steps = D
    if structure_tokens is not None:
        struct_tok = structure_tokens.to(device=x1_cond.device)
        struct_len = int(struct_tok.shape[0])
        input_protein_tensors = []
        for i in range(B):
            if len(x1_cond[i]) != struct_len:
                raise ValueError(
                    f"Length mismatch between sequence tokens ({len(x1_cond[i])}) and structure tokens ({struct_len})."
                )
            input_protein_tensors.append(
                ESMProteinTensor(sequence=x1_cond[i], structure=struct_tok)
            )
    else:
        input_protein_tensors = [
            ESMProteinTensor(sequence=x1_cond[i]) for i in range(B)
        ]
    configs = [
        GenerationConfig(
            track="sequence",
            num_steps=num_steps,
            temperature=x1_temp,
            schedule="cosine",
            top_p=1.0,
        )
        for _ in range(B)
    ]
    sequences = []
    for _ in range(0, num_samples, B):
        output_protein_tensors = model.batch_generate(input_protein_tensors, configs)
        seqs = [
            model.tokenizers.sequence.decode(
                output_protein_tensors[i].sequence[1:-1]
            ).replace(" ", "")
            for i in range(B)
        ]
        remaining = num_samples - len(sequences)
        if remaining <= 0:
            break
        sequences.extend(seqs[:remaining])
    return sequences


def create_esm_x1_cond(
    wt_seq: str,
    fixed_positions: List[int],
    mask_fraction: float = 0.1,
    batch_size: int = 100,
    device: torch.device = torch.device("cuda"),
    tokens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Create the initial input tokens for ESM3 for the sequence tokens track
    by partially masking the input sequences with <mask> tokens
    Note: each sequence in the batch will have the same fixed positions
        but the masked positions are sampled independently for each sequence
        If we want to have the same masked positions for all sequences in the batch,
        create a batch of size 1 and repeat with torch.stack([x1_cond for _ in range(batch_size)], dim=0)

    Args:
        wt_seq: Wild-type sequence string (no BOS/EOS).
        fixed_positions: List of positions relative to the sequence (without BOS/EOS).
        mask_fraction: Fraction of non-fixed positions that remain unmasked.
            If mask_fraction=0.1, then 10% of non-fixed positions are unmasked, 90% are masked.
        batch_size: Number of samples in batch.
        device: Torch device.
        tokens: Optional pre-tokenized tokens of shape (1, L) without BOS/EOS.
            If provided, wt_seq is ignored and tokens are used directly.

    Returns:
        x1_cond: Tokens with masking applied, shape (batch_size, L+2) including BOS/EOS.
    """
    if tokens is not None:
        # tokens are already without BOS/EOS, shape (batch_size, L)
        B_tokens, L_tokens = tokens.shape
        # Add BOS/EOS for the tokenization format expected by this function
        tokens_with_bos_eos = esm_tokenize_seqs([wt_seq], device=device)  # (1, L+2)
        # Expand to batch_size and replace the sequence part with the provided tokens
        tokens_with_bos_eos = tokens_with_bos_eos.repeat(B_tokens, 1)
        tokens_with_bos_eos[:, 1:-1] = tokens
        tokens = tokens_with_bos_eos
    else:
        tokens = esm_tokenize_seqs([wt_seq for _ in range(batch_size)], device)

    B, L = tokens.shape
    x1_cond = tokens.clone()

    # Map fixed_positions (relative to sequence without BOS/EOS) to positions with BOS/EOS
    fixed_positions_with_bos_eos = [p + 1 for p in fixed_positions if 0 <= p < L - 2]

    # Identify positions that should never be masked (special tokens + fixed positions)
    never_mask = torch.zeros((B, L), dtype=torch.bool, device=device)
    for tok_id in [SEQUENCE_BOS_TOKEN, SEQUENCE_EOS_TOKEN, SEQUENCE_PAD_TOKEN]:
        never_mask |= tokens == int(tok_id)
    for pos in fixed_positions_with_bos_eos:
        if 0 <= pos < L:
            never_mask[:, pos] = True

    # Mask only the maskable (non-fixed, non-special) positions
    maskable = ~never_mask

    # Sample which maskable positions to mask
    rand_vals = torch.rand((B, L), device=device)
    to_mask = maskable & (rand_vals < mask_fraction)

    x1_cond[to_mask] = int(SEQUENCE_MASK_TOKEN)

    return x1_cond


def prepare_sequence_and_fixed_positions(
    dataset_name: str,
    full_length_input: bool,
    wt_seq: str,
) -> Tuple[str, Optional[List[int]], Optional[Tuple[int, int]]]:
    """
    Prepare input sequence and fixed positions based on full_length_input flag.

    This function mirrors the logic from _compute_per_fraction_nll in nll.py.

    Args:
        dataset_name: Name of the dataset (e.g., "gfp", "creilov").
        full_length_input: If True, use full-length WT with fixed positions.
                          If False, use only mutated region.
        wt_seq: Full wild-type sequence string.

    Returns:
        Tuple of (input_sequence, fixed_positions, mutated_region):
        - input_sequence: Sequence to use for conditioning/generation
        - fixed_positions: List of positions that should never be masked (None if full_length_input=False)
        - mutated_region: Tuple (start_idx, end_idx) of mutated region bounds
    """
    mutated_region_list = get_mutated_region(dataset_name)
    if mutated_region_list is None:
        raise ValueError(
            f"get_mutated_region('{dataset_name}') returned None. "
            f"This dataset does not support full_length_input mode."
        )

    if (
        not isinstance(mutated_region_list, (list, tuple))
        or len(mutated_region_list) != 2
    ):
        raise ValueError(
            f"get_mutated_region('{dataset_name}') returned invalid format: {mutated_region_list}"
        )

    start_idx, end_idx = mutated_region_list[0], mutated_region_list[1]
    mutated_region = (start_idx, end_idx)

    if full_length_input:
        input_sequence = wt_seq
        fixed_positions = list(range(start_idx)) + list(range(end_idx, len(wt_seq)))
    else:
        input_sequence = wt_seq[start_idx:end_idx]
        fixed_positions = None

    return input_sequence, fixed_positions, mutated_region


@torch.no_grad()
def esm_sequence_pseudo_nll(
    model: nn.Module,
    seq: str,
    batch_size: int = 64,
    num_mask_levels: int = 100,
    device: torch.device = torch.device("cuda"),
    structure_tokens: Optional[torch.Tensor] = None,
    fixed_positions: Optional[List[int]] = None,
    masking_strategy: str = "full_unconditional",
    mutated_region: Optional[Tuple[int, int]] = None,
):
    """
    Estimate pseudo negative log-likelihood (NLL) by masking varying fractions of a sequence.

    Supports three masking strategies:
    1. "full_unconditional": Start 100% masked for full wild-type (everything masked)
    2. "fixed_unmasked": Start from partially masked (unmasked fixed region, masked mutated region)
    3. "mutated_masked": Start 100% masked for just the mutated region (unmasked fixed, fully masked mutated)

    For each mask fraction m in [0, 1], sample `batch_size` i.i.d. masked inputs,
    run `esm_sequence_forward` on exactly `batch_size` inputs, and compute the cross-entropy
    on masked positions only. Returns per-level pseudo NLL (averaged over samples) and
    the overall averaged NLL over all masked positions.

    Args:
        model: ESM3 model used for logits.
        seq: Amino-acid sequence string (no BOS/EOS).
        batch_size: Number of i.i.d. masked samples per mask level.
        num_mask_levels: Number of evenly spaced mask fractions in [0, 1].
        device: Torch device.
        structure_tokens: Optional structure tokens for structure-conditioned generation.
        fixed_positions: Optional list of token positions (after removing BOS/EOS) that
            should never be masked. Required for "fixed_unmasked" and "mutated_masked" strategies.
        masking_strategy: One of:
            - "full_unconditional": Start 100% masked for full wild-type
            - "fixed_unmasked": Start from partially masked (unmasked fixed region)
            - "mutated_masked": Start 100% masked for just the mutated region
        mutated_region: Optional tuple (start_idx, end_idx) for mutated region.
            Required for "mutated_masked" strategy.

    Returns:
        per_level_nll: Tensor of shape (L,) with mean pseudo-NLL per mask level.
        overall_avg_nll: Scalar float, mean of per-level NLLs.
    """
    # Tokenize and replicate the clean tokens
    tokens = esm_tokenize_seqs([seq], device=device)  # (1, D+2)
    # Take out the BOS and EOS tokens (will be added in forward pass)
    tokens = tokens[:, 1:-1]  # (1, D)
    D = tokens.shape[1]

    # Determine maskable positions based on strategy
    if masking_strategy == "full_unconditional":
        maskable = torch.ones(D, dtype=torch.bool, device=device)
        num_maskable = D
    elif masking_strategy == "fixed_unmasked":
        if fixed_positions is None:
            raise ValueError(
                f"fixed_positions must be provided for masking_strategy={masking_strategy}"
            )
        fixed_mask = torch.zeros(D, dtype=torch.bool, device=device)
        for pos in fixed_positions:
            if 0 <= pos < D:
                fixed_mask[pos] = True
        maskable = ~fixed_mask
        num_maskable = int(maskable.sum().item())
    elif masking_strategy == "mutated_masked":
        # For mutated_masked, input is just the mutated region (no fixed positions)
        maskable = torch.ones(D, dtype=torch.bool, device=device)
        num_maskable = D
    else:
        raise ValueError(f"Unknown masking_strategy: {masking_strategy}")

    # Adjust mask fraction range based on maskable positions
    if num_maskable == 0:
        # All positions are fixed, return zeros
        per_level_nll = torch.zeros(num_mask_levels, device=device)
        return per_level_nll.detach().cpu(), 0.0

    min_fraction = (1.0 / max(num_maskable, 1)) * 2
    # mask_fracs refers to fractions of maskable positions that are unmasked
    mask_fracs = torch.linspace(min_fraction, 1.0, steps=num_mask_levels, device=device)

    # Accumulate per-level means (empirical mean across samples at that level)
    per_level_means: List[torch.Tensor] = []

    # Targets per forward pass: repeat true tokens to full batch size
    targets_full = tokens.repeat(batch_size, 1)

    for m in tqdm(mask_fracs, desc="Estimating pseudo NLL over mask levels"):
        # Create exactly `batch_size` masked samples for this level
        tokens_measured = tokens.repeat(batch_size, 1)

        if masking_strategy == "full_unconditional":
            # Original behavior: mask all positions
            t_val = 1.0 - float(m.item())
            t_vec = torch.full((batch_size,), t_val, device=device)
            xt_batch = mask_x1_to_xt(tokens_x1=tokens_measured, t=t_vec)
        elif masking_strategy == "fixed_unmasked":
            # Fixed positions unmasked, mutated region progressively unmasked
            # m is the fraction of maskable (mutated) positions that are unmasked
            x1_cond_with_bos_eos = create_esm_x1_cond(
                wt_seq=seq,
                fixed_positions=fixed_positions,
                mask_fraction=float(m.item()),
                batch_size=batch_size,
                device=device,
                tokens=tokens_measured,
            )
            xt_batch = x1_cond_with_bos_eos[:, 1:-1]  # Remove BOS/EOS
        elif masking_strategy == "mutated_masked":
            # Input is just the mutated region (no fixed positions)
            # Mask all positions normally (like full_unconditional)
            t_val = 1.0 - float(m.item())
            t_vec = torch.full((batch_size,), t_val, device=device)
            xt_batch = mask_x1_to_xt(tokens_x1=tokens_measured, t=t_vec)
        else:
            raise ValueError(f"Unknown masking_strategy: {masking_strategy}")

        # Forward pass with exactly `batch_size` inputs
        logits = esm_sequence_forward(
            model=model, xt=xt_batch, structure_tokens=structure_tokens
        )  # (B, D, V)
        V = logits.shape[-1]

        token_nll = F.cross_entropy(
            logits.reshape(-1, V), targets_full.view(-1), reduction="none"
        ).view(batch_size, D)

        masked = xt_batch == int(SEQUENCE_MASK_TOKEN)  # (B, D)

        # If fixed_positions provided, ensure we never count them as masked
        if fixed_positions is not None and masking_strategy != "mutated_masked":
            for pos in fixed_positions:
                if 0 <= pos < D:
                    masked[:, pos] = False

        masked_counts = masked.sum(dim=1)  # (B,)

        # Per-sample mean over masked positions; mark zero-masked samples as NaN
        per_sample_sum = (token_nll * masked).sum(dim=1)  # (B,)
        per_sample_mean = per_sample_sum / masked_counts.clamp_min(1)
        zero_mask = masked_counts == 0
        if zero_mask.any():
            per_sample_mean[zero_mask] = float("nan")

        # Empirical mean across samples at this level (ignore NaNs)
        level_mean = torch.nanmean(per_sample_mean)
        per_level_means.append(level_mean)

    per_level_mean_tensor = torch.stack(per_level_means, dim=0)  # (L,)
    overall_avg_nll = float(torch.nanmean(per_level_mean_tensor))

    return per_level_mean_tensor.detach().cpu(), overall_avg_nll


def get_wt_predicted_fitness(dataset_name: str) -> float:
    wt_seq = get_wt_seq(dataset_name)
    mutated_region = get_mutated_region(dataset_name)
    input_seq = wt_seq[mutated_region[0] : mutated_region[1]]
    return get_predicted_fitness([input_seq], dataset_name=dataset_name)
