from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import os
from tqdm import tqdm
import torch
import numpy as np
import pandas as pd
import yaml
from loguru import logger

from transformers import AutoTokenizer, EsmForProteinFolding
from transformers.models.esm.openfold_utils.feats import atom14_to_atom37
from transformers.models.esm.openfold_utils.protein import Protein as OFProtein
from transformers.models.esm.openfold_utils.protein import to_pdb

from pdg.fitness.data import load_dataset
from pdg.fitness.utils import (
    get_predicted_fitness,
    load_predictor_models,
    load_predictor_models_from_run_dir,
)
from pdg.inverse_folding.utils.structure import (
    load_structure,
    get_atom_coords_residuewise,
)
import biotite.structure as struc


def _cache_dir_base() -> Path:
    # Cache under module-local outputs/cache to avoid recomputation across runs
    return Path(__file__).resolve().parent / "outputs" / "cache"


_SUPPORTED_DATASETS = {"gfp", "creilov", "aav", "ube4b", "pabp"}


def _full_oracle_cache_path(dataset_name: str) -> Path:
    return _cache_dir_base() / f"{dataset_name.lower()}_oracle_fitness.csv"


def compute_and_cache_oracle_fitness(dataset_name: str) -> Path:
    """Score the entire labeled dataset with the current oracle and cache it.

    Cache columns: sequence, oracle_fitness, measured_fitness.
    One row per row in load_dataset(dataset_name). No splitting, no
    normalization, no parameters — splits and derived references are
    computed at analysis time from this single source of truth.
    """
    dataset_name = dataset_name.lower()
    if dataset_name not in _SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset_name for caching: {dataset_name}")

    cache_dir = _cache_dir_base()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = _full_oracle_cache_path(dataset_name)

    df = load_dataset(dataset_name)
    if "fitness" not in df.columns:
        raise KeyError("Expected 'fitness' column in dataset for measured_fitness")
    seqs = df["sequence"].astype(str).tolist()
    measured = df["fitness"].to_numpy()
    oracle = _compute_oracle_predictions(dataset_name, seqs)

    out = pd.DataFrame(
        {
            "sequence": seqs,
            "oracle_fitness": [float(v) for v in oracle],
            "measured_fitness": [float(v) for v in measured],
        }
    )
    if len(out) != len(df):
        raise RuntimeError(
            f"Cache length {len(out)} != dataset length {len(df)} for {dataset_name}"
        )
    out.to_csv(cache_path, index=False)
    logger.info(
        f"Cached oracle fitness for {dataset_name} ({len(out)} rows) to {cache_path}"
    )
    return cache_path


def load_oracle_fitness_cache(dataset_name: str) -> Optional[pd.DataFrame]:
    p = _full_oracle_cache_path(dataset_name)
    if not p.exists():
        return None
    return pd.read_csv(p)


def load_or_build_oracle_fitness_cache(dataset_name: str) -> pd.DataFrame:
    df = load_oracle_fitness_cache(dataset_name)
    if df is not None:
        return df
    compute_and_cache_oracle_fitness(dataset_name)
    return pd.read_csv(_full_oracle_cache_path(dataset_name))


def _read_fasta_sequences(fasta_path: Path) -> List[str]:
    seqs: List[str] = []
    with open(fasta_path, "r") as fh:
        current: List[str] = []
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    seqs.append("".join(current))
                    current = []
                continue
            current.append(line)
        if current:
            seqs.append("".join(current))
    return seqs


def _hamming(a: str, b: str) -> int:
    if len(a) != len(b):
        raise ValueError("Sequences must be same length for Hamming distance")
    return sum(1 for x, y in zip(a, b) if x != y)


def _mean_pairwise_hamming(seqs: List[str]) -> float:
    if len(seqs) <= 1:
        return 0.0
    n = len(seqs)
    total = 0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += _hamming(seqs[i], seqs[j])
            count += 1
    return float(total) / float(count)


def _novelty_to_reference(seqs: List[str], ref: List[str]) -> List[int]:
    if len(ref) == 0:
        return [0 for _ in seqs]
    nov: List[int] = []
    for s in seqs:
        d = min(_hamming(s, r) for r in ref)
        nov.append(int(d))
    return nov


def _min_hamming_to_reference(
    seqs: List[str], ref: List[str], chunk_size: int = 5000
) -> np.ndarray:
    """Vectorized min Hamming distance from each `seqs[i]` to any seq in `ref`.

    Assumes all sequences have the same length. Returns int array of shape (len(seqs),).
    """
    if len(seqs) == 0:
        return np.zeros((0,), dtype=int)
    if len(ref) == 0:
        return np.full(len(seqs), len(seqs[0]), dtype=int)
    L = len(seqs[0])
    gen_arr = np.array([list(s) for s in seqs], dtype="U1")
    ref_arr = np.array([list(s) for s in ref], dtype="U1")
    min_d = np.full(len(seqs), L, dtype=int)
    for i in range(0, len(ref), chunk_size):
        chunk = ref_arr[i : i + chunk_size]
        ne = (gen_arr[:, None, :] != chunk[None, :, :]).sum(axis=2)
        min_d = np.minimum(min_d, ne.min(axis=1))
    return min_d


def _compute_oracle_predictions(dataset_name: str, seqs: List[str]) -> np.ndarray:
    return get_predicted_fitness(
        seqs, models=None, batch_size=128, dataset_name=dataset_name
    )


def convert_outputs_to_pdb(outputs) -> List[str]:
    """Takes ESMFold outputs and converts them to a list of PDBs (as strings)."""
    final_atom_positions = atom14_to_atom37(outputs["positions"][-1], outputs)
    outputs = {k: v.to("cpu").numpy() for k, v in outputs.items()}
    final_atom_positions = final_atom_positions.cpu().numpy()
    final_atom_mask = outputs["atom37_atom_exists"]
    pdbs = []
    for i in range(outputs["aatype"].shape[0]):
        aa = outputs["aatype"][i]
        pred_pos = final_atom_positions[i]
        mask = final_atom_mask[i]
        resid = outputs["residue_index"][i] + 1
        pred = OFProtein(
            aatype=aa,
            atom_positions=pred_pos,
            atom_mask=mask,
            residue_index=resid,
            b_factors=outputs["plddt"][i],
            chain_index=outputs["chain_index"][i] if "chain_index" in outputs else None,
        )
        pdbs.append(to_pdb(pred))
    return pdbs


def run_esmfold(
    seqs: List[str],
    device: Optional[torch.device] = None,
    save_pdb_dir: Optional[Path] = None,
    stats: str = "mean",
) -> Tuple[List[float], Optional[List[Path]]]:
    """Run ESMFold on a list of sequences and return mean pLDDT per sequence.

    Optionally saves PDB files and returns their paths.

    Args:
        seqs: List of protein sequences
        device: torch.device to run on (None for auto-detect)
        save_pdb_dir: If provided, save PDB files to this directory and return their paths

    Returns:
        Tuple of (plddt_means, pdb_paths) where pdb_paths is None if save_pdb_dir is None
    """
    if len(seqs) == 0:
        return [], None

    save_pdb_dir_path = None
    if save_pdb_dir is not None:
        save_pdb_dir_path = Path(save_pdb_dir)
        save_pdb_dir_path.mkdir(parents=True, exist_ok=True)

    is_cluster_run = os.environ.get("SLURM_JOB_ID") is not None
    cache_dir = os.environ.get("CACHE_DIR") if is_cluster_run else None
    tokenizer = AutoTokenizer.from_pretrained(
        "facebook/esmfold_v1", cache_dir=cache_dir
    )
    esm_model = EsmForProteinFolding.from_pretrained(
        "facebook/esmfold_v1", cache_dir=cache_dir
    )
    target_device = (
        device
        if device is not None
        else (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
    )
    esm_model = esm_model.to(target_device)

    max_nres = max(len(x) for x in seqs)
    # conservative micro-batching based on length
    if max_nres > 700:
        batch_size = 1
    elif max_nres > 500:
        batch_size = 2
    else:
        batch_size = 4

    out_aggs: List[float] = []
    all_pdb_paths: List[Path] = [] if save_pdb_dir_path is not None else []

    for i in tqdm(range(0, len(seqs), batch_size), desc="Running ESMFold"):
        batch = seqs[i : i + batch_size]
        inputs = tokenizer(
            batch, return_tensors="pt", add_special_tokens=False, padding=True
        )
        inputs = {k: v.to(target_device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = esm_model(**inputs)
        # outputs["plddt"]: (B, L, A)
        plddt = outputs["plddt"]
        atom37_mask = outputs["atom37_atom_exists"]
        # Shape (B, L)
        per_residue_plddt = (plddt * atom37_mask).sum(-1) / atom37_mask.sum(-1)
        if stats == "mean":
            plddt_agg = per_residue_plddt.mean(dim=1).detach().cpu().tolist()
        elif stats == "median":
            plddt_agg = (
                torch.median(per_residue_plddt, dim=1).values.detach().cpu().tolist()
            )
        else:
            raise ValueError(f"Invalid stats: {stats}")

        out_aggs.extend(plddt_agg)

        if save_pdb_dir_path is not None:
            batch_pdbs = convert_outputs_to_pdb(outputs)
            for j, pdb_str in enumerate(batch_pdbs):
                seq_idx = i + j
                pdb_path = save_pdb_dir_path / f"seq_{seq_idx:03d}.pdb"
                with open(pdb_path, "w") as f:
                    f.write(pdb_str)
                all_pdb_paths.append(pdb_path)

    if save_pdb_dir_path is not None:
        return out_aggs, all_pdb_paths
    return out_aggs, None


def _extract_plddt_from_pdb(pdb_path: Path, stats: str = "mean") -> float:
    """Extract mean pLDDT from a PDB file (stored in b_factors).

    Computes pLDDT the same way as run_esmfold:
    1. For each residue, average pLDDT over all existing atoms
    2. Then average over all residues
    """
    # Load structure with b_factor annotation explicitly requested
    pdb_path_str = str(pdb_path)
    if pdb_path.suffix == ".cif":
        from biotite.structure.io import pdbx

        with open(pdb_path_str) as fin:
            pdbxf = pdbx.PDBxFile.read(fin)
        structure = pdbx.get_structure(pdbxf, model=1, extra_fields=["b_factor"])
    elif pdb_path.suffix == ".pdb":
        from biotite.structure.io import pdb

        with open(pdb_path_str) as fin:
            pdbf = pdb.PDBFile.read(fin)
        structure = pdb.get_structure(pdbf, model=1, extra_fields=["b_factor"])
    else:
        # Fallback to load_structure if format not recognized
        structure = load_structure(pdb_path_str)

    b_factors = structure.get_annotation("b_factor")
    per_residue_plddt = struc.apply_residue_wise(structure, b_factors, np.mean)
    if len(per_residue_plddt) == 0:
        return np.nan
    # Average over all residues
    if stats == "mean":
        return float(np.mean(per_residue_plddt))
    elif stats == "median":
        return float(np.median(per_residue_plddt))
    else:
        raise ValueError(f"Invalid stats: {stats}")


def compute_rmsd(
    pred_pdb: str | Path,
    ref_pdb: str | Path,
) -> float:
    """Compute RMSD between predicted and reference structures.

    Args:
        pred_pdb: File path to predicted PDB structure
        ref_pdb: File path to reference PDB structure

    Returns:
        RMSD value in Angstroms
    """
    pred_structure = load_structure(str(pred_pdb))
    ref_structure = load_structure(str(ref_pdb))
    pred_coords = get_atom_coords_residuewise(
        atoms=["N", "CA", "C", "O"], struct=pred_structure
    ).reshape(-1, 3)
    ref_coords = get_atom_coords_residuewise(
        atoms=["N", "CA", "C", "O"], struct=ref_structure
    ).reshape(-1, 3)
    # Compute RMSD, superimpose on all atoms
    pred_coords_aligned, _ = struc.superimpose(fixed=ref_coords, mobile=pred_coords)
    return struc.rmsd(reference=ref_coords, subject=pred_coords_aligned)


def compute_and_cache(metrics_cfg: Dict, out_dir: str) -> Dict:
    out_dir_path = Path(out_dir)
    filename_suffix_cfg: str = str(metrics_cfg.get("filename_suffix", ""))
    fasta_suffix_cfg: str = str(metrics_cfg.get("fasta_suffix", ""))
    # Read sequences from suffixed FASTA if provided
    fasta_name = (
        f"sequences{fasta_suffix_cfg}.fasta" if fasta_suffix_cfg else "sequences.fasta"
    )
    fasta_path = out_dir_path / fasta_name
    if not fasta_path.exists():
        raise FileNotFoundError(f"{fasta_name} not found in {out_dir}")

    dataset_name: str = str(metrics_cfg.get("dataset_name", "gfp")).lower()
    topk: Optional[int] = metrics_cfg.get("topk", None)
    predictor_cfg: Dict = metrics_cfg.get("predictor", {}) or {}
    esmfold_cfg: Dict = metrics_cfg.get("esmfold", {}) or {}

    # Load generated sequences
    seqs = _read_fasta_sequences(fasta_path)
    if len(seqs) == 0:
        raise ValueError("No sequences read from FASTA")

    # Full-labeled-set oracle cache: novelty refs + thresholds derive from this.
    cache_df = load_or_build_oracle_fitness_cache(dataset_name)
    reference_seqs = cache_df["sequence"].astype(str).tolist()

    # Oracle on generated sequences
    oracle_gen = _compute_oracle_predictions(dataset_name, seqs)

    # Optional predictor scores (Lightning checkpoints via load_predictor_models)
    predictor_scores = None
    if isinstance(predictor_cfg, dict) and len(predictor_cfg) > 0:
        try:
            # Support either predictor_run_dir or predictor_ckpts
            predictor_run_dir = predictor_cfg.get("predictor_run_dir")
            predictor_ckpts = predictor_cfg.get("predictor_ckpts")

            if predictor_run_dir is not None and predictor_ckpts is not None:
                raise ValueError(
                    "Cannot specify both predictor_run_dir and predictor_ckpts; use only one"
                )

            if predictor_run_dir is not None:
                models = load_predictor_models_from_run_dir(run_dir=predictor_run_dir)
            elif predictor_ckpts is not None:
                # Accept multiple key variants for checkpoint paths
                if isinstance(predictor_ckpts, str):
                    ckpt_paths = [predictor_ckpts]
                else:
                    ckpt_paths = (
                        list(predictor_ckpts) if predictor_ckpts is not None else []
                    )
                if not ckpt_paths:
                    raise ValueError(
                        "predictor_ckpts must be a non-empty string or list"
                    )
                models = load_predictor_models(ckpt_paths=ckpt_paths)
            else:
                raise ValueError(
                    "Predictor config provided but neither 'predictor_run_dir' nor 'predictor_ckpts' found"
                )

            batch_size: int = int(predictor_cfg.get("batch_size", 128))
            predictor_scores = get_predicted_fitness(
                seqs, models=models, batch_size=batch_size, dataset_name=dataset_name
            )
        except Exception as e:
            logger.warning(
                f"Predictor scoring failed; continuing without predictor. Error: {e}"
            )

    # If topk specified, select topk by oracle_gen
    order = np.argsort(-oracle_gen)
    if isinstance(topk, int) and topk > 0:
        order = order[:topk]
        suffix_topk = f"_topk_{topk}"
    else:
        suffix_topk = ""
    suffix = f"{filename_suffix_cfg}{suffix_topk}"

    sel_seqs = [seqs[i] for i in order]
    sel_oracle = oracle_gen[order]
    sel_pred = predictor_scores[order] if predictor_scores is not None else None

    # ESMFold computation (optional)
    esmfold_enabled = esmfold_cfg.get("enabled", False)
    overwrite_cache = esmfold_cfg.get("overwrite_cache", False)
    plddt_stats = esmfold_cfg.get("stats", "mean")
    plddt_values = None
    rmsd_values = None
    pdb_paths = None

    if esmfold_enabled:
        # Check for cached PDB files
        save_pdb = esmfold_cfg.get("save_pdb", False)
        reference_pdb_path = esmfold_cfg.get("reference_pdb_path")
        pdb_dir = out_dir_path / f"pdbs{suffix}"
        should_compute_esmfold = True

        if not overwrite_cache and pdb_dir.exists():
            # Check if all PDB files exist
            expected_pdb_files = [
                pdb_dir / f"seq_{i:03d}.pdb" for i in range(len(sel_seqs))
            ]
            if all(p.exists() for p in expected_pdb_files):
                logger.info(f"Using cached PDB files for pLDDT and RMSD computation")
                try:
                    # Extract pLDDT from PDB files
                    plddt_list = []
                    for pdb_file in tqdm(expected_pdb_files, desc="Computing pLDDT"):
                        plddt_val = _extract_plddt_from_pdb(pdb_file, stats=plddt_stats)
                        plddt_list.append(plddt_val)
                    plddt_values = np.array(plddt_list)

                    # Compute RMSD if reference PDB provided
                    if reference_pdb_path is not None:
                        ref_path = Path(reference_pdb_path)
                        if not ref_path.is_absolute():
                            ref_path = out_dir_path / ref_path

                        if ref_path.exists():
                            rmsd_list = []
                            for pdb_file in tqdm(
                                expected_pdb_files, desc="Computing RMSD"
                            ):
                                try:
                                    rmsd_val = compute_rmsd(pdb_file, ref_path)
                                    rmsd_list.append(float(rmsd_val))
                                except Exception as e:
                                    logger.warning(
                                        f"Failed to compute RMSD for {pdb_file.name}: {e}"
                                    )
                                    rmsd_list.append(float("nan"))
                            rmsd_values = np.array(rmsd_list)
                        else:
                            logger.warning(
                                f"Reference PDB not found at {ref_path}, skipping RMSD computation"
                            )
                    else:
                        # Try to load RMSD from CSV if available
                        metrics_csv_path = out_dir_path / f"metrics{suffix}.csv"
                        if metrics_csv_path.exists():
                            existing_df = pd.read_csv(metrics_csv_path)
                            if "rmsd" in existing_df.columns and len(
                                existing_df
                            ) == len(sel_seqs):
                                rmsd_values = existing_df["rmsd"].to_numpy()

                    should_compute_esmfold = False
                    logger.info(f"Using cached ESMFold metrics from PDB files")
                except Exception as e:
                    logger.warning(
                        f"Failed to load cached metrics from PDB files: {e}, recomputing ESMFold"
                    )

        if should_compute_esmfold:
            try:
                # Determine device
                device_str = esmfold_cfg.get("device")
                device = None
                if device_str is not None:
                    device = torch.device(device_str)

                # Set up PDB save directory (required for RMSD computation)
                save_pdb_dir = None
                if save_pdb or (reference_pdb_path is not None):
                    save_pdb_dir = out_dir_path / f"pdbs{suffix}"

                # Run ESMFold
                plddt_values_list, pdb_paths = run_esmfold(
                    sel_seqs,
                    device=device,
                    save_pdb_dir=save_pdb_dir,
                )
                plddt_values = np.array(plddt_values_list)

                # Compute RMSD if reference PDB provided
                if reference_pdb_path is not None:
                    ref_path = Path(reference_pdb_path)
                    if not ref_path.is_absolute():
                        ref_path = out_dir_path / ref_path

                    if not ref_path.exists():
                        logger.warning(
                            f"Reference PDB not found at {ref_path}, skipping RMSD computation"
                        )
                    elif pdb_paths is not None:
                        rmsd_list = []
                        for pdb_path in pdb_paths:
                            try:
                                rmsd_val = compute_rmsd(pdb_path, ref_path)
                                rmsd_list.append(float(rmsd_val))
                            except Exception as e:
                                logger.warning(
                                    f"Failed to compute RMSD for {pdb_path.name}: {e}"
                                )
                                rmsd_list.append(float("nan"))
                        rmsd_values = np.array(rmsd_list)
                    else:
                        logger.warning(
                            "PDB files not saved, cannot compute RMSD. Set save_pdb=True or provide reference_pdb_path."
                        )
            except Exception as e:
                logger.warning(
                    f"ESMFold computation failed; continuing without pLDDT/RMSD. Error: {e}"
                )
                plddt_values = None
                rmsd_values = None
                pdb_paths = None

    # Novelty and diversity
    novelty = _novelty_to_reference(sel_seqs, reference_seqs)
    unique_seqs = list(dict.fromkeys(sel_seqs))
    diversity = _mean_pairwise_hamming(unique_seqs)

    # Compute success thresholds if plddt_values available
    threshold_20 = None
    threshold_50 = None
    threshold_80 = None
    threshold_90 = None
    threshold_95 = None
    threshold_100 = None
    success_mask_20 = None
    success_mask_50 = None
    success_mask_80 = None
    success_mask_90 = None
    success_mask_95 = None
    success_mask_100 = None

    if plddt_values is not None:
        # Compute thresholds from the full labeled set's oracle fitness
        ref_oracle_fitness = cache_df["oracle_fitness"].to_numpy()
        threshold_20 = float(np.percentile(ref_oracle_fitness, 20))
        threshold_50 = float(np.percentile(ref_oracle_fitness, 50))
        threshold_80 = float(np.percentile(ref_oracle_fitness, 80))
        threshold_90 = float(np.percentile(ref_oracle_fitness, 90))
        threshold_95 = float(np.percentile(ref_oracle_fitness, 95))
        threshold_100 = float(np.percentile(ref_oracle_fitness, 100))

        # Log thresholds
        logger.info(
            f"Success thresholds: 20%={threshold_20:.4f}, 50%={threshold_50:.4f}, "
            f"80%={threshold_80:.4f}, 90%={threshold_90:.4f}, 95%={threshold_95:.4f}, "
            f"100%={threshold_100:.4f}"
        )

        # Filter by novelty > 0 (consistent with make_metrics_figure.py)
        novelty_mask = np.array(novelty) > 0
        
        # Compute success masks: novelty > 0 AND plddt > 0.8 AND oracle_score > threshold
        plddt_mask = (~np.isnan(plddt_values)) & (plddt_values > 0.8)
        success_mask_20 = novelty_mask & plddt_mask & (sel_oracle > threshold_20)
        success_mask_50 = novelty_mask & plddt_mask & (sel_oracle > threshold_50)
        success_mask_80 = novelty_mask & plddt_mask & (sel_oracle > threshold_80)
        success_mask_90 = novelty_mask & plddt_mask & (sel_oracle > threshold_90)
        success_mask_95 = novelty_mask & plddt_mask & (sel_oracle > threshold_95)
        success_mask_100 = novelty_mask & plddt_mask & (sel_oracle > threshold_100)

    # Per-seq metrics.csv
    rows: List[Dict] = []
    for i, s in enumerate(sel_seqs):
        row = {
            "sequence": s,
            "oracle_score": float(sel_oracle[i]),
            "novelty": int(novelty[i]),
        }
        if sel_pred is not None:
            row["predictor_score"] = float(sel_pred[i])
        if plddt_values is not None:
            row["plddt"] = (
                float(plddt_values[i]) if not np.isnan(plddt_values[i]) else None
            )
        if rmsd_values is not None:
            row["rmsd"] = (
                float(rmsd_values[i]) if not np.isnan(rmsd_values[i]) else None
            )
        # Add success columns
        if success_mask_20 is not None:
            row["success_20"] = bool(success_mask_20[i])
        if success_mask_50 is not None:
            row["success_50"] = bool(success_mask_50[i])
        if success_mask_80 is not None:
            row["success_80"] = bool(success_mask_80[i])
        if success_mask_90 is not None:
            row["success_90"] = bool(success_mask_90[i])
        if success_mask_95 is not None:
            row["success_95"] = bool(success_mask_95[i])
        if success_mask_100 is not None:
            row["success_100"] = bool(success_mask_100[i])
        rows.append(row)
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir_path / f"metrics{suffix}.csv", index=False)

    # Summary (breaking change): always include both raw and normalized oracle stats;
    # include predictor stats when available.
    def _stats(arr: np.ndarray) -> Dict[str, float]:
        valid_arr = (
            arr[~np.isnan(arr)] if np.issubdtype(arr.dtype, np.floating) else arr
        )
        return {
            "mean": float(np.mean(valid_arr)) if len(valid_arr) else 0.0,
            "median": float(np.median(valid_arr)) if len(valid_arr) else 0.0,
            "std": float(np.std(valid_arr)) if len(valid_arr) else 0.0,
            "max": float(np.max(valid_arr)) if len(valid_arr) else 0.0,
        }

    def _stats_min(arr: np.ndarray) -> Dict[str, float]:
        """Stats including min (for RMSD where lower is better)."""
        valid_arr = (
            arr[~np.isnan(arr)] if np.issubdtype(arr.dtype, np.floating) else arr
        )
        stats = _stats(valid_arr)
        stats["min"] = float(np.min(valid_arr)) if len(valid_arr) else 0.0
        return stats

    oracle_stats = _stats(sel_oracle)

    summary = {
        "num_unique": int(len(set(sel_seqs))),
        "diversity": float(diversity),
        "oracle_fitness_mean": oracle_stats["mean"],
        "oracle_fitness_median": oracle_stats["median"],
        "oracle_fitness_std": oracle_stats["std"],
        "oracle_fitness_max": oracle_stats["max"],
        "novelty_mean": float(np.mean(novelty)),
        "novelty_median": float(np.median(novelty)),
    }

    if sel_pred is not None:
        pred_stats = _stats(sel_pred)
        summary.update(
            {
                "predictor_fitness_mean": pred_stats["mean"],
                "predictor_fitness_median": pred_stats["median"],
                "predictor_fitness_std": pred_stats["std"],
                "predictor_fitness_max": pred_stats["max"],
            }
        )

    if plddt_values is not None:
        plddt_stats = _stats(plddt_values)
        summary.update(
            {
                "plddt_mean": plddt_stats["mean"],
                "plddt_median": plddt_stats["median"],
                "plddt_std": plddt_stats["std"],
                "plddt_max": plddt_stats["max"],
            }
        )

    if rmsd_values is not None:
        rmsd_stats = _stats_min(rmsd_values)
        summary.update(
            {
                "rmsd_mean": rmsd_stats["mean"],
                "rmsd_median": rmsd_stats["median"],
                "rmsd_std": rmsd_stats["std"],
                "rmsd_min": rmsd_stats["min"],
            }
        )

    # Success metrics: count unique sequences with novelty > 0, plddt > 0.8 and oracle_score > threshold
    if plddt_values is not None and threshold_20 is not None:

        def _count_unique_successes(success_mask: np.ndarray) -> int:
            """Count unique sequences that satisfy the success criteria."""
            success_seqs = [
                sel_seqs[i] for i in range(len(sel_seqs)) if success_mask[i]
            ]
            return len(set(success_seqs))

        num_success_20 = _count_unique_successes(success_mask_20)
        num_success_50 = _count_unique_successes(success_mask_50)
        num_success_80 = _count_unique_successes(success_mask_80)
        num_success_90 = _count_unique_successes(success_mask_90)
        num_success_95 = _count_unique_successes(success_mask_95)
        num_success_100 = _count_unique_successes(success_mask_100)

        summary.update(
            {
                "success_threshold_20": threshold_20,
                "success_threshold_50": threshold_50,
                "success_threshold_80": threshold_80,
                "success_threshold_90": threshold_90,
                "success_threshold_95": threshold_95,
                "success_threshold_100": threshold_100,
                "num_unique_success_20": int(num_success_20),
                "num_unique_success_50": int(num_success_50),
                "num_unique_success_80": int(num_success_80),
                "num_unique_success_90": int(num_success_90),
                "num_unique_success_95": int(num_success_95),
                "num_unique_success_100": int(num_success_100),
            }
        )

    with open(out_dir_path / f"metrics_summary{suffix}.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    return summary


def _parse_mf_from_suffix(s: str) -> float:
    """Parse mask fraction from suffix like '_mf_0_20' -> 0.20."""
    try:
        parts = s.split("_mf_")
        if len(parts) < 2:
            return np.nan
        frac = parts[1]
        frac = frac.replace("_", ".")
        return float(frac)
    except Exception:
        return np.nan


def recompute_run_dir_metrics(
    run_dir: str,
    config_path: Optional[str] = None,
    mask_fractions: Optional[List[float]] = None,
) -> List[str]:
    """Recompute metrics for all sequence FASTA files under a generation run_dir.

    Behavior:
      - Scans for files named 'sequences*.fasta' in the run_dir.
      - For each FASTA, derives its suffix (e.g., '_mf_0_20') from the filename.
      - If mask_fractions is provided, only processes FASTA files matching those mask fractions.
      - Loads a base metrics config in priority order:
          1) config_path if provided
          2) <run_dir>/metrics.yaml if exists
          3) metrics_config_path referenced in <run_dir>/generation.yaml if exists
          4) minimal config using dataset_name from generation.yaml
      - Invokes compute_and_cache with appropriate 'fasta_suffix' and 'filename_suffix'.

    Args:
        run_dir: Directory containing sequence FASTA files
        config_path: Optional path to metrics YAML config
        mask_fractions: Optional list of mask fractions to process (e.g., [0.8, 1.0]).
                        If None, processes all FASTA files.

    Returns a list of absolute paths to the written metrics CSV files.
    """
    run_path = Path(run_dir).resolve()
    if not run_path.exists():
        raise FileNotFoundError(f"run_dir not found: {str(run_path)}")

    # Discover FASTA files
    fasta_files = sorted(run_path.glob("sequences*.fasta"))
    if len(fasta_files) == 0:
        raise FileNotFoundError(f"No sequences*.fasta files found in {str(run_path)}")

    # Load generation.yaml if present to infer dataset_name and a default metrics config path
    dataset_name: Optional[str] = None
    gen_cfg_metrics_path: Optional[str] = None
    gen_cfg_path = run_path / "generation.yaml"
    if gen_cfg_path.exists():
        try:
            with open(gen_cfg_path, "r") as f:
                gen_cfg = yaml.safe_load(f) or {}
            dataset_name = gen_cfg.get("dataset_name")
            gen_cfg_metrics_path = gen_cfg.get("metrics_config_path")
        except Exception:
            dataset_name = dataset_name or None
            gen_cfg_metrics_path = gen_cfg_metrics_path or None

    # Establish base metrics config
    base_cfg: Dict = {}
    loaded_cfg: Optional[Dict] = None
    # Priority 1: explicit config_path
    if config_path is not None:
        cfg_p = Path(config_path).resolve()
        if not cfg_p.exists():
            raise FileNotFoundError(f"Provided config_path not found: {str(cfg_p)}")
        with open(cfg_p, "r") as f:
            loaded_cfg = yaml.safe_load(f) or {}
    # Priority 2: run_dir/metrics.yaml
    elif (run_path / "metrics.yaml").exists():
        with open(run_path / "metrics.yaml", "r") as f:
            loaded_cfg = yaml.safe_load(f) or {}
    # Priority 3: referenced config in generation.yaml
    elif gen_cfg_metrics_path is not None:
        cfg_p = Path(str(gen_cfg_metrics_path)).resolve()
        if not cfg_p.exists():
            raise FileNotFoundError(
                f"Referenced metrics_config_path not found: {str(cfg_p)}"
            )
        with open(cfg_p, "r") as f:
            loaded_cfg = yaml.safe_load(f) or {}

    if loaded_cfg is not None:
        base_cfg.update(dict(loaded_cfg))

    # Ensure required fields in base_cfg
    if "dataset_name" not in base_cfg:
        if dataset_name is None:
            raise ValueError(
                "dataset_name missing; cannot infer from generation.yaml and not provided in config"
            )
        base_cfg["dataset_name"] = str(dataset_name)

    written_csvs: List[str] = []
    for fasta_path in fasta_files:
        name = fasta_path.stem  # e.g., 'sequences_mf_0_20' or 'sequences'
        if not name.startswith("sequences"):
            continue
        suffix = name[len("sequences") :]  # includes leading '_' or ''

        # Filter by mask fraction if specified
        if mask_fractions is not None:
            mf = _parse_mf_from_suffix(suffix)
            if np.isnan(mf):
                # If no mask fraction in suffix, treat as mf=1.0 (full sequence)
                mf = 1.0
            if mf not in mask_fractions:
                continue

        # Compose cfg for this FASTA
        cfg = dict(base_cfg)
        cfg["sample_dir"] = str(run_path)
        cfg["fasta_suffix"] = suffix
        cfg["filename_suffix"] = suffix

        # Persist resolved metrics config for provenance (overwrites per FASTA)
        try:
            with open(run_path / "metrics.yaml", "w") as f:
                yaml.safe_dump(cfg, f)
        except Exception:
            pass

        compute_and_cache(cfg, str(run_path))
        written_csvs.append(str(run_path / f"metrics{suffix}.csv"))

    return written_csvs


def main():
    parser = argparse.ArgumentParser(
        description="Compute metrics for all sequences*.fasta in a run directory"
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to metrics YAML config"
    )
    parser.add_argument(
        "--sample_dir", type=str, default=None, help="Run directory to process"
    )
    parser.add_argument(
        "--mask_fractions",
        type=float,
        nargs="+",
        default=None,
        help="Optional list of mask fractions to process (e.g., --mask_fractions 0.8 1.0). "
        "If not provided, processes all FASTA files.",
    )
    args = parser.parse_args()

    run_dir: Optional[str] = None
    if args.sample_dir:
        run_dir = args.sample_dir
    else:
        with open(args.config, "r") as f:
            cfg = yaml.safe_load(f) or {}
        run_dir = cfg.get("sample_dir")

    if not run_dir:
        raise ValueError(
            "sample_dir (run_dir) must be provided via config or --sample_dir"
        )

    logger.info(
        f"Computing metrics for {run_dir} with config {args.config} and mask fractions {args.mask_fractions}"
    )
    mask_fractions = args.mask_fractions
    written = recompute_run_dir_metrics(
        run_dir=str(run_dir),
        config_path=args.config,
        mask_fractions=mask_fractions,
    )
    logger.info(
        f"Recomputed metrics CSVs: {len(written)} files under {str(Path(str(run_dir)).resolve())}"
    )


if __name__ == "__main__":
    main()
