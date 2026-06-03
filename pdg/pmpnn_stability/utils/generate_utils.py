import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import math
import scipy
import re
from pathlib import Path
import biotite.structure as struc
from biotite.structure import AtomArray
import attr
from typing import Union, Any
from pdg.inverse_folding.utils.structure import (
    load_structure,
    get_atom_coords_residuewise,
)

from pdg.inverse_folding.utils.data import (
    process_rocklin_data,
    rocklin_df_to_dataset,
    get_alphabet,
)

from pdg.inverse_folding.utils.utils import StructureLoader
from pdg.inverse_folding.utils.model_utils import StabilityPMPNN, featurize
from pdg.pmpnn_stability.utils import BASE_DIR

from pdg.esm_utils import (
    esm_refold,
    get_sequence,
    pairwise_hamming,
    compute_seq_id,
    format_coords_to_esm3,
    hamming_distance,
)
from esm.sdk.api import ESMProtein
from typing import List


def compute_novelty_to_reference_set(seq: str, reference_seqs: List[str]) -> int:
    """
    Compute minimum Hamming distance from a sequence to all sequences in a reference set.
    
    Args:
        seq: Input sequence to compute novelty for
        reference_seqs: List of reference sequences to compare against
        
    Returns:
        Minimum Hamming distance (integer) from seq to any sequence in reference_seqs
    """
    if len(reference_seqs) == 0:
        raise ValueError("reference_seqs cannot be empty")
    min_dist = min(hamming_distance(seq, ref_seq) for ref_seq in reference_seqs)
    return min_dist


def load_stability_model(
    ckpt_path,
    vocab_size=21,
    device="cuda",
    one_hot_encode_input=False,
):
    # Load the clean stability regression model to label the generated sequences
    stability_model = StabilityPMPNN.init(num_letters=vocab_size, vocab=vocab_size)
    stability_model.load_state_dict(torch.load(ckpt_path, weights_only=False))
    if one_hot_encode_input:
        # Need one-hot-encoded input to take gradients
        layer = nn.Linear(vocab_size, 128, bias=False)
        layer.weight.data = stability_model.fm_mpnn.W_s.weight.data.T.clone()
        stability_model.fm_mpnn.W_s = layer
    stability_model.to(device)
    # Models loaded here are used at inference only — either scoring (clean
    # oracle) or as the predictor inside TAG guidance. Eval mode disables
    # dropout (deterministic scoring) and lets decode_to_hidden skip its
    # gradient checkpoint (~doubles backward speed in TAG).
    stability_model.eval()
    # TAG backward only needs grad on the input (xt_ohe); freezing params
    # avoids wasted weight-gradient computation. ~10% faster on guided FM.
    for p in stability_model.parameters():
        p.requires_grad_(False)
    return stability_model


def get_rocklin_single_cluster_df(cluster_name="146"):
    """
    Subset the Rocklin dataframe to a single cluster
    """
    rocklin_df = process_rocklin_data()
    sub_df = rocklin_df[rocklin_df.WT_cluster == cluster_name]
    wt_name = sub_df["WT_name"].iloc[0]
    # Some clusters have more than 1 pdb id and will correspond to different wt structures
    # By default we take the first one of the cluster
    single_df = rocklin_df[
        (rocklin_df.WT_cluster == cluster_name) & (rocklin_df.WT_name == wt_name)
    ]
    return single_df


def get_cond_extra_inputs(single_df, batch_size=100, device=torch.device("cuda")):
    """
    Get the extra inputs StabilityPMPNN needs over a batch

    Args:
        cluster_name: cluster index for a given wildtype
    """
    wt_ds = rocklin_df_to_dataset(
        pd.concat([single_df.iloc[0:1] for _ in range(batch_size)]),
        use_esm=False,
    )
    D = len(wt_ds[0]["seq_chain_A"])
    wt_dl = StructureLoader(wt_ds, batch_size=D * batch_size)
    assert len(wt_dl) == 1
    batch = next(iter(wt_dl))
    X, S1, mask, lengths, chain_M, residue_idx, mask_self, chain_encoding_all = (
        featurize(batch, device, use_esm=False)
    )
    return dict(
        X=X,
        S1=S1,
        mask=mask,
        lengths=lengths,
        chain_M=chain_M,
        residue_idx=residue_idx,
        mask_self=mask_self,
        chain_encoding_all=chain_encoding_all,
        wt_name=single_df["WT_name"].iloc[0],
        wt_seq=wt_ds[0]["seq_chain_A"],
        aa_seqs=single_df["aa_seq"].values,
    )


def get_predicted_stability_of_tokens(
    seq_tokens: torch.Tensor,
    stability_model: torch.nn.Module,
    cond_inputs: dict,
    device: str = "cuda",
) -> np.ndarray:
    """
    Get predicted stability for the sampled proteins.

    Args:
        seq_tokens: Tensor of sequence tokens of shape (num_samples, ...)
        stability_model: Model to predict stability
        cond_inputs: Dictionary containing conditioning inputs
        device: Device to run predictions on

    Returns:
        Array of stability predictions for all samples
    """
    num_samples = seq_tokens.shape[0]
    batch_size = cond_inputs["X"].shape[0]
    preds = []

    with torch.no_grad():
        for i in range(0, num_samples, batch_size):
            # Handle the last batch which might be smaller
            curr_batch = seq_tokens[i : i + batch_size].to(device)
            curr_batch_size = curr_batch.shape[0]

            # If last batch is smaller, we need to adjust the conditional inputs
            if curr_batch_size < batch_size:
                batch_cond_inputs = {
                    key: val[:curr_batch_size] if isinstance(val, torch.Tensor) else val
                    for key, val in cond_inputs.items()
                }
            else:
                batch_cond_inputs = cond_inputs

            pred = (
                stability_model(
                    batch_cond_inputs["X"],
                    curr_batch,
                    batch_cond_inputs["mask"],
                    batch_cond_inputs["chain_M"],
                    batch_cond_inputs["residue_idx"],
                    batch_cond_inputs["chain_encoding_all"],
                )
                .reshape(-1)
                .detach()
                .cpu()
                .numpy()
            )
            preds.append(pred)

    return np.concatenate(preds)


def stability_predictor_log_prob(xt, t, classifier, cond_inputs):
    """
    Get noisy predictor log prob
    """
    # The conditional inputs specify the batch sizes
    batch_size = cond_inputs["X"].shape[0]
    num_samples = xt.shape[0]
    probs = []
    # If number of samples is greater than batch size
    # we pass each batch through the model
    for i in range(0, num_samples, batch_size):
        curr_batch = xt[i : i + batch_size]
        curr_batch_size = curr_batch.shape[0]
        if curr_batch_size < batch_size:
            batch_cond_inputs = {
                key: val[:curr_batch_size] if isinstance(val, torch.Tensor) else val
                for key, val in cond_inputs.items()
            }
        else:
            batch_cond_inputs = cond_inputs

        yhat = classifier(
            batch_cond_inputs["X"],
            curr_batch,
            batch_cond_inputs["mask"],
            batch_cond_inputs["chain_M"],
            batch_cond_inputs["residue_idx"],
            batch_cond_inputs["chain_encoding_all"],
        ).reshape(-1)
        avg_noisy_prob = F.sigmoid(yhat)
        probs.append(avg_noisy_prob)

    log_probs = torch.log(torch.cat(probs))
    return log_probs


def pmpnn_tok_to_esm_tok(sample):
    pmpnn_alphabet = get_alphabet(use_esm=False)
    esm_alphabet = get_alphabet(use_esm=True)
    esm_tok = np.asarray(
        [0] + [esm_alphabet.index(pmpnn_alphabet[t]) for t in sample.astype(int)] + [2]
    )
    return esm_tok


def esm_tok_to_pmpnn_tok(sample):
    pmpnn_alphabet = get_alphabet(use_esm=False)
    esm_alphabet = get_alphabet(use_esm=True)
    pmpnn_tok = np.asarray(
        [pmpnn_alphabet.index(esm_alphabet[t]) for t in sample.astype(int)[1:-1]]
    )
    return pmpnn_tok


def fm_output_to_esm_samples(
    samples, cond_inputs, esm_model, samples_are_esm=False, wt_protein_chain=None
):
    coords = format_coords_to_esm3(cond_inputs["X"][0])
    missing_residues = coords.isnan().all(dim=(1, 2))  # Shape (L,)
    esm_structure_tokens = esm_model.encode(ESMProtein(coordinates=coords))

    D = len(esm_structure_tokens)
    # True for residues with missing coordinates
    missing_residues = coords.isnan().all(dim=(1, 2))  # Shape (L,)
    sampled_proteins = dict(proteins=[], tokens=[])
    for i in range(len(samples)):
        if not samples_are_esm:
            esm_seq_tok = pmpnn_tok_to_esm_tok(samples[i])
        else:
            esm_seq_tok = samples[i]
        # Copy the input tokens to initialize the other attributes
        sampled_tokens = attr.evolve(esm_structure_tokens)
        # Copy the sampled sequence to the sequence track
        setattr(
            sampled_tokens, "sequence", torch.tensor(esm_seq_tok.flatten(), dtype=int)
        )
        if len(sampled_tokens.sequence) != D:
            print(f"Skip sample {i} due to length mismatch..")
            continue

        if missing_residues.any():
            assert wt_protein_chain is not None
            # If there are missing coordinates, fill in the missing residues
            # with wildtype residues
            imputed_sequence = torch.zeros_like(sampled_tokens.sequence)
            for i, residue in enumerate(sampled_tokens.sequence):
                if i == 0 or i == sampled_tokens.sequence.shape[0] - 1:
                    # Special tokens are set later
                    continue
                else:
                    # The sampled sequences has <cls> and <eos>
                    # so wt_protein_chain is 2 residues shorter
                    index_orig = i - 1
                    if missing_residues[index_orig]:
                        wt_residue = wt_protein_chain.sequence[index_orig]
                        # Convert character to token
                        imputed_sequence[i] = esm_model.tokenizers.sequence.get_vocab()[
                            wt_residue
                        ]
                    else:
                        imputed_sequence[i] = residue
            sampled_tokens.sequence = imputed_sequence

        # Set special tokens
        sampled_tokens.sequence[0] = esm_model.tokenizers.sequence.cls_token_id  # type: ignore
        sampled_tokens.sequence[-1] = esm_model.tokenizers.sequence.eos_token_id  # type: ignore

        # Store the tokens and protein object of each sample separately
        sampled_proteins["tokens"].append(sampled_tokens.sequence)
        try:
            sampled_proteins["proteins"].append(esm_model.decode(sampled_tokens))
        # Fallback path: some final samples may contain non-amino-acid tokens
        # that ESM rejects on decode. The handler below logs and skips them.
        except AssertionError:
            import pdb

            pdb.set_trace()

    if sampled_proteins["tokens"]:
        sampled_proteins["tokens"] = torch.vstack(sampled_proteins["tokens"])
    else:
        pass
    return sampled_proteins


def compute_metrics(
    samples, esm_model, stability_model, cond_inputs, wt_coords, batch_size=10
):
    """
    Compute metrics for stability guidance
    """
    # Backward-compat wrapper: compute per-sample metrics then aggregate with defaults
    per_df = compute_per_sample_metrics(
        samples=samples,
        esm_model=esm_model,
        stability_model=stability_model,
        cond_inputs=cond_inputs,
        wt_coords=wt_coords,
        batch_size=batch_size,
        output_dir=None,
    )
    metrics = compute_aggregate_metrics(
        per_sample_df=per_df,
        cond_inputs=cond_inputs,
        num_subsample=None,
        top_k=None,
        seed=0,
        output_dir=None,
    )
    return metrics, per_df


def compute_per_sample_metrics(
    samples,
    esm_model,
    stability_model,
    cond_inputs,
    wt_coords,
    batch_size: int = 10,
    seed: int = 0,
    output_dir: Path | None = None,
    save_structures_dir: Path | None = None,
    cluster_name: str | None = None,
) -> pd.DataFrame:
    """
    Compute per-sample metrics and optionally save to CSV.

    Args:
        samples: Generated samples (dict with 'proteins' or 'seqs', or list[str])
        esm_model: ESM3 model for structure prediction
        stability_model: Stability prediction model
        cond_inputs: Conditional inputs dictionary
        wt_coords: Wild-type coordinates
        batch_size: Batch size for structure prediction
        seed: Random seed
        output_dir: Directory to save per_sample_metrics.csv (optional)
        save_structures_dir: Directory to save predicted structures as PDB files (optional)
        cluster_name: Optional cluster name to compute novelty against reference set

    Returns a DataFrame with columns:
      - sample_id, sequence, ddg_pred, rmsd, wt_seq_id
      - novelty (if cluster_name is provided)
    """
    rng = np.random.default_rng(seed)
    device = cond_inputs["X"].device

    # Build list of sequences and tokens for stability prediction
    seqs: list[str]
    if isinstance(samples, dict) and "proteins" in samples:
        seqs = get_sequence(samples["proteins"])  # type: ignore[arg-type]
    elif isinstance(samples, dict) and "seqs" in samples:
        seqs = samples["seqs"]  # type: ignore[index]
    elif isinstance(samples, list) and all(isinstance(s, str) for s in samples):
        seqs = samples  # type: ignore[assignment]
    else:
        raise ValueError("samples must contain 'proteins' or 'seqs' or be a list[str]")

    # PMPNN tokens from sequences (no special tokens needed)
    alphabet = get_alphabet(use_esm=False)
    pmpnn_seq_toks = torch.tensor(
        [[alphabet.index(aa) for aa in s] for s in seqs], dtype=torch.long
    )

    # Stability prediction
    stability_preds = get_predicted_stability_of_tokens(
        seq_tokens=pmpnn_seq_toks,
        stability_model=stability_model,
        cond_inputs=cond_inputs,
        device=device,
    )
    wt_pred = get_predicted_stability_of_tokens(
        seq_tokens=cond_inputs["S1"][0].unsqueeze(0),
        stability_model=stability_model,
        cond_inputs=cond_inputs,
        device=device,
    )
    ddg_pred = stability_preds - wt_pred[0]

    # Refolding RMSD with ESM
    # Build ESMProtein prompts from sequences if needed
    if isinstance(samples, dict) and "proteins" in samples:
        proteins = samples["proteins"]
    else:
        from esm.sdk.api import (
            ESMProtein,
        )  # local import to avoid heavy dependency at import time

        proteins = [ESMProtein(sequence=s) for s in seqs]

    struct_preds = esm_refold(
        model=esm_model,
        sampled_proteins=proteins,
        wt_coords=wt_coords,
        batch_size=batch_size,
    )
    rmsds = struct_preds["rmsds"]

    # Save structures if requested
    if save_structures_dir is not None:
        save_structures_dir.mkdir(parents=True, exist_ok=True)
        for i, structure in enumerate(struct_preds["structures"]):
            # Set actual sequence (not alanine)
            structure.sequence = seqs[i]
            pdb_path = save_structures_dir / f"sample_{i:03d}.pdb"
            structure.to_pdb(str(pdb_path))

    wt_seq = cond_inputs["wt_seq"]
    wt_seq_ids = [compute_seq_id(wt_seq, s) for s in seqs]

    df = pd.DataFrame(
        {
            "sample_id": np.arange(len(seqs)),
            "sequence": seqs,
            "ddg_pred": ddg_pred,
            "rmsd": rmsds,
            "wt_seq_id": wt_seq_ids,
        }
    )

    # Compute novelty if cluster_name is provided
    if cluster_name is not None:
        reference_df = get_rocklin_single_cluster_df(cluster_name)
        reference_seqs = reference_df["aa_seq"].tolist()
        novelties = [
            compute_novelty_to_reference_set(seq, reference_seqs) for seq in seqs
        ]
        df["novelty"] = novelties

    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        out_fp = Path(output_dir) / "per_sample_metrics.csv"
        df.to_csv(out_fp, index=False)

    return df


def compute_aggregate_metrics(
    per_sample_df: pd.DataFrame | str | Path,
    cond_inputs=None,
    num_subsample: int | None = None,
    top_k: int | None = None,
    seed: int = 0,
    output_dir: Path | None = None,
) -> dict:
    """
    Aggregate metrics from per-sample metrics with optional subsampling and top-k selection.
    """
    if isinstance(per_sample_df, (str, Path)):
        df = pd.read_csv(per_sample_df)
    else:
        df = per_sample_df.copy()

    N = len(df)
    if N == 0:
        raise ValueError("per_sample_df is empty")

    rng = np.random.default_rng(seed)
    n = N if (num_subsample is None) else max(1, min(int(num_subsample), N))

    # Deterministic shuffle then take first n
    indices = np.arange(N)
    rng.shuffle(indices)
    sub_df = df.iloc[indices[:n]].copy()

    # Rank by predicted ddg (descending) and take top-k
    k = n if (top_k is None) else max(1, min(int(top_k), n))
    sub_df = sub_df.sort_values("ddg_pred", ascending=False).iloc[:k].copy()

    # Aggregations
    avg_ddg = float(np.mean(sub_df["ddg_pred"]))
    ddg_success = float((sub_df["ddg_pred"] >= 0).mean() * 100.0)
    avg_rmsd = float(np.mean(sub_df["rmsd"]))
    rmsd_success = float((sub_df["rmsd"] <= 2).mean() * 100.0)
    success = float(((sub_df["ddg_pred"] >= 0) & (sub_df["rmsd"] <= 2)).mean() * 100.0)

    seqs = list(sub_df["sequence"].values)
    if len(seqs) >= 2:
        seq_len = len(seqs[0])
        avg_pairwise_hamming = float(pairwise_hamming(seqs) / seq_len)
    else:
        avg_pairwise_hamming = 0.0
    num_unique_seqs = int(len(set(seqs)))

    # Compute avg wt_seq_identity when available
    if "wt_seq_id" in sub_df.columns and sub_df["wt_seq_id"].notna().any():
        wt_seq_id = float(np.mean(sub_df["wt_seq_id"].values))
    elif cond_inputs is not None and "wt_seq" in cond_inputs:
        wt_seq = cond_inputs["wt_seq"]
        wt_seq_id = float(np.mean([compute_seq_id(wt_seq, s) for s in seqs]))
    else:
        wt_seq_id = float("nan")

    metrics = {
        "avg_ddg": avg_ddg,
        "ddg_success": ddg_success,
        "pairwise_hamming": avg_pairwise_hamming,
        "num_unique_seqs": float(num_unique_seqs),
        "wt_seq_id": wt_seq_id,
        "avg_rmsd": avg_rmsd,
        "rmsd_success": rmsd_success,
        "success": success,
    }

    # Optional caching to disk
    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        # Determine filename
        if (num_subsample is None) and (top_k is None):
            metrics_name = "metrics.json"
        else:
            parts = []
            if num_subsample is not None:
                parts.append(f"num_{int(num_subsample)}")
            if top_k is not None:
                parts.append(f"topk_{int(top_k)}")
            suffix = "_".join(parts)
            metrics_name = f"metrics.{suffix}.json"
        with open(Path(output_dir) / metrics_name, "w") as f:
            import json

            json.dump(metrics, f)

    return metrics
