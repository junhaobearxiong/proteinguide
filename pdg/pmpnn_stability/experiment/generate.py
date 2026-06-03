"""
Sample from the stability guided inverse folding model
"""

import argparse
from typing import Callable, Optional
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from Bio import SeqIO
import json
from datetime import datetime, timezone
import sys
import warnings
from pdg.inverse_folding.utils.protein_mpnn_utils import (
    ProteinMPNN,
    gather_nodes,
    cat_neighbors_nodes,
)
from pdg.pmpnn_stability.utils import BASE_DIR

warnings.simplefilter(action="ignore", category=FutureWarning)


import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from pdg.pmpnn_stability.utils.generate_utils import (
    get_rocklin_single_cluster_df,
    get_cond_extra_inputs,
    load_stability_model,
    fm_output_to_esm_samples,
    compute_per_sample_metrics,
    compute_aggregate_metrics,
)
from pdg.utils.fm_utils import flow_matching_sampling, tag_log_ratio
from pdg.esm_utils import format_coords_to_esm3, read_fasta
from pdg.fold_class.utils.globals import ESM_LOGIN_TOKEN

from huggingface_hub import login
from esm.models.esm3 import ESM3


def save_experiment_config(
    args: argparse.Namespace, output_dir: Path, overwrite: bool = False
) -> None:
    """
    Save the experiment configuration (all CLI args) alongside outputs.

    Writes a `config.json` into `output_dir`. If it already exists it is left
    unchanged (preserve provenance when a run is skipped) UNLESS ``overwrite`` is
    set — which it must be on a forced rerun, so the config reflects the run that
    actually produced the current outputs.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config.json"
    if config_path.exists() and not overwrite:
        return

    payload = {
        "args": vars(args),
        "argv": sys.argv,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
    }
    with open(config_path, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cluster", type=str, default="146")
    parser.add_argument(
        "--base_sampler",
        type=str,
        choices=["fm", "ar"],
        default="fm",
        help="Base sampler held fixed across all methods in a comparison set: "
        "'fm' = masked flow-matching via Euler integration; "
        "'ar' = ProteinMPNN's default cached autoregressive decoder.",
    )
    parser.add_argument(
        "--guided",
        action="store_true",
        help="Apply TAG stability guidance (ProteinGuide). Without it the run is an "
        "unguided baseline (or FT when --sft_weights_path is given).",
    )
    parser.add_argument("--x1_temp", type=float, default=0.1)
    parser.add_argument("--guide_temp", type=float, default=1.0)
    parser.add_argument("--stochasticity", type=float, default=0.0)
    parser.add_argument(
        "--dt",
        type=float,
        default=None,
        help="Euler step for the FM sampler. Default (None) uses dt=1/L (L steps, "
        "L=protein length). Ignored by the AR sampler.",
    )
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Global RNG seed for reproducible generation (torch/cuda/numpy).",
    )
    parser.add_argument("--predictor_weights", type=str, default=None)
    parser.add_argument("--use_tag", action="store_true")
    parser.add_argument(
        "--compile_predictor",
        action="store_true",
        help="torch.compile the noisy-predictor decoder (speed only; adds a "
        "one-time ~30s compile, numerically faithful). Off by default.",
    )
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="Enable guided-sampling speedups: TF32 matmuls + compiled predictor "
        "decoder + bf16 autocast. Faster but changes numerics slightly (validate "
        "success rate vs unoptimized). Scoring stays fp32.",
    )
    parser.add_argument("--output_dir_suffix", type=str, default="")
    parser.add_argument("--no_write_output", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--experiment_name", type=str, default="default")
    parser.add_argument("--num_replicates", type=int, default=1)
    parser.add_argument(
        "--sft_weights_path",
        type=str,
        default=None,
        help="Path to fine-tuned (FT/SFT) ProteinMPNN weights. When set (and "
        "--guided is off), the run is the FT baseline.",
    )
    parser.add_argument("--force_rerun", action="store_true")
    parser.add_argument(
        "--save_structures",
        action="store_true",
        help="Save ESM predicted structures as PDB files",
    )
    parser.add_argument(
        "--recompute_metrics",
        action="store_true",
        help="Recompute metrics from existing sequences.fa file",
    )
    parser.add_argument(
        "--tag_cache_steps",
        type=int,
        default=1,
        help="AR-guided only: reuse the TAG gradient for N decoded positions "
        "between recomputes (a predictor-side speedup for AR timing; see the "
        "README Timing note). Default 1 = recompute every step. Ignored by FM.",
    )
    args = parser.parse_args()
    return args


def load_pmpnn(device, model_name="v_48_020", model_weights_path=None):
    """
    Loads the PMPNN model for sampling

    Args:
        device: Device to load model on
        model_name: Name of pretrained model (used if model_weights_path is None)
        model_weights_path: Path to custom model weights (e.g., SFT checkpoint)
    """
    if model_weights_path is None:
        # Use default pretrained weights
        pmpnn_model_weight_dir = BASE_DIR / "pretrained_weights" / "pmpnn_weights"
        model_weights_path = pmpnn_model_weight_dir / (model_name + ".pt")
    else:
        # Use custom weights path
        model_weights_path = Path(model_weights_path)

    hidden_dim = 128
    num_layers = 3
    checkpoint = torch.load(model_weights_path, map_location=device, weights_only=False)

    # Handle different checkpoint formats
    if "state_dict" in checkpoint:
        # PyTorch Lightning checkpoint format
        state_dict = checkpoint["state_dict"]
        # Extract model state dict (remove "model." prefix if present)
        model_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith("model."):
                model_state_dict[key[6:]] = value  # Remove "model." prefix
            else:
                model_state_dict[key] = value

        # For Lightning checkpoints, use default k_neighbors value
        k_neighbors = 48  # This should match the value used during SFT training

    elif "model_state_dict" in checkpoint:
        # Original ProteinMPNN checkpoint format
        model_state_dict = checkpoint["model_state_dict"]
        k_neighbors = checkpoint.get("num_edges", 48)  # Use default if not found

    else:
        # Direct state dict (fallback)
        model_state_dict = checkpoint
        k_neighbors = 48

    model = ProteinMPNN(
        ca_only=False,
        num_letters=21,
        node_features=hidden_dim,
        edge_features=hidden_dim,
        hidden_dim=hidden_dim,
        num_encoder_layers=num_layers,
        num_decoder_layers=num_layers,
        augment_eps=0.0,
        k_neighbors=k_neighbors,
    )
    model.to(device)
    model.load_state_dict(model_state_dict)
    model.eval()
    # Inference-only: no backward, so weight grads are pure waste (saves a few
    # percent on forward via autograd bookkeeping). Same treatment as the
    # stability/noisy classifier in load_stability_model.
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_pmpnn_training(device, model_name="v_48_020", backbone_noise=0.2, dropout=0.1):
    """
    Loads the PMPNN model for training
    """
    pmpnn_model_weight_dir = BASE_DIR / "pretrained_weights" / "pmpnn_weights"
    model_weights_path = pmpnn_model_weight_dir / (model_name + ".pt")

    hidden_dim = 128
    num_layers = 3
    checkpoint = torch.load(model_weights_path, map_location=device, weights_only=False)

    model = ProteinMPNN(
        ca_only=False,
        num_letters=21,
        node_features=hidden_dim,
        edge_features=hidden_dim,
        hidden_dim=hidden_dim,
        num_encoder_layers=num_layers,
        num_decoder_layers=num_layers,
        augment_eps=backbone_noise,
        dropout=dropout,
        k_neighbors=checkpoint["num_edges"],
    )
    model.to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.train()
    return model


def method_label(args) -> str:
    """Method within a comparison set: 'guided', 'ft' (fine-tuned), or 'unguided'."""
    if args.guided:
        return "guided"
    if args.sft_weights_path is not None:
        return "ft"
    return "unguided"


def get_output_dir_name(args, replicate_num=None):
    """Build output dir name as ``{base_sampler}-{method}-<params>``.

    Examples:
        fm-guided-x1_temp_0.1-guide_temp_0.01-steps_60
        fm-unguided-x1_temp_0.1-steps_60
        ar-guided-x1_temp_0.1-guide_temp_0.01
        ar-unguided-x1_temp_0.1
    """
    parts = [f"{args.base_sampler}-{method_label(args)}", f"x1_temp_{args.x1_temp}"]
    if args.guided:
        parts.append(f"guide_temp_{args.guide_temp}")
    if args.base_sampler == "fm":
        # Number of Euler steps (= L when dt=1/L). args.dt is resolved before this.
        parts.append(f"steps_{int(round(1.0 / args.dt))}")
        if int(args.stochasticity) != 0:
            parts.append(f"stochasticity_{int(args.stochasticity)}")

    output_dir_name = "-".join(parts)

    if args.num_replicates > 1 and replicate_num is not None:
        output_dir_name += f"-replicate_{replicate_num+1}"

    if args.output_dir_suffix:
        output_dir_name += f"-suffix_{args.output_dir_suffix}"

    return output_dir_name


def check_output_files(output_dir):
    """Check if output files already exist."""
    metrics_file = output_dir / "metrics.json"
    sequences_file = output_dir / "sequences.fa"
    return metrics_file.exists() and sequences_file.exists()


def save_sequences(output_dir, samples):
    """Save sequences to output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    seqs = [x.sequence for x in samples["proteins"]]
    output_path = output_dir / "sequences.fa"
    SeqIO.write(
        [SeqRecord(Seq(s), id=f"sample_{i}") for i, s in enumerate(seqs)],
        output_path,
        "fasta",
    )


def get_predictor_log_prob(noisy_stability_model, cond_inputs, compile_decoder=False):
    with torch.no_grad():
        h_V, h_E, E_idx, mask_attend = noisy_stability_model.encode_structure(
            cond_inputs["X"],
            cond_inputs["mask"],
            cond_inputs["chain_M"],
            cond_inputs["residue_idx"],
            cond_inputs["chain_encoding_all"],
        )

        _mask = cond_inputs["mask"]
        _chain_M = cond_inputs["chain_M"]

        def _bcast(t, B):
            if t.shape[0] == B:
                return t
            return t[0:1].expand(B, *t.shape[1:])

        # Optionally compile just the inner decoder (the GPU-heavy graph
        # message-passing). Compiled once here (cached by input shape, reused
        # across Euler-step calls), NOT per call. Compiling the full .decode()
        # doesn't help — the surrounding mean+lin1+lin2+sigmoid+log have
        # CPU-side overhead that fights compile. ~17% faster on the predictor
        # TAG call beyond no-grad params, but adds a one-time ~30s compile and
        # is off by default (opt-in via --compile_predictor) so default
        # generation stays compile-free and reproducible. Numerically faithful
        # either way (no sampling-distribution change).
        decode_to_hidden = noisy_stability_model.decode_to_hidden
        if compile_decoder:
            decode_to_hidden = torch.compile(
                decode_to_hidden, mode="default", dynamic=False,
            )

        def predictor_log_prob(xt, t, save_logits=False, **_):
            B = xt.shape[0]
            h = decode_to_hidden(
                _bcast(h_V, B), _bcast(h_E, B), _bcast(E_idx, B),
                xt, _bcast(mask_attend, B), _bcast(_mask, B), _bcast(_chain_M, B),
            )
            h_G = h.mean(dim=1)
            h_G = noisy_stability_model.act(noisy_stability_model.lin1(h_G))
            h_G = noisy_stability_model.lin2(h_G)
            return torch.log(F.sigmoid(h_G))

        return predictor_log_prob


def encode_structure_pmpnn(protein_mpnn, X, mask, residue_idx, chain_encoding_all):
    """Get structure encoding of PMPNN"""
    # Prepare node and edge embeddings
    E, E_idx = protein_mpnn.features(X, mask, residue_idx, chain_encoding_all)
    h_V = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=E.device)
    h_E = protein_mpnn.W_e(E)

    # Encoder is unmasked self-attention
    mask_attend = gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
    mask_attend = mask.unsqueeze(-1) * mask_attend
    for layer in protein_mpnn.encoder_layers:
        h_V, h_E = layer(h_V, h_E, E_idx, mask, mask_attend)
    return h_V, h_E, E_idx, mask_attend


def decode_logits_pmpnn(
    protein_mpnn, S, h_V, h_E, E_idx, mask, mask_attend, chain_M,
    mask_idx=20, h_EXV_encoder=None,
):
    """
    Given a partially masked sequence, return the logits for each position
    provided by ProtienMPNN assuming the decoded amino acids are decoded
    in left->right order

    Args:
        protein_mpnn: ProteinMPNN module
        S: Tensor of sequence tokens of shape (B, L)
        h_V: Tensor of hidden vector embeddings of shape (B, L, H)
        h_E: Tensor of hidden edge embeddings of shape (B, L, K, H)
        E_idx: Tensor of graph edges of shape (B, L, K)
        mask: Tensor that will mask out positions of shape (B, L)
        mask_attend: Tensor that will mask out positions to attend to of shape (B, L, K)
        chain_M: Tensor taht will mask out positions of shape (B, L)
        mask_idx: Integer of the sequence index for a mask token
        h_EXV_encoder: Optional precomputed encoder-derived neighbor tensor of shape
            (B, L, K, 3H). When sampling iteratively (e.g. flow matching), this
            depends only on the structure (h_V, h_E, E_idx) which is constant
            across steps; precomputing once and reusing matches what PMPNN's
            autoregressive .sample does (it hoists h_EX_encoder/h_EXV_encoder
            out of its per-position loop).

    Returns:
        Tensor of logits per position of shape (B, L, A)
    """
    device = S.device
    h_S = protein_mpnn.W_s(S)
    h_ES = cat_neighbors_nodes(h_S, h_E, E_idx)

    # Build encoder embeddings (only if not provided; these are constant across
    # iterative-sampling steps since they depend only on h_V, h_E, E_idx).
    if h_EXV_encoder is None:
        h_EX_encoder = cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
        h_EXV_encoder = cat_neighbors_nodes(h_V, h_EX_encoder, E_idx)

    chain_M = chain_M * mask

    B, L = chain_M.shape

    decoding_order = torch.argsort(
        torch.arange(L, device=E_idx.device).repeat(B, 1) + (100000 * (S == mask_idx))
    )

    mask_size = E_idx.shape[1]
    permutation_matrix_reverse = F.one_hot(
        decoding_order, num_classes=mask_size
    ).float()
    order_mask_backward = torch.einsum(
        "ij, biq, bjp->bqp",
        (1 - torch.triu(torch.ones(mask_size, mask_size, device=device))),
        permutation_matrix_reverse,
        permutation_matrix_reverse,
    )
    mask_attend = torch.gather(order_mask_backward, 2, E_idx).unsqueeze(-1)
    B, L, K = E_idx.shape

    # don't attend to sequence info for masked states
    mask_attend *= (gather_nodes(S.unsqueeze(-1), E_idx) != mask_idx).to(torch.float)

    mask_1D = mask.view([mask.size(0), mask.size(1), 1, 1])
    mask_bw = mask_1D * mask_attend
    mask_fw = mask_1D * (1.0 - mask_attend)

    h_EXV_encoder_fw = mask_fw * h_EXV_encoder
    for layer in protein_mpnn.decoder_layers:
        # Masked positions attend to encoder information, unmasked see.
        h_ESV = cat_neighbors_nodes(h_V, h_ES, E_idx)
        h_ESV = mask_bw * h_ESV + h_EXV_encoder_fw
        h_V = layer(h_V, h_ESV, mask)

    logits = protein_mpnn.W_out(h_V)
    return logits


# ---------------------------------------------------------------------------
# Autoregressive (AR) sampling, with optional TAG guidance.
#
# protein_mpnn_sample / _sample_batch follow ProteinMPNN.sample
# (pdg/inverse_folding/utils/protein_mpnn_utils.py) — the encoder, the random
# decoding_order + causal masks, and the cached per-position decode (h_V_stack/
# h_S) are PMPNN's. We add a single unguided/guided path and the per-position
# TAG reweighting (see pdg.utils.fm_utils.tag_log_ratio), and drop PMPNN's
# pssm/omit/bias options (unused here). tag_cache_steps is an optional
# predictor-side speedup for AR timing only (reuse the TAG gradient across a few
# steps); see the README "Timing" note.
# ---------------------------------------------------------------------------


@torch.no_grad()
def protein_mpnn_sample(
    model,
    cond_inputs: dict,
    num_samples: int,
    batch_size: int = 100,
    x1_temp: float = 0.1,
    predictor_log_prob: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    guide_temp: float = 0.01,
    tag_cache_steps: int = 1,
    num_letters: int = 21,
    mask_idx: int = 20,
    log_ratio_cutoff: float = 80.0,
) -> np.ndarray:
    """Sample sequences from ProteinMPNN's cached AR decoder.

    Unguided when ``predictor_log_prob`` is None; otherwise per-position
    TAG-guided. Returns an ``np.ndarray`` of shape ``(num_samples, L)`` with
    integer token ids, matching ``flow_matching_sampling`` so it flows unchanged
    into ``fm_output_to_esm_samples``.

    Args:
        model: ProteinMPNN generative model (eval mode, no grad on params).
        cond_inputs: Dict from ``get_cond_extra_inputs`` (X, mask, chain_M, S1,
            residue_idx, chain_encoding_all), batch dim == batch_size.
        x1_temp: Temperature on ProteinMPNN's next-token logits.
        predictor_log_prob: Optional TAG predictor ``(xt_ohe: (B,D,S), t) -> (B,)``
            returning log p(y|x), differentiable in the one-hot input. Build once
            with ``get_predictor_log_prob`` so the structure encoder is cached.
        guide_temp: Guidance temperature (1/gamma); lower = stronger guidance.
        tag_cache_steps: Reuse the TAG gradient for N positions between recomputes
            (predictor-side speedup for AR timing; default 1 = every step).
    """
    device = cond_inputs["X"].device
    X = cond_inputs["X"]
    mask = cond_inputs["mask"]
    chain_M = cond_inputs["chain_M"]
    S_true = cond_inputs["S1"]
    residue_idx = cond_inputs["residue_idx"]
    chain_encoding_all = cond_inputs["chain_encoding_all"]

    if batch_size > num_samples:
        batch_size = num_samples

    # Index over amino-acid tokens only (everything except the mask/X token).
    valid_tokens = torch.arange(num_letters, device=device) != mask_idx  # (S,)

    all_S = []
    n_done = 0
    while n_done < num_samples:
        B = min(batch_size, num_samples - n_done)
        S = _sample_batch(
            model=model,
            X=X[:B],
            mask=mask[:B],
            chain_M=chain_M[:B],
            S_true=S_true[:B],
            residue_idx=residue_idx[:B],
            chain_encoding_all=chain_encoding_all[:B],
            x1_temp=x1_temp,
            num_letters=num_letters,
            mask_idx=mask_idx,
            valid_tokens=valid_tokens,
            predictor_log_prob=predictor_log_prob,
            guide_temp=guide_temp,
            tag_cache_steps=tag_cache_steps,
            log_ratio_cutoff=log_ratio_cutoff,
        )
        all_S.append(S.cpu().numpy())
        n_done += B

    return np.vstack(all_S)[:num_samples]


def _sample_batch(
    model,
    X,
    mask,
    chain_M,
    S_true,
    residue_idx,
    chain_encoding_all,
    x1_temp,
    num_letters,
    mask_idx,
    valid_tokens,
    predictor_log_prob=None,
    guide_temp=0.01,
    tag_cache_steps=1,
    log_ratio_cutoff=80.0,
) -> torch.Tensor:
    """One AR batch via ProteinMPNN's cached decoder, with an optional TAG hook.

    Mirrors ``ProteinMPNN.sample``: encode once, draw a random decoding order
    with causal masks over it, then decode one position per step reusing the
    cached ``h_V_stack``/``h_S``. If ``predictor_log_prob`` is given, each
    designable position's next-token logits get the TAG reweighting before
    sampling.
    """
    device = X.device
    guided = predictor_log_prob is not None

    # ---- Encoder: unmasked self-attention ----
    E, E_idx = model.features(X, mask, residue_idx, chain_encoding_all)
    h_V = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=device)
    h_E = model.W_e(E)
    mask_attend = gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
    mask_attend = mask.unsqueeze(-1) * mask_attend
    for layer in model.encoder_layers:
        h_V, h_E = layer(h_V, h_E, E_idx, mask, mask_attend)

    # ---- Random decoding order + causal masks over that order ----
    chain_mask = chain_M * mask  # designable positions
    randn = torch.randn(chain_mask.shape, device=device)
    decoding_order = torch.argsort((chain_mask + 0.0001) * torch.abs(randn))
    mask_size = E_idx.shape[1]
    perm = F.one_hot(decoding_order, num_classes=mask_size).float()
    order_mask_backward = torch.einsum(
        "ij, biq, bjp->bqp",
        (1 - torch.triu(torch.ones(mask_size, mask_size, device=device))),
        perm,
        perm,
    )
    mask_attend = torch.gather(order_mask_backward, 2, E_idx).unsqueeze(-1)
    mask_1D = mask.view([mask.size(0), mask.size(1), 1, 1])
    mask_bw = mask_1D * mask_attend
    mask_fw = mask_1D * (1.0 - mask_attend)

    N_batch, N_nodes = X.size(0), X.size(1)
    h_S = torch.zeros_like(h_V)
    S = torch.zeros((N_batch, N_nodes), dtype=torch.int64, device=device)
    h_V_stack = [h_V] + [torch.zeros_like(h_V) for _ in range(len(model.decoder_layers))]

    h_EX_encoder = cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
    h_EXV_encoder = cat_neighbors_nodes(h_V, h_EX_encoder, E_idx)
    h_EXV_encoder_fw = mask_fw * h_EXV_encoder

    # Partially-decoded sequence shown to the predictor: decoded positions hold
    # their sampled token, current/not-yet-decoded positions hold mask_idx.
    xt = torch.full((N_batch, N_nodes), mask_idx, dtype=torch.int64, device=device)
    cached_log_ratio = None  # last (B, D, S) TAG gradient (for tag_cache_steps > 1)
    g_step = 0  # count of guided steps taken (drives the stride schedule)

    for t_ in range(N_nodes):
        t = decoding_order[:, t_]  # (B,)
        mask_gathered = torch.gather(mask, 1, t[:, None])  # (B, 1)

        if (mask_gathered == 0).all():
            # Padded / missing positions: copy ground truth, no decode.
            S_t = torch.gather(S_true, 1, t[:, None])
        else:
            # ---- Cached per-position decode (ProteinMPNN.sample) ----
            E_idx_t = torch.gather(
                E_idx, 1, t[:, None, None].repeat(1, 1, E_idx.shape[-1])
            )
            h_E_t = torch.gather(
                h_E, 1, t[:, None, None, None].repeat(1, 1, h_E.shape[-2], h_E.shape[-1])
            )
            h_ES_t = cat_neighbors_nodes(h_S, h_E_t, E_idx_t)
            h_EXV_encoder_t = torch.gather(
                h_EXV_encoder_fw,
                1,
                t[:, None, None, None].repeat(
                    1, 1, h_EXV_encoder_fw.shape[-2], h_EXV_encoder_fw.shape[-1]
                ),
            )
            mask_t = torch.gather(mask, 1, t[:, None])
            for l, layer in enumerate(model.decoder_layers):
                h_ESV_decoder_t = cat_neighbors_nodes(h_V_stack[l], h_ES_t, E_idx_t)
                h_V_t = torch.gather(
                    h_V_stack[l], 1, t[:, None, None].repeat(1, 1, h_V_stack[l].shape[-1])
                )
                h_ESV_t = (
                    torch.gather(
                        mask_bw,
                        1,
                        t[:, None, None, None].repeat(
                            1, 1, mask_bw.shape[-2], mask_bw.shape[-1]
                        ),
                    )
                    * h_ESV_decoder_t
                    + h_EXV_encoder_t
                )
                h_V_stack[l + 1].scatter_(
                    1,
                    t[:, None, None].repeat(1, 1, h_V.shape[-1]),
                    layer(h_V_t, h_ESV_t, mask_V=mask_t),
                )
            h_V_t = torch.gather(
                h_V_stack[-1], 1, t[:, None, None].repeat(1, 1, h_V_stack[-1].shape[-1])
            )[:, 0]
            logits = model.W_out(h_V_t)  # (B, S)
            logp = F.log_softmax(logits / x1_temp, dim=-1)  # (B, S)

            if guided:
                # ---- TAG guidance at this position ----
                # xt currently has pos == mask_idx, so the TAG baseline is the
                # mask token: log_ratio[pos, a] ≈ log p(y|x_pos=a) - log p(y|x_pos=mask).
                # With tag_cache_steps > 1, recompute the full-sequence gradient only
                # every tag_cache_steps steps and reuse its rows in between.
                if cached_log_ratio is None or (g_step % tag_cache_steps == 0):
                    t_frac = (xt != mask_idx).float().mean(dim=-1)  # predictor ignores t
                    cached_log_ratio, _ = tag_log_ratio(
                        predictor_log_prob, xt, t_frac, num_letters
                    )
                g_step += 1
                pos_ratio = torch.gather(
                    cached_log_ratio, 1, t[:, None, None].repeat(1, 1, num_letters)
                )[:, 0, :]  # (B, S)
                logp = logp + torch.clamp(pos_ratio / guide_temp, max=log_ratio_cutoff)

            # Never reveal the mask token; sample over the amino acids.
            logp = logp.masked_fill(~valid_tokens[None, :], float("-inf"))
            S_t = torch.multinomial(F.softmax(logp, dim=-1), 1)  # (B, 1)

        # Commit the token: keep ground truth on non-designable positions.
        chain_mask_gathered = torch.gather(chain_M * mask, 1, t[:, None])
        S_true_gathered = torch.gather(S_true, 1, t[:, None])
        S_t = (
            S_t * chain_mask_gathered + S_true_gathered * (1.0 - chain_mask_gathered)
        ).long()
        h_S.scatter_(
            1, t[:, None, None].repeat(1, 1, h_V.shape[-1]), model.W_s(S_t)
        )
        S.scatter_(1, t[:, None], S_t)
        if guided:
            xt.scatter_(1, t[:, None], S_t)  # reveal in the predictor's view

    return S


def run_sampling(
    pmpnn_model,
    args,
    cond_inputs,
    noisy_classifier=None,
):
    """Sample for the (base_sampler, guided) combination specified on args."""
    D = cond_inputs["X"].shape[1]
    S = 21

    if args.base_sampler == "fm":
        with torch.no_grad():
            h_V, h_E, E_idx, mask_attend = encode_structure_pmpnn(
                pmpnn_model,
                cond_inputs["X"],
                cond_inputs["mask"],
                cond_inputs["residue_idx"],
                cond_inputs["chain_encoding_all"],
            )

            # Precompute per-sample structure tensors once; constant across Euler
            # steps. Expand (no copy) when the FM batch differs from the encoder
            # batch dim.
            def _broadcast(t, B):
                if t.shape[0] == B:
                    return t
                return t[0:1].expand(B, *t.shape[1:])

            _mask = cond_inputs["mask"]
            _chain_M = cond_inputs["chain_M"]

            # Encoder-derived neighbor tensor is constant across Euler steps —
            # mirror PMPNN's AR .sample (computed once outside its per-position loop).
            _h_S_zero = torch.zeros_like(h_V)
            _h_EX_encoder = cat_neighbors_nodes(_h_S_zero, h_E, E_idx)
            _h_EXV_encoder = cat_neighbors_nodes(h_V, _h_EX_encoder, E_idx)

            def denoising_model(xt, t, save_logits=False, **_):
                B = xt.shape[0]
                return decode_logits_pmpnn(
                    pmpnn_model,
                    xt,
                    _broadcast(h_V, B),
                    _broadcast(h_E, B),
                    _broadcast(E_idx, B),
                    _broadcast(_mask, B),
                    _broadcast(mask_attend, B),
                    _broadcast(_chain_M, B),
                    h_EXV_encoder=_broadcast(_h_EXV_encoder, B),
                )

        predictor_log_prob = None
        if args.guided:
            predictor_log_prob = get_predictor_log_prob(
                noisy_classifier, cond_inputs,
                compile_decoder=getattr(args, "compile_predictor", False),
            )
        return flow_matching_sampling(
            num_samples=args.num_samples,
            denoising_model=denoising_model,
            S=S,
            D=D,
            device=cond_inputs["X"].device,
            x1_temp=args.x1_temp,
            dt=args.dt,
            use_tag=args.use_tag,
            batch_size=args.batch_size,
            stochasticity=args.stochasticity,
            predictor_log_prob=predictor_log_prob,
            guide_temp=args.guide_temp,
            verbose=args.verbose,
        )

    elif args.base_sampler == "ar":
        # One sampler for both unguided and guided AR: build the TAG predictor
        # only when guided, then run the shared cached decoder.
        predictor_log_prob = None
        if args.guided:
            predictor_log_prob = get_predictor_log_prob(
                noisy_classifier, cond_inputs,
                compile_decoder=getattr(args, "compile_predictor", False),
            )
        return protein_mpnn_sample(
            model=pmpnn_model,
            cond_inputs=cond_inputs,
            num_samples=args.num_samples,
            batch_size=args.batch_size,
            x1_temp=args.x1_temp,
            predictor_log_prob=predictor_log_prob,
            guide_temp=args.guide_temp,
            tag_cache_steps=getattr(args, "tag_cache_steps", 1),
        )

    else:
        raise ValueError(f"Unknown base_sampler {args.base_sampler!r}")


def set_global_seed(seed: int):
    """Seed torch (CPU+CUDA) and numpy for reproducible generation."""
    import random as _random

    _random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    set_global_seed(args.seed)
    if args.num_samples < args.batch_size:
        args.batch_size = args.num_samples

    # Get data and models
    single_df = get_rocklin_single_cluster_df(cluster_name=args.cluster)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cond_inputs = get_cond_extra_inputs(
        single_df, batch_size=args.batch_size, device=device
    )

    # Resolve the FM step size: default dt=1/L (L Euler steps, L=protein length).
    # The AR sampler ignores dt.
    if args.base_sampler == "fm" and args.dt is None:
        L = cond_inputs["X"].shape[1]
        args.dt = 1.0 / L
        print(f"Using dt=1/L={args.dt:.5f} ({L} Euler steps)")

    # Guided-sampling speedups (numerics change slightly; scoring stays fp32).
    if args.optimize:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        args.compile_predictor = True
        print("Optimize: TF32 + compiled predictor + bf16 autocast enabled")

    # Load PMPNN model: fine-tuned (FT) weights when given, else pretrained.
    if args.sft_weights_path is not None:
        pmpnn_model = load_pmpnn(device, model_weights_path=args.sft_weights_path)
        print(f"Loaded FT (SFT) model from: {args.sft_weights_path}")
    else:
        pmpnn_model = load_pmpnn(device, model_name="v_48_020")

    clean_stability_model = load_stability_model(
        ckpt_path=BASE_DIR / "pretrained_weights" / "stability_regression.pt",
        vocab_size=21,
        device=device,
    )

    # Load the noisy classifier only for guided runs (FM or AR).
    noisy_classifier = None
    if args.guided:
        if args.predictor_weights is None:
            noisy_classifier = load_stability_model(
                ckpt_path=BASE_DIR
                / "pretrained_weights"
                / f"noisy_classifier_{args.cluster}_iter_1.pt",
                vocab_size=21,
                one_hot_encode_input=True,
                device=device,
            )
        else:
            noisy_classifier = load_stability_model(
                ckpt_path=args.predictor_weights,
                one_hot_encode_input=args.use_tag,
                device=device,
            )

    for i in range(args.num_replicates):
        print(
            f"Processing cluster {args.cluster}, "
            f"replicate {i+1} of {args.num_replicates}"
        )

        # Check if output files already exist
        output_dir_name = get_output_dir_name(
            args, i if args.num_replicates > 1 else None
        )
        output_dir = (
            BASE_DIR
            / "outputs"
            / "stability_guided_inverse_folding"
            / args.experiment_name
            / args.cluster
            / output_dir_name
        )

        if not args.no_write_output:
            save_experiment_config(args, output_dir, overwrite=args.force_rerun)

        # Handle recompute_metrics mode
        if args.recompute_metrics:
            sequences_file = output_dir / "sequences.fa"
            if not sequences_file.exists():
                raise FileNotFoundError(
                    f"sequences.fa not found in {output_dir}. "
                    "Cannot recompute metrics without sequences."
                )
            print(f"Recomputing metrics from {sequences_file}")
            # Load sequences from FASTA
            seqs_dict = read_fasta(str(sequences_file))
            seqs = list(seqs_dict.values())

            # Convert to ESMProtein format
            from esm.sdk.api import ESMProtein

            samples_as_esm = {"proteins": [ESMProtein(sequence=s) for s in seqs]}

            # Load ESM model for structure prediction
            # ESM3 open weights are public and cached locally; only authenticate
            # if a token is provided (see pdg/utils/model_utils.load_esm3_pretrained).
            if ESM_LOGIN_TOKEN:
                login(ESM_LOGIN_TOKEN)
            esm_model = ESM3.from_pretrained("esm3_sm_open_v1", device=device)
            wt_coords = format_coords_to_esm3(cond_inputs["X"][0])
        else:
            # Normal mode: check if output files already exist
            if check_output_files(output_dir):
                if args.force_rerun:
                    print(
                        f"Output files already exist in {output_dir}, but force_rerun is True, so rerunning..."
                    )
                else:
                    print(f"Output files already exist in {output_dir}, skipping...")
                    continue

            print(
                f"Running {args.base_sampler} sampler "
                f"(method={method_label(args)})..."
            )
            if args.optimize:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    samples = run_sampling(
                        pmpnn_model=pmpnn_model,
                        args=args,
                        cond_inputs=cond_inputs,
                        noisy_classifier=noisy_classifier,
                    )
            else:
                samples = run_sampling(
                    pmpnn_model=pmpnn_model,
                    args=args,
                    cond_inputs=cond_inputs,
                    noisy_classifier=noisy_classifier,
                )

            # Compute and save metrics
            # ESM3 open weights are public and cached locally; only authenticate
            # if a token is provided (see pdg/utils/model_utils.load_esm3_pretrained).
            if ESM_LOGIN_TOKEN:
                login(ESM_LOGIN_TOKEN)
            esm_model = ESM3.from_pretrained("esm3_sm_open_v1", device=device)
            wt_coords = format_coords_to_esm3(cond_inputs["X"][0])
            samples_as_esm = fm_output_to_esm_samples(samples, cond_inputs, esm_model)
            # Save sequences
            if not args.no_write_output:
                save_sequences(output_dir, samples_as_esm)

        # Determine structure saving directory
        save_structures_dir = None
        if args.save_structures:
            save_structures_dir = output_dir / "structures"

        # Per-sample metrics and aggregate metrics (defaults)
        per_df = compute_per_sample_metrics(
            samples=samples_as_esm,
            esm_model=esm_model,
            stability_model=clean_stability_model,
            cond_inputs=cond_inputs,
            wt_coords=wt_coords,
            batch_size=args.batch_size,
            output_dir=None if args.no_write_output else output_dir,
            save_structures_dir=save_structures_dir,
        )
        metrics = compute_aggregate_metrics(
            per_sample_df=per_df,
            cond_inputs=cond_inputs,
            num_subsample=None,
            top_k=None,
            seed=0,
            output_dir=None if args.no_write_output else output_dir,
        )

        msg = ""
        for k, v in metrics.items():
            msg += f"{k}={v:.2f}, "
        print(msg)

        if not args.no_write_output:
            # metrics.json saved by compute_aggregate_metrics when output_dir provided
            pass


if __name__ == "__main__":
    main()
