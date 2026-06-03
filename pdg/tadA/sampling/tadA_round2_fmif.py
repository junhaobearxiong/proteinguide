import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
import torch.nn.utils.parametrize as parametrize
from potts import Potts
from typing import Tuple, List, Dict, Optional, Union, Any
from pathlib import Path
from pdg.utils.constrained_sampling import flow_matching_sampling_with_constraints
from pdg.inverse_folding.utils.model_utils import (
    featurize,
    FlowMatchPMPNNComp,
)
from pdg.inverse_folding.utils.data import get_mappings, get_alphabet
from pdg.inverse_folding.utils.protein_mpnn_utils import (
    parse_PDB,
    StructureDatasetPDB,
    tied_featurize,
)
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

torch.set_float32_matmul_precision("high")


def parse_args() -> argparse.Namespace:
    """Handles argument parsing


    Returns:
        argparse.Namespace: An object containing all the command-line arguments
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--design-region", type=int, choices=(1, 2, -1), required=True)
    parser.add_argument("--x1-temp", type=float, default=0.5)
    parser.add_argument(
        "--guide-temp",
        type=float,
        default=0.01,
        help="Guidance temperature = 1 / gamma; paper used exact guidance with gamma=100.",
    )
    parser.add_argument("--stochasticity", type=float, default=20.0)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--wt-weight", type=float, default=0.0)
    parser.add_argument(
        "--outdir",
        type=Path,
        default="pdg/tadA/outputs/sequences_round_2",
    )
    parser.add_argument(
        "--pdb-path",
        type=Path,
        default="pdg/tadA/data/tadA_alphafold.pdb",
    )
    parser.add_argument(
        "--fmif-checkpoint",
        type=Path,
        default="model_weights/fmif_no_abe8/model_weights/epoch_last.pt",
        help="Path to the pretrained FMIF checkpoint.",
    )
    parser.add_argument(
        "--predictor-checkpoint",
        type=Path,
        default="pdg/tadA/data/potts_classifier_noisy.pt",
        help="Path to the round-2 noisy Potts classifier checkpoint.",
    )
    return parser.parse_args()


class PottsClassifier(nn.Module):
    def __init__(self, L, A, contact_mask=None):
        super(PottsClassifier, self).__init__()
        self.offset = nn.Parameter(torch.tensor(0.0))
        self.potts = Potts(L, A)

    def forward(self, X):
        logit = self.potts(X) + self.offset
        return logit


class LastAlphabetMask(nn.Module):
    """
    Parametrization module that only allows training of parameters related to the last alphabet
    """

    def __init__(self, L, A):
        super().__init__()

        # Create mask for weights (1 where parameters should be trainable, 0 otherwise)
        W_mask = torch.zeros(L * A, L * A)

        # For each position, set mask to 1 for parameters involving the last alphabet
        for i in range(L):
            last_alphabet_idx = i * A + (A - 1)

            # Set rows corresponding to last alphabet to trainable
            W_mask[last_alphabet_idx, :] = 1.0

            # Set columns corresponding to last alphabet to trainable
            W_mask[:, last_alphabet_idx] = 1.0

        self.register_buffer("W_mask", W_mask)

    def forward(self, X):
        # During forward pass, X is the original weight
        # We only want to train the parts specified by the mask
        # For other parts, return the original weight value (frozen)
        return X * self.W_mask + X.detach() * (1 - self.W_mask)


def freeze_except_last_alphabet(model):
    """
    Freeze all parameters in the Potts model except those related to the last alphabet
    """
    L, A = model.L, model.A

    # 1. Handle single site terms (self.h)
    # Create a mask for h (1 where parameters should be trainable, 0 otherwise)
    h_mask = torch.zeros_like(model.h)

    # Only allow training of the last alphabet for each position
    for i in range(L):
        last_alphabet_idx = i * A + (A - 1)
        h_mask[last_alphabet_idx] = 1.0

    # Apply the mask to h using a gradient hook
    model.h.register_hook(lambda grad: grad * h_mask)

    # 2. Handle pairwise terms (self.W.weight)
    # Create LastAlphabetMask parametrization
    last_alphabet_mask = LastAlphabetMask(L, A)

    # Check if parametrizations exist and handle them appropriately
    has_sym = hasattr(model, "sym")
    has_wt_gauge = hasattr(model, "wt_gauge")
    has_weight_mask = hasattr(model, "weight_mask")

    # Store original parametrizations if any
    original_parametrizations = []
    if has_sym:
        original_parametrizations.append(model.sym)
    if has_wt_gauge:
        original_parametrizations.append(model.wt_gauge)
    if has_weight_mask:
        original_parametrizations.append(model.weight_mask)

    # Remove existing parametrizations if any
    try:
        parametrize.remove_parametrizations(model.W, "weight", leave_parametrized=True)
    except:
        # For older PyTorch versions that don't have remove_parametrizations
        try:
            if hasattr(model.W, "parametrizations"):
                delattr(model.W, "parametrizations")
                delattr(model.W, "original")
        except:
            pass

    # Register our last alphabet mask first
    parametrize.register_parametrization(model.W, "weight", last_alphabet_mask)

    # Re-add the original parametrizations in order
    for param in original_parametrizations:
        parametrize.register_parametrization(model.W, "weight", param)

    print(
        f"Model parameters frozen. Only training parameters for alphabet index {A-1}."
    )
    print(
        f"Trainable parameters: {h_mask.sum().item()} in h, {L*A*2 - L} in W (approximate)"
    )

    return model


def get_predictor_log_prob(checkpoint_path):
    model = PottsClassifier(86, 21)
    model.potts = freeze_except_last_alphabet(model.potts)
    model.load_state_dict(
        torch.load(checkpoint_path, weights_only=True)
    )
    model.to("cuda")

    def predictor_log_prob(Xt, t):
        Xt = Xt[:, 81:]
        if Xt.ndim == 2:
            Xt = F.one_hot(Xt, num_classes=21).to(torch.float)
        with torch.no_grad():
            logits = model(Xt)
        probs = F.sigmoid(logits)
        log_probs = torch.log(probs)
        return log_probs

    return predictor_log_prob


def get_conditioned_sequence(region: int) -> str:
    """Gives a string representation of the tadA sequence with and `X`
    for positions that can be designed

    Args:
        region: Integer specifying the region to design

    Returns:
        str: The final string where `X` corresponds to positions that
             are designable
    """
    # His57, Glu59, Cys87, Cys90
    as_resnums = [57, 59, 87, 90]
    # Pro86, (Asp108--> Asn108)
    other_resnums = [86]
    all_resnums_to_fix = as_resnums + other_resnums
    region1_aa = "VLVHNNRVIGEGWNRPIGRHDPTAHAEIMALRQGGLVMQNYRLIDATLYVTLEPCVMCAGAMIHSRIGRVVFGARDAKTGAAGSLM"
    region2_aa = "VTLEPCVMCAGAMIHSRIGRVVFGARDAKTGAAGSLMDVLHHPGMNHRVEITEGILADECAALLSDFFRMRRQEIKAQKKAQSSTD"
    region1_resnums = list(range(33, 33 + 86))
    region2_resnums = list(range(82, 82 + 86))

    wt_seq_A = "MSEVEFSHEYWMRHALTLAKRAWDEREVPVGAVLVHNNRVIGEGWNRPIGRHDPTAHAEIMALRQGGLVMQNYRLIDATLYVTLEPCVMCAGAMIHSRIGRVVFGARDAKTGAAGSLMDVLHHPGMNHRVEITEGILADECAALLSDFFRMRRQEIKAQKKAQSSTD"
    new_seq = list("X" * len(wt_seq_A))
    for resnum in all_resnums_to_fix:
        new_seq[resnum - 1] = wt_seq_A[resnum - 1]

    if region == 1:
        all_resnums_to_fix = all_resnums_to_fix + [
            r for r in range(1, 168) if r not in region1_resnums
        ]
    elif region == 2:
        all_resnums_to_fix = all_resnums_to_fix + [
            r for r in range(1, 168) if r not in region2_resnums
        ]
    elif region == -1:
        pass
    elif region == 100:
        all_resnums_to_fix = [r for r in range(1, 168) if r != 108]
    else:
        raise ValueError("Design region must either be 1, 2, or -1 (all)")
    for r in all_resnums_to_fix:
        new_seq[r - 1] = wt_seq_A[r - 1]
    new_seq = "".join(new_seq)
    return new_seq


def get_features(pdb_path: Path, device: str = "cuda") -> Tuple[
    torch.Tensor,  # X: coordinates tensor
    torch.Tensor,  # S: sequence tensor
    torch.Tensor,  # mask: masking tensor
    torch.Tensor,  # chain_M: chain mask tensor
    torch.Tensor,  # residue_idx: residue indices
    torch.Tensor,  # chain_encoding_all: chain encoding tensor
]:
    pdb_dict_list = parse_PDB(pdb_path.as_posix(), ca_only=False)
    dataset_valid = StructureDatasetPDB(pdb_dict_list, truncate=None, max_length=10000)
    all_chain_list = [
        item[-1:] for item in list(pdb_dict_list[0]) if item[:9] == "seq_chain"
    ]
    designed_chain_list = all_chain_list
    fixed_chain_list = [
        letter for letter in all_chain_list if letter not in designed_chain_list
    ]
    chain_id_dict = {}
    chain_id_dict[pdb_dict_list[0]["name"]] = (designed_chain_list, fixed_chain_list)
    protein = dataset_valid[0]
    (
        X,
        S,
        mask,
        lengths,
        chain_M,
        chain_encoding_all,
        chain_list_list,
        visible_list_list,
        masked_list_list,
        masked_chain_length_list_list,
        chain_M_pos,
        omit_AA_mask,
        residue_idx,
        dihedral_mask,
        tied_pos_list_of_lists_list,
        pssm_coef,
        pssm_bias,
        pssm_log_odds_all,
        bias_by_res_all,
        tied_beta,
    ) = tied_featurize(
        [protein], device, chain_id_dict, None, None, None, None, None, ca_only=False
    )
    return X, S, mask, chain_M, residue_idx, chain_encoding_all


def get_denoising_model_homodimer(
    pdb_path: Path,
    fmif: torch.nn.Module,
    wt_enc: torch.Tensor,
    wt_weight=0.0,
    device: str = "cuda",
):
    X, _, mask, chain_M, residue_idx, chain_encoding_all = get_features(
        pdb_path, device=device
    )

    def denoising_model_homodimer(xt, t, wt_enc=wt_enc, wt_weight=wt_weight):
        bs = xt.shape[0]

        def repeat_along_batch(X, k):
            repeated_X = X.repeat(k, *[1 for _ in range(len(X.shape) - 1)])
            return repeated_X

        logits = fmif(
            repeat_along_batch(X, bs),
            xt.repeat(1, 2),
            repeat_along_batch(mask, bs),
            repeat_along_batch(chain_M, bs),
            repeat_along_batch(residue_idx, bs),
            repeat_along_batch(chain_encoding_all, bs),
        )[1]
        bs, D, S = logits.shape
        L = D // 2
        logits_avg = (logits[:, :L] + logits[:, L:]) / 2

        B, D, _ = logits_avg.shape
        wt_weight_t = torch.full((B, D, 1), 1, device=logits.device) * wt_weight
        logits_avg = torch.scatter_add(
            logits_avg, 2, wt_enc.repeat(B, 1).unsqueeze(-1), wt_weight_t
        )
        return logits_avg

    return denoising_model_homodimer


def compute_avg_pairwise_hamming(seqs: List[str]) -> float:
    """Computes the average pairwise hamming distance among the sequences

    Args:
        seqs:

    Returns:

    """
    all_dists = []
    for i in range(len(seqs)):
        s1 = seqs[i]
        for j in range(i, len(seqs)):
            s2 = seqs[j]
            dist = sum(aa1 != aa2 for aa1, aa2 in zip(s1, s2))
            all_dists.append(dist)
    all_dists = np.asarray(all_dists)
    return all_dists.mean()


if __name__ == "__main__":
    args = parse_args()
    i_to_aa, aa_to_i = get_mappings(get_alphabet())
    weights = torch.load(args.fmif_checkpoint, weights_only=True)["model_state_dict"]
    device = "cuda"
    fmif = FlowMatchPMPNNComp(
        num_letters=21,
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        vocab=21,
        k_neighbors=38,
        augment_eps=0.0,
        dropout=0.0,
    )
    fmif.load_state_dict(weights)
    fmif.eval()
    fmif.to(device)

    outdir = args.outdir
    outdir.mkdir(exist_ok=True)

    region = args.design_region
    bs = args.batch_size
    num_samples = args.num_samples
    pdb_path = args.pdb_path
    dt = args.dt
    stochasticity = args.stochasticity
    x1_temp = args.x1_temp
    wt_weight = args.wt_weight
    guide_temp = args.guide_temp
    conditioned_seq = get_conditioned_sequence(region)
    x1_cond = torch.tensor([aa_to_i[aa] for aa in conditioned_seq], device=device)

    wt_seq_A = "MSEVEFSHEYWMRHALTLAKRAWDEREVPVGAVLVHNNRVIGEGWNRPIGRHDPTAHAEIMALRQGGLVMQNYRLIDATLYVTLEPCVMCAGAMIHSRIGRVVFGARDAKTGAAGSLMDVLHHPGMNHRVEITEGILADECAALLSDFFRMRRQEIKAQKKAQSSTD"
    wt_enc = torch.tensor([aa_to_i[aa] for aa in wt_seq_A], device=device)

    denoising_model = get_denoising_model_homodimer(
        pdb_path, fmif, wt_enc, wt_weight, device
    )

    x1 = flow_matching_sampling_with_constraints(
        num_samples=num_samples,
        denoising_model=denoising_model,
        S=21,
        D=167,
        device=device,
        constraint_type="cond_inputs",
        x1_cond=x1_cond.repeat(bs, 1),
        x1_temp=x1_temp,
        batch_size=bs,
        dt=dt,
        stochasticity=stochasticity,
        predictor_log_prob=get_predictor_log_prob(args.predictor_checkpoint),
        use_tag=False,
        guide_temp=guide_temp,
    )
    seqs = ["".join([i_to_aa[i] for i in x]) for x in x1]
    dist_to_wt = np.asarray(
        [sum(aa1 != aa2 for aa1, aa2 in zip(s, wt_seq_A)) for s in seqs]
    )
    avg_dist_to_wt = dist_to_wt.mean()
    avg_pairwise_hamming_dist = compute_avg_pairwise_hamming(seqs)
    print(
        f"Wild-type Weight: {wt_weight},     Average distance to wt: {dist_to_wt.mean():.2f}    Average pairwise hamming: {compute_avg_pairwise_hamming(seqs):.2f}"
    )
    basename = f"tadA-dt_{dt:.3f}-x1temp_{x1_temp:.1f}-guidetemp_{guide_temp:.1f}-eta_{stochasticity:.2f}-wt_weight_{wt_weight:.2f}-region_{region}"
    seqs = [Seq(s) for s in seqs]
    seq_records = [
        SeqRecord(seq, id=basename + f"-{i}", name=basename + f"-{i}", description="")
        for i, seq in enumerate(seqs)
    ]
    out_fn = outdir / f"fmif_{basename}.fa"
    SeqIO.write(seq_records, out_fn, "fasta")
