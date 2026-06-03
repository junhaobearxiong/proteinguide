import numpy as np
from pathlib import Path
import pandas as pd
from pdg.inverse_folding.utils import load_structure, extract_coords_from_complex
from pdg.esm_utils import pairwise_hamming, hamming_distance

# Global variables
# The working base directory of the tadA module
base_dir_tadA = Path(__file__).parent.parent
chain_ids = ["A", "B"]

PMPNN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
ESM_ALPHABET = [
    "<cls>",
    "<pad>",
    "<eos>",
    "<unk>",
    "L",
    "A",
    "G",
    "V",
    "S",
    "E",
    "R",
    "T",
    "I",
    "D",
    "P",
    "K",
    "Q",
    "N",
    "F",
    "Y",
    "M",
    "H",
    "W",
    "C",
    "X",
    "B",
    "U",
    "Z",
    "O",
    ".",
    "-",
    "|",
    "<mask>",
]
PMPNN_TO_ESM_MAPPING = {}
for i, aa in enumerate(PMPNN_ALPHABET):
    if aa != "X":
        PMPNN_TO_ESM_MAPPING[i] = ESM_ALPHABET.index(aa)
    else:
        PMPNN_TO_ESM_MAPPING[i] = ESM_ALPHABET.index("<mask>")
ESM_TO_PMPNN_MAPPING = {v: k for k, v in PMPNN_TO_ESM_MAPPING.items()}


def get_wt_seq(which_protein: str = "tadA"):
    """
    Note: tadA and abe8 differ by 20 mutations (for each monomer)
    8 stands for 8 rounds of directed evolution
    """
    if which_protein == "tadA":
        return "MSEVEFSHEYWMRHALTLAKRAWDEREVPVGAVLVHNNRVIGEGWNRPIGRHDPTAHAEIMALRQGGLVMQNYRLIDATLYVTLEPCVMCAGAMIHSRIGRVVFGARDAKTGAAGSLMDVLHHPGMNHRVEITEGILADECAALLSDFFRMRRQEIKAQKKAQSSTD"
    elif which_protein == "abe8":
        return "MSEVEFSHEYWMRHALTLAKRARDEREVPVGAVLVLNNRVIGEGWNRAIGLHDPTAHAEIMALRQGGLVMQNYRLIDATLYVTFEPCVMCAGAMIHSRIGRVVFGVRNSKRGAAGSLMNVLNYPGMNHRVEITEGILADECAALLCDFYRMPRQVFNAQKKAQSSIN"
    else:
        raise NotImplementedError(f"protein {which_protein}")


# Length of the wildtype sequence
wt_len = 167

# Region 1 and 2 definitions are the same for tadA and abe8
region1 = "VLVHNNRVIGEGWNRPIGRHDPTAHAEIMALRQGGLVMQNYRLIDATLYVTLEPCVMCAGAMIHSRIGRVVFGARDAKTGAAGSLM"
region2 = "VTLEPCVMCAGAMIHSRIGRVVFGARDAKTGAAGSLMDVLHHPGMNHRVEITEGILADECAALLSDFFRMRRQEIKAQKKAQSSTD"
region1_start_idx, region1_end_idx = 32, 118
region2_start_idx, region2_end_idx = 81, 167


def load_data(which_protein: str = "tadA"):
    if which_protein == "tadA":
        structure = load_structure(base_dir_tadA / "data" / "tadA_alphafold.pdb")
    elif which_protein == "abe8":
        structure = load_structure(base_dir_tadA / "data" / "abe8_alphafold.pdb")
    else:
        raise NotImplementedError(f"protein {which_protein}")

    coords_dict, seq_dict = extract_coords_from_complex(
        structure, atoms=["N", "CA", "C", "O"]
    )
    # # Convert the backbone coordinate tensors to ESMProtein, then to complex
    # # For this we want to keep the original sequence, so redesign residues are emptu
    # reference_protein = parse_complex_coords_and_seqs_to_esm_protein(
    #     bb_coords=coords_dict,
    #     wt_seqs=seq_dict,
    #     residue_indices_to_redesign={chain_id: [] for chain_id in seq_dict.keys()},
    # )
    # reference_complex = reference_protein.to_protein_complex()
    outputs = dict(bb_coords=coords_dict, seqs=seq_dict)
    return outputs


def get_indices_to_fix(
    which_protein: str, region_to_redesign: int | None = None
) -> dict[str, list[int]]:
    """
    Get the residue indices we want to fix
    If region_to_redesign is None, we will only fix the residues in `tadA_residue_indices_to_fix`
    If region_to_redesign is provided, we will also fix all the residues that are
    **not** in region_to_redesign
    """
    # Residues to fix
    # Active sites: His57, Glu59, Cys87, Cys90
    # Other important residues: Pro86
    if which_protein == "abe8":
        residue_nums_to_fix = [
            23,
            26,
            36,
            37,
            48,
            49,
            51,
            72,
            84,
            88,
            97,
            106,
            108,
            109,
            111,
            119,
            122,
            123,
            125,
            142,
            146,
            147,
            149,
            152,
            155,
            156,
            157,
            161,
            166,
            167,
        ] + [57, 59, 86, 87, 90]
        residue_indices_to_fix = [r - 1 for r in residue_nums_to_fix]
    elif which_protein == "tadA":
        residue_nums_to_fix = [57, 59, 86, 87, 90]
        residue_indices_to_fix = [r - 1 for r in residue_nums_to_fix]

    if region_to_redesign == 1:
        # The indices of residues **not** in region 1 or in the fixed set
        indices = [
            i
            for i in range(wt_len)
            if i < region1_start_idx
            or i >= region1_end_idx
            or i in residue_indices_to_fix
        ]
        chain_indices = {"A": indices, "B": indices}
    elif region_to_redesign == 2:
        indices = [
            i
            for i in range(wt_len)
            if i < region2_start_idx
            or i >= region2_end_idx
            or i in residue_indices_to_fix
        ]
        chain_indices = {"A": indices, "B": indices}
    else:
        chain_indices = None

    return chain_indices


def get_hamming_distance_to_wt(seq: str, which_protein: str = "tadA") -> dict:
    wt_seq = get_wt_seq(which_protein=which_protein)
    assert len(seq) == len(wt_seq)
    dist_all = hamming_distance(wt_seq, seq)
    dist_region1 = hamming_distance(
        wt_seq[region1_start_idx:region1_end_idx],
        seq[region1_start_idx:region1_end_idx],
    )
    dist_region2 = hamming_distance(
        wt_seq[region2_start_idx:region2_end_idx],
        seq[region2_start_idx:region2_end_idx],
    )
    # Check the complement of each region
    dist_nonregion1 = hamming_distance(
        wt_seq[:region1_start_idx] + wt_seq[region1_end_idx:],
        seq[:region1_start_idx] + seq[region1_end_idx:],
    )
    dist_nonregion2 = hamming_distance(
        wt_seq[:region2_start_idx] + wt_seq[region2_end_idx:],
        seq[:region2_start_idx] + seq[region2_end_idx:],
    )
    return dict(
        seq=seq,
        num_mt=dist_all,
        num_mt_region1=dist_region1,
        num_mt_nonregion1=dist_nonregion1,
        num_mt_region2=dist_region2,
        num_mt_nonregion2=dist_nonregion2,
    )


def get_hamming_distance_stats(
    seqs: list[str], verbose: bool = False, which_protein: str = "tadA"
) -> pd.DataFrame:
    hamming_distance_stats = [
        get_hamming_distance_to_wt(seq=s, which_protein=which_protein) for s in seqs
    ]
    df_stats = pd.DataFrame(hamming_distance_stats)

    if verbose:
        avg_pairwise_hamming = pairwise_hamming(seqs, mean=True)
        res107_notD = sum([seq[107] != "D" for seq in seqs]) / len(seqs)
        msg = ""
        for col in df_stats.columns:
            if col != "seq":
                msg += f"{col}: {df_stats[col].mean()}, "
        msg += f"pairwise hamming: {avg_pairwise_hamming:.2f}, "
        msg += f"frac not D108: {res107_notD}"
        print(msg)
    return df_stats


def find_mutations_from_wt(
    seq: str,
    which_protein: str = "tadA",
    offset_idx: int = 1,
    return_mutant_name: bool = False,
):
    """
    Find the mutated positions of a sequence from the wildtype
    """
    wt_seq = get_wt_seq(which_protein)
    assert len(wt_seq) == len(seq)
    if not return_mutant_name:
        mutants = [
            i + offset_idx for i, (mt, wt) in enumerate(zip(seq, wt_seq)) if mt != wt
        ]
    else:
        mutants = [
            f"{wt}{i + offset_idx}{mt}"
            for i, (mt, wt) in enumerate(zip(seq, wt_seq))
            if mt != wt
        ]
    return mutants
