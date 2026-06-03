import biotite.structure as struc
from biotite.structure.io import pdbx, pdb
from biotite.structure import get_chains
from biotite.structure.residues import get_residues
from biotite.sequence import ProteinSequence
import numpy as np
import torch
from pathlib import Path
import time
import json


def load_structure(fpath, chain=None):
    """
    Args:
        fpath: filepath to either pdb or cif file
        chain: the chain id or list of chain ids to load
    Returns:
        biotite.structure.AtomArray
    """
    # Ensure fpath is a Path object
    if not isinstance(fpath, Path):
        fpath = Path(fpath)

    if fpath.suffix == ".cif":
        with open(fpath) as fin:
            pdbxf = pdbx.PDBxFile.read(fin)
        structure = pdbx.get_structure(pdbxf, model=1)
    elif fpath.suffix == ".pdb":
        with open(fpath) as fin:
            pdbf = pdb.PDBFile.read(fin)
        structure = pdb.get_structure(pdbf, model=1)

    # bbmask = filter_backbone(structure)
    # structure = structure[bbmask]
    all_chains = get_chains(structure)
    if len(all_chains) == 0:
        raise ValueError("No chains found in the input file.")
    if chain is None:
        chain_ids = all_chains
    elif isinstance(chain, list):
        chain_ids = chain
    else:
        chain_ids = [chain]
    for chain in chain_ids:
        if chain not in all_chains:
            raise ValueError(f"Chain {chain} not found in input file")
    chain_filter = [a.chain_id in chain_ids for a in structure]
    structure = structure[chain_filter]
    return structure


def get_atom_coords_residuewise(
    struct: struc.AtomArray, atoms: list[str] = ["N", "CA", "C", "O"]
):
    """
    Example for atoms argument: ["N", "CA", "C", "O]
    """

    def filterfn(s, axis=None):
        filters = np.stack([s.atom_name == name for name in atoms], axis=1)
        sum = filters.sum(0)
        if not np.all(sum <= np.ones(filters.shape[1])):
            raise RuntimeError("structure has multiple atoms with same name")
        index = filters.argmax(0)
        coords = s[index].coord
        coords[sum == 0] = float("nan")
        return coords

    return struc.apply_residue_wise(struct, struct, filterfn)


def extract_coords_from_structure(
    structure: struc.AtomArray,
    atoms: list[str] = ["N", "CA", "C", "O"],
    as_list: bool = False,
):
    """
    Args:
        atoms: list of atom names to extract coordinates
        structure: An instance of biotite AtomArray
    Returns:
        Tuple (coords, seq)
            - coords is an L x K x 3 array for the coordinates of K atoms
            - seq is the extracted sequence
    """
    coords = get_atom_coords_residuewise(atoms=atoms, struct=structure)
    if as_list:
        coords = coords.tolist()
    residue_identities = struc.get_residues(structure)[1]
    seq = "".join([ProteinSequence.convert_letter_3to1(r) for r in residue_identities])
    return coords, seq


def extract_coords_from_complex(
    structure: struc.AtomArray,
    atoms: list[str] = ["N", "CA", "C", "O"],
    as_list: bool = False,
):
    """
    Args:
        structure: biotite AtomArray
    Returns:
        Tuple (coords_list, seq_list)
        - coords: Dictionary mapping chain ids to L x K x 3 array
          coordinates representing the K atoms of each chain
        - seqs: Dictionary mapping chain ids to native sequences of each chain
    """
    coords = {}
    seqs = {}
    all_chains = struc.get_chains(structure)
    for chain_id in all_chains:
        chain = structure[structure.chain_id == chain_id]
        coord, seq = extract_coords_from_structure(chain, atoms, as_list)
        seqs[chain_id] = seq
        coords[chain_id] = coord
    return coords, seqs


def extract_resids_from_complex(structure: struc.AtomArray, as_list: bool = False):
    """
    Args:
        structure: biotite AtomArray
    Returns:
        resids: Dictionary mapping chain ids to np.Array of res ids
            of each chain
    """
    resids = {}
    all_chains = struc.get_chains(structure)
    for chain_id in all_chains:
        chain = structure[structure.chain_id == chain_id]
        res_id = struc.get_residues(chain)[0]
        if as_list:
            res_id = res_id.tolist()
        resids[chain_id] = res_id
    return resids


def featurize(batch, device, shuffle_fraction=0.0):
    """Pack and pad batch into torch tensors"""
    alphabet = "ACDEFGHIKLMNPQRSTVWY-"
    B = len(batch)
    lengths = np.array([len(b["seq"]) for b in batch], dtype=np.int32)
    L_max = max([len(b["seq"]) for b in batch])
    X = np.zeros([B, L_max, 4, 3])
    S = np.zeros([B, L_max], dtype=np.int32)

    def shuffle_subset(n, p):
        n_shuffle = np.random.binomial(n, p)
        ix = np.arange(n)
        ix_subset = np.random.choice(ix, size=n_shuffle, replace=False)
        ix_subset_shuffled = np.copy(ix_subset)
        np.random.shuffle(ix_subset_shuffled)
        ix[ix_subset] = ix_subset_shuffled
        return ix

    # Build the batch
    for i, b in enumerate(batch):
        x = np.stack([b["coords"][c] for c in ["N", "CA", "C", "O"]], 1)

        l = len(b["seq"])
        x_pad = np.pad(
            x, [[0, L_max - l], [0, 0], [0, 0]], "constant", constant_values=(np.nan,)
        )
        X[i, :, :, :] = x_pad

        # Convert to labels
        indices = np.asarray([alphabet.index(a) for a in b["seq"]], dtype=np.int32)
        if shuffle_fraction > 0.0:
            idx_shuffle = shuffle_subset(l, shuffle_fraction)
            S[i, :l] = indices[idx_shuffle]
        else:
            S[i, :l] = indices

    # Mask
    isnan = np.isnan(X)
    mask = np.isfinite(np.sum(X, (2, 3))).astype(np.float32)
    X[isnan] = 0.0

    # Conversion
    S = torch.from_numpy(S).to(dtype=torch.long, device=device)
    X = torch.from_numpy(X).to(dtype=torch.float32, device=device)
    mask = torch.from_numpy(mask).to(dtype=torch.float32, device=device)
    return X, S, mask, lengths


def collate_ingraham(batch):
    """Pack and pad batch into torch tensors"""
    alphabet = "ACDEFGHIKLMNPQRSTVWY-"
    B = len(batch)
    lengths = np.array([len(b["seq"]) for b in batch], dtype=np.int32)
    L_max = max([len(b["seq"]) for b in batch])
    X = np.zeros([B, L_max, 4, 3])
    S = np.zeros([B, L_max], dtype=np.int32)

    # Build the batch
    for i, b in enumerate(batch):
        x = np.stack([b["coords"][c] for c in ["N", "CA", "C", "O"]], 1)

        l = len(b["seq"])
        x_pad = np.pad(
            x, [[0, L_max - l], [0, 0], [0, 0]], "constant", constant_values=(np.nan,)
        )
        X[i, :, :, :] = x_pad

        # Convert to labels
        indices = np.asarray([alphabet.index(a) for a in b["seq"]], dtype=np.int32)
        S[i, :l] = indices

    # Mask
    isnan = np.isnan(X)
    mask = np.isfinite(np.sum(X, (2, 3))).astype(np.float32)
    X[isnan] = 0.0

    # Conversion
    S = torch.from_numpy(S).to(dtype=torch.long)
    X = torch.from_numpy(X).to(dtype=torch.float32)
    mask = torch.from_numpy(mask).to(dtype=torch.float32)
    weights = torch.tensor([b["weight"] for b in batch])
    if "y" in batch[0].keys():
        y = torch.tensor([b["y"] for b in batch])
    else:
        y = torch.tensor([0 for b in batch])
    return X, S, mask, torch.tensor(lengths), weights, y


def pdb_to_ingraham(pdb_fn):
    structure = load_structure(pdb_fn)
    residue_identities = get_residues(structure)[1]
    seq = "".join([ProteinSequence.convert_letter_3to1(r) for r in residue_identities])
    bb_coords = get_atom_coords_residuewise(
        atoms=["N", "CA", "C", "O"], struct=structure
    )
    coords_dict = {
        "N": bb_coords[:, 0],
        "CA": bb_coords[:, 1],
        "C": bb_coords[:, 2],
        "O": bb_coords[:, 3],
    }
    return seq, coords_dict


class StructureDataset:
    def __init__(
        self,
        jsonl_file,
        verbose=True,
        truncate=None,
        max_length=100,
        alphabet="ACDEFGHIKLMNPQRSTVWY",
    ):
        alphabet_set = set([a for a in alphabet])
        discard_count = {
            "bad_chars": 0,
            "too_long": 0,
        }

        with open(jsonl_file) as f:
            self.data = []

            lines = f.readlines()
            start = time.time()
            for i, line in enumerate(lines):
                entry = json.loads(line)
                seq = entry["seq"]
                name = entry["name"]

                # Convert raw coords to np arrays
                for key, val in entry["coords"].items():
                    entry["coords"][key] = np.asarray(val)

                # Check if in alphabet
                bad_chars = set([s for s in seq]).difference(alphabet_set)
                if len(bad_chars) == 0:
                    if len(entry["seq"]) <= max_length:
                        self.data.append(entry)
                    else:
                        discard_count["too_long"] += 1
                else:
                    print(name, bad_chars, entry["seq"])
                    discard_count["bad_chars"] += 1

                # Truncate early
                if truncate is not None and len(self.data) == truncate:
                    return

                if verbose and (i + 1) % 1000 == 0:
                    elapsed = time.time() - start
                    print(
                        "{} entries ({} loaded) in {:.1f} s".format(
                            len(self.data), i + 1, elapsed
                        )
                    )

            print("Discarded", discard_count)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class SequenceDataset:
    def __init__(
        self,
        jsonl_file,
        verbose=True,
        truncate=None,
        max_length=100,
        alphabet="ACDEFGHIKLMNPQRSTVWY",
    ):
        alphabet_set = set([a for a in alphabet])
        discard_count = {
            "bad_chars": 0,
            "too_long": 0,
        }

        with open(jsonl_file) as f:
            self.data = []
            start = time.time()
            for i, line in enumerate(f):
                name, seq = line.strip().split("\t")
                entry = {"name": name, "seq": seq}
                self.data.append(entry)

                # # Check if in alphabet
                # bad_chars = set([s for s in seq]).difference(alphabet_set)
                # if len(bad_chars) == 0:
                #     if len(entry['seq']) <= max_length:
                #         self.data.append(entry)
                #     else:
                #         discard_count['too_long'] += 1
                # else:
                #     discard_count['bad_chars'] += 1

                # Truncate early
                if truncate is not None and len(self.data) == truncate:
                    return

                if verbose and (i + 1) % 100000 == 0:
                    elapsed = time.time() - start
                    print(
                        "{} entries ({} loaded) in {:.1f} s".format(
                            len(self.data), i + 1, elapsed
                        )
                    )

            print("Discarded", discard_count)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class StructureLoader:
    def __init__(
        self,
        dataset,
        batch_size=100,
        shuffle=True,
        collate_fn=lambda x: x,
        drop_last=False,
    ):
        self.dataset = dataset
        self.size = len(dataset)
        self.lengths = [len(dataset[i]["seq"]) for i in range(self.size)]
        self.batch_size = batch_size
        sorted_ix = np.argsort(self.lengths)

        # Cluster into batches of similar sizes
        clusters, batch = [], []
        batch_max = 0
        for ix in sorted_ix:
            size = self.lengths[ix]
            if size * (len(batch) + 1) <= self.batch_size:
                batch.append(ix)
                batch_max = size
            else:
                clusters.append(batch)
                batch, batch_max = [], 0
        if len(batch) > 0:
            clusters.append(batch)
        self.clusters = clusters

    def __len__(self):
        return len(self.clusters)

    def __iter__(self):
        np.random.shuffle(self.clusters)
        for b_idx in self.clusters:
            batch = [self.dataset[i] for i in b_idx]
            yield batch
