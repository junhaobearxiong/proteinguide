from Bio import SeqIO
import numpy as np
import torch
from pdg.inverse_folding.utils.data import get_alphabet


def read_fasta(fasta_path: str) -> dict[str, str]:
    """Read FASTA file into dictionary mapping sequence IDs to sequences"""
    return {record.id: str(record.seq) for record in SeqIO.parse(fasta_path, "fasta")}


def write_fasta(sequences, headers, output_path):
    """
    Write sequences to a FASTA file.

    Args:
        sequences: List of sequences
        headers: List of headers (same length as sequences)
        output_path: Path to the output FASTA file

    Returns:
        int: Number of sequences written
    """
    if len(sequences) != len(headers):
        raise ValueError("Number of sequences and headers must match")

    try:
        with open(output_path, "w") as f:
            for header, seq in zip(headers, sequences):
                f.write(f">{header}\n")
                f.write(f"{seq}\n")
        return len(sequences)
    except Exception as e:
        print(f"Error writing FASTA file: {e}")
        return 0


def esm_tokenize_sequences(seqs: list[str]) -> torch.Tensor:
    """
    Simple tokenization of sequences with ESM alphabet. Adds special tokens
    Avoid loading the ESM model
    """
    alphabet = get_alphabet(use_esm=True)
    seq_tokens = torch.tensor([[alphabet.index(aa) for aa in s] for s in seqs])
    # If using ESM alphabet, need to add special tokens
    B = seq_tokens.shape[0]
    seq_tokens = torch.tensor(
        np.concatenate(
            [
                np.full((B, 1), alphabet.index("<cls>")),
                seq_tokens,
                np.full((B, 1), alphabet.index("<eos>")),
            ],
            axis=1,
        )
    )
    return seq_tokens
