def write_complex_fasta(seq_dict, output_path):
    """
    Write a FASTA file where each entry represents a sequence complex.

    Args:
        seq_dict: Dictionary mapping chain IDs to lists of sequences
        output_path: Path object pointing to the output file
    """
    # Get all chain IDs
    chain_ids = list(seq_dict.keys())

    # Assuming all chains have the same number of sequences
    num_sequences = len(seq_dict[chain_ids[0]])

    with open(output_path, "w") as f:
        for i in range(num_sequences):
            # Write the FASTA header for this sequence
            f.write(f">sequence {i}\n")

            # Write each chain's sequence for this entry
            for j, chain_id in enumerate(chain_ids):
                if j < len(chain_ids) - 1:
                    # Add colon for all but the last chain
                    f.write(f"{seq_dict[chain_id][i]}:\n")
                else:
                    # Last chain doesn't have a colon
                    f.write(f"{seq_dict[chain_id][i]}\n")
