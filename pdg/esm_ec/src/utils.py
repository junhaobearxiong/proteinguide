import torch 
import numpy as np

def check_env():
    import sys
    python_old = sys.version_info < (3, 8)

    # Verify that TensorFlow is installed
    try:
        import tensorflow as tf
        version_nums = tuple(map(int, tf.__version__.split('.')[:2]))
        tf_installed = version_nums <= (1, 15)
    except ImportError:
        tf_installed = False
    return python_old, tf_installed

def create_hierarchy_matrix(lower_level: int, higher_level: int, levels_dict: dict) -> torch.Tensor:
    lower_key = f"level_{lower_level}"
    higher_key = f"level_{higher_level}"
    lower_levels = levels_dict[lower_key]
    higher_levels = levels_dict[higher_key]
    matrix = torch.zeros((len(lower_levels), len(higher_levels)))
    for higher_idx, higher_label in higher_levels.items():
        prefix = higher_label.split("-")[0]
        for lower_idx, lower_label in lower_levels.items():
            if lower_label.startswith(prefix):
                matrix[lower_idx, higher_idx] = 1.0
    return matrix

def uniformly_mask(seq):
    mask_fraction = np.random.uniform(1, len(seq)) # not 0 because clean sequence gets added anyways
    mask_fraction = int(mask_fraction)
    masked_positions = np.random.choice(len(seq), mask_fraction, replace=False)
    residues = list(seq)
    for i in masked_positions:
        residues[i] = "<mask>"
    return ''.join(residues)

def mask(seq, mask_num=None):
    if mask_num is None:
        mask_fraction = np.random.uniform(1, len(seq)) # not 0 because clean sequence gets added anyways
        mask_num = int(mask_fraction)
    masked_positions = np.random.choice(len(seq), mask_num, replace=False)
    residues = list(seq)
    for i in masked_positions:
        residues[i] = "<mask>"
    return ''.join(residues)

def get_level_ec(x, level):
    return ".".join(x.split(".")[:level])

# ASSUMES ONLY ONE MATCH, Returns the first if multiple
# Find a match considering question marks as wildcards
# Returns None if not found
def find_masked_match(seq, masked_seqs):
    wt_protein = None
    for possible_seq in masked_seqs:
        if len(possible_seq) != len(seq):
            continue
        for i in range(len(seq)):
            if seq[i] != '?' and seq[i] != possible_seq[i]:
                continue
        # If we reach here, it means all characters match or are wildcards
        wt_protein = possible_seq
        break
    return wt_protein


def dims_for_variance(X, thresholds=(0.90, 0.99)):
    """
    Compute the number of dimensions needed to explain given variance thresholds.

    Parameters:
        X (torch.Tensor): 2D tensor of shape (n_samples, n_features).
        thresholds (tuple): variance explained thresholds, default (0.90, 0.99).

    Returns:
        dict: mapping threshold -> number of dimensions
    """
    assert X.ndim == 2, "Input must be a 2D tensor."

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = X.to(device)

    # Center the data (important for PCA)
    X_centered = X - X.mean(dim=0, keepdim=True)

    # Use SVD for PCA
    U, S, Vh = torch.linalg.svd(X_centered, full_matrices=False)

    # Variance explained by each singular value
    explained_variance = (S ** 2) / (X_centered.shape[0] - 1)
    total_variance = explained_variance.sum()
    explained_variance_ratio = explained_variance / total_variance

    # Cumulative variance
    cumulative_variance = torch.cumsum(explained_variance_ratio, dim=0)

    # Find smallest number of dimensions for each threshold
    result = {}
    for t in thresholds:
        # Make sure threshold tensor is also on GPU
        t_tensor = torch.tensor(t, device=device)
        dims = torch.searchsorted(cumulative_variance, t_tensor).item() + 1
        result[float(t)] = dims

    return result


def print_aa_histogram(log_probs, max_bar_width=50):
    """
    Print a terminal histogram of amino acid probabilities from a 1D log-prob tensor.

    Parameters:
        log_probs (torch.Tensor): 1D tensor of length 20 with log-probs over amino acids.
        max_bar_width (int): max width of the histogram bar.
    """
    from esm.utils.constants.esm3 import SEQUENCE_VOCAB
    aa_labels = SEQUENCE_VOCAB[4:24]  # standard amino acids

    # Convert to probabilities
    probs = torch.softmax(log_probs, dim=-1).cpu()

    # Scale bars to fit max_bar_width
    max_prob = probs.max().item()
    for aa, p in zip(aa_labels, probs):
        bar = "█" * int(p / max_prob * max_bar_width)
        print(f"{aa} | {bar:<{max_bar_width}} {p:.4f}")

def print_tensor_bar_chart(tensor):
    """
    Print a terminal bar chart for a 1D tensor.

    Parameters:
        tensor (torch.Tensor): 1D tensor.
    """
    assert tensor.ndim == 1, "Input must be a 1D tensor."

    max_val = tensor.max().item()
    min_val = tensor.min().item()
    range_val = max_val - min_val if max_val != min_val else 1.0

    print("\n\n")
    max_bar_width = 50
    for i, val in enumerate(tensor):
        normalized_length = int((val.item() - min_val) / range_val * max_bar_width)
        bar = "█" * normalized_length
        print(f"{i:3d} | {bar:<{max_bar_width}} {val:.4f}")
    print("\n\n")


def print_tensor_histogram(tensor, bins=50):
    """
    Flatten a tensor, compute a histogram, and print basic statistics.

    Parameters:
        tensor (torch.Tensor): Any shape tensor.
        bins (int): Number of bins for the histogram.
    """
    # Flatten and move to CPU for processing
    data = tensor.flatten().detach().cpu()

    # Compute statistics
    min_val = data.min().item()
    max_val = data.max().item()
    mean_val = data.mean().item()

    # For mode:
    if torch.all(data == data.int()):
        # Exact mode for integer tensors
        mode_val = torch.mode(data).values.item()
    else:
        # Approximate mode from histogram peak
        hist, bin_edges = torch.histogram(data, bins=bins)
        mode_idx = torch.argmax(hist).item()
        mode_val = 0.5 * (bin_edges[mode_idx] + bin_edges[mode_idx + 1])

    # Print stats
    print(f"Min:  {min_val:.4f}")
    print(f"Max:  {max_val:.4f}")
    print(f"Mean: {mean_val:.4f}")
    print(f"Mode: {mode_val:.4f}\n")

    # Print histogram
    hist, bin_edges = torch.histogram(data, bins=bins)
    max_count = hist.max().item()

    print("Histogram:")
    for count, left, right in zip(hist, bin_edges[:-1], bin_edges[1:]):
        bar = "█" * int((count.item() / max_count) * 50)  # scale to 50 chars
        print(f"{left:7.2f} - {right:7.2f} | {bar} {count.item()}")