"""
Analyze Rocklin stability dataset.

Computes summary statistics including:
- Number of clusters (WT_cluster) and proteins (WT_name)
- Sequences per protein distribution
- Maximum mutational depth per protein (Hamming distance from wild-type)
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pdg.inverse_folding.utils.data import process_rocklin_data
from pdg.fitness.data import _hamming_distance

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def compute_mutational_depth_per_protein(rocklin_df: pd.DataFrame) -> Dict[str, int]:
    """
    Compute maximum mutational depth (Hamming distance from WT) for each protein.
    
    Args:
        rocklin_df: Rocklin dataframe with columns including WT_name, aa_seq, mut_type
        
    Returns:
        Dictionary mapping WT_name to maximum mutational depth
    """
    max_depth_per_protein = {}
    
    # Get unique proteins (WT_name values)
    unique_proteins = rocklin_df['WT_name'].unique()
    
    for wt_name in unique_proteins:
        # Filter sequences for this protein
        protein_df = rocklin_df[rocklin_df['WT_name'] == wt_name].copy()
        
        # Find wild-type sequence (mut_type == "wt")
        wt_rows = protein_df[protein_df['mut_type'] == 'wt']
        
        if len(wt_rows) == 0:
            logger.warning(f"No wild-type sequence found for protein {wt_name}, skipping")
            continue
        
        if len(wt_rows) > 1:
            logger.warning(
                f"Multiple WT sequences found for protein {wt_name}, using first one"
            )
        
        # Get the wild-type sequence
        wt_seq = wt_rows.iloc[0]['aa_seq']
        
        # Compute Hamming distance from WT to all sequences for this protein
        max_hamming = 0
        for _, row in protein_df.iterrows():
            seq = row['aa_seq']
            if seq == wt_seq:
                continue  # Skip WT itself
            
            try:
                hamming = _hamming_distance(wt_seq, seq)
                max_hamming = max(max_hamming, hamming)
            except ValueError as e:
                logger.warning(
                    f"Skipping sequence for {wt_name} due to length mismatch: {e}"
                )
                continue
        
        max_depth_per_protein[wt_name] = max_hamming
    
    return max_depth_per_protein


def compute_statistics(rocklin_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute all statistics for the Rocklin dataset.
    
    Args:
        rocklin_df: Rocklin dataframe
        
    Returns:
        Dictionary containing all computed statistics
    """
    logger.info("Computing basic statistics...")
    
    # Basic counts
    n_clusters = rocklin_df['WT_cluster'].nunique()
    n_proteins = rocklin_df['WT_name'].nunique()
    n_total_sequences = len(rocklin_df)
    
    logger.info(f"Found {n_clusters} clusters, {n_proteins} proteins, {n_total_sequences} total sequences")
    
    # Sequences per protein
    logger.info("Computing sequences per protein...")
    sequences_per_protein = rocklin_df.groupby('WT_name').size()
    
    seq_per_protein_stats = {
        'mean': float(sequences_per_protein.mean()),
        'median': float(sequences_per_protein.median()),
        'min': int(sequences_per_protein.min()),
        'max': int(sequences_per_protein.max()),
        'std': float(sequences_per_protein.std()),
    }
    
    # Mutational depth per protein
    logger.info("Computing mutational depth per protein...")
    max_depth_per_protein = compute_mutational_depth_per_protein(rocklin_df)
    
    if len(max_depth_per_protein) > 0:
        depth_values = list(max_depth_per_protein.values())
        mutational_depth_stats = {
            'mean': float(np.mean(depth_values)),
            'median': float(np.median(depth_values)),
            'min': int(np.min(depth_values)),
            'max': int(np.max(depth_values)),
            'std': float(np.std(depth_values)),
        }
    else:
        mutational_depth_stats = {
            'mean': 0.0,
            'median': 0.0,
            'min': 0,
            'max': 0,
            'std': 0.0,
        }
    
    stats = {
        'n_clusters': int(n_clusters),
        'n_proteins': int(n_proteins),
        'n_total_sequences': int(n_total_sequences),
        'sequences_per_protein': seq_per_protein_stats,
        'max_mutational_depth_per_protein': max_depth_per_protein,
        'mutational_depth_stats': mutational_depth_stats,
    }
    
    return stats


def plot_sequences_per_protein_distribution(
    rocklin_df: pd.DataFrame,
    output_path: Path,
):
    """
    Create histogram plot of sequences per protein distribution.
    
    Args:
        rocklin_df: Rocklin dataframe
        output_path: Path to save the plot
    """
    logger.info(f"Creating distribution plot: {output_path}")
    
    sequences_per_protein = rocklin_df.groupby('WT_name').size()
    
    plt.figure(figsize=(10, 6))
    plt.hist(sequences_per_protein.values, bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('Number of Sequences per Protein', fontsize=12)
    plt.ylabel('Number of Proteins', fontsize=12)
    plt.title('Distribution of Sequences per Protein in Rocklin Dataset', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    # Add statistics text
    mean_val = sequences_per_protein.mean()
    median_val = sequences_per_protein.median()
    stats_text = f'Mean: {mean_val:.1f}\nMedian: {median_val:.1f}'
    plt.text(
        0.7, 0.95, stats_text,
        transform=plt.gca().transAxes,
        fontsize=10,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    )
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved plot to {output_path}")


def print_summary_statistics(stats: Dict[str, Any]):
    """Print summary statistics to stdout."""
    print("\n" + "="*60)
    print("ROCKLIN DATASET ANALYSIS SUMMARY")
    print("="*60)
    
    print(f"\nBasic Statistics:")
    print(f"  Number of clusters (WT_cluster): {stats['n_clusters']}")
    print(f"  Number of proteins (WT_name): {stats['n_proteins']}")
    print(f"  Total sequences: {stats['n_total_sequences']}")
    
    print(f"\nSequences per Protein:")
    seq_stats = stats['sequences_per_protein']
    print(f"  Mean: {seq_stats['mean']:.2f}")
    print(f"  Median: {seq_stats['median']:.2f}")
    print(f"  Min: {seq_stats['min']}")
    print(f"  Max: {seq_stats['max']}")
    print(f"  Std: {seq_stats['std']:.2f}")
    
    print(f"\nMutational Depth (Max Hamming Distance from WT):")
    depth_stats = stats['mutational_depth_stats']
    print(f"  Mean: {depth_stats['mean']:.2f}")
    print(f"  Median: {depth_stats['median']:.2f}")
    print(f"  Min: {depth_stats['min']}")
    print(f"  Max: {depth_stats['max']}")
    print(f"  Std: {depth_stats['std']:.2f}")
    
    print("\n" + "="*60 + "\n")


def main():
    """Main function to analyze Rocklin dataset."""
    logger.info("Loading Rocklin dataset...")
    rocklin_df = process_rocklin_data()
    logger.info(f"Loaded {len(rocklin_df)} sequences")
    
    # Compute statistics
    stats = compute_statistics(rocklin_df)
    
    # Print summary
    print_summary_statistics(stats)
    
    # Set up output directory
    output_dir = Path("outputs/dataset")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save statistics to JSON
    stats_json_path = output_dir / "rocklin_dataset_stats.json"
    logger.info(f"Saving statistics to {stats_json_path}")
    
    # Convert numpy types to native Python types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        return obj
    
    serializable_stats = convert_to_serializable(stats)
    
    with open(stats_json_path, 'w') as f:
        json.dump(serializable_stats, f, indent=2)
    
    logger.info(f"Saved statistics to {stats_json_path}")
    
    # Create distribution plot
    plot_path = output_dir / "sequences_per_protein_distribution.png"
    plot_sequences_per_protein_distribution(rocklin_df, plot_path)
    
    logger.info("Analysis complete!")


if __name__ == "__main__":
    main()

