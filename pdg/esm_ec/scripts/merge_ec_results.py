#!/usr/bin/env python3
"""
Merge temporary EC generation results from parallel jobs into a single file.
This script safely combines results from multiple temporary files created by 
ec_recovery_generation_single.py runs.
"""

import torch
import numpy as np
import pickle as pkl
from pathlib import Path
from collections import Counter
import glob
import argparse

def merge_results(base_file_pattern: str, output_file: str = None, cleanup_temp_files: bool = False):
    """
    Merge all temporary files matching the pattern into a single result file.
    
    Args:
        base_file_pattern: Pattern to match base filename (without _temp_* suffix)
        output_file: Output filename (if None, uses the base pattern name)
        cleanup_temp_files: Whether to delete temporary files after merging
    """
    
    base_file = Path(base_file_pattern)
    if output_file is None:
        output_file = base_file
    else:
        output_file = Path(output_file)
    
    # Find all temporary files for this base pattern
    temp_pattern = f"{base_file.stem}_temp_*.pkl"
    temp_files = list(base_file.parent.glob(temp_pattern))
    
    print(f"Base file: {base_file}")
    print(f"Found {len(temp_files)} temporary files to merge:")
    for tf in temp_files:
        print(f"  {tf}")
    
    if not temp_files and not base_file.exists():
        print("No files found to merge!")
        return
    
    # Initialize merged data structure
    keys = ["sequences", "structures", "plddt_mean", "plddt_median", "plddt_min", "plddt_max", "plddt_std", "ptm", "target_ec", "paths", "logits_px", "logits_pyx"]
    merged = {k: [] for k in keys}
    
    # Load existing base file if it exists
    if base_file.exists():
        print(f"Loading existing base file: {base_file}")
        with open(base_file, "rb") as f:
            base_data = pkl.load(f)
        
        # Add base file data to merged results
        for k in keys:
            if k in base_data and base_data[k] is not None:
                merged[k].extend(base_data[k])
    
    # Process each temporary file
    for temp_file in temp_files:
        print(f"Processing {temp_file}")
        try:
            with open(temp_file, "rb") as f:
                temp_data = pkl.load(f)
            
            # Add temporary file data to merged results
            for k in keys:
                if k in temp_data and temp_data[k] is not None:
                    if isinstance(temp_data[k], list):
                        merged[k].extend(temp_data[k])
                    else:
                        merged[k].append(temp_data[k])
                        
        except Exception as e:
            print(f"Error processing {temp_file}: {e}")
            continue
    
    # Print merge statistics
    total_sequences = len(merged["sequences"])
    if merged["target_ec"]:
        ec_counts = Counter(merged["target_ec"])
        unique_ecs = len(ec_counts)
        print(f"\nMerge Results:")
        print(f"Total sequences: {total_sequences}")
        print(f"Unique ECs: {unique_ecs}")
        print(f"Sequences per EC:")
        for ec, count in sorted(ec_counts.items()):
            print(f"  {ec}: {count}")
    else:
        print(f"\nMerge Results: {total_sequences} sequences (no EC information)")
    
    # Save merged results
    print(f"\nSaving merged results to: {output_file}")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "wb") as f:
        pkl.dump(merged, f)
    
    # Cleanup temporary files if requested
    if cleanup_temp_files:
        print(f"\nCleaning up {len(temp_files)} temporary files...")
        for temp_file in temp_files:
            try:
                temp_file.unlink()
                print(f"Deleted: {temp_file}")
            except Exception as e:
                print(f"Failed to delete {temp_file}: {e}")
    
    print(f"\nMerge completed successfully!")
    return str(output_file)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge temporary EC generation results")
    parser.add_argument("base_file", help="Base filename pattern to merge")
    parser.add_argument("-o", "--output", help="Output filename (default: same as base_file)")
    parser.add_argument("-c", "--cleanup", action="store_true", help="Delete temporary files after merging")
    
    args = parser.parse_args()
    
    merge_results(args.base_file, args.output, args.cleanup)
