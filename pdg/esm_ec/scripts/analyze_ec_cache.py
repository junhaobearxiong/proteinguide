#!/usr/bin/env python3
"""
Analyze EC cache and determine which ec_idx values need to be run.
This script checks the existing cache and temporary files to determine
which ECs still need samples generated.
"""

import torch
import numpy as np
import pickle as pkl
from pathlib import Path
from collections import Counter
import glob
from pdg.esm_ec.constants import DATA_FOLDER, SWISSPROT_EC_FOLDER, LEVEL_SETS, SWISSPROT_UNMASKED_DATASET_FOLDER
from pdg.esm_ec.src.data import ECEmbeddingDataset, ModelType

def get_target_ecs_list(
    top_ecs = True,            # Whether to use top most frequent EC classes
    min_ecs = False,           # Whether to use least frequent EC classes
    num_classes = 10,          # Maximum number of EC classes to consider
    target_ec: str = None,     # Specific EC class to target (if provided)
    level_str: str = "level_4", # EC hierarchy level to use
):
    """
    Get the consistent list of target ECs for the given parameters.
    This ensures the same EC ordering across multiple script runs.
    """
    # Validate that only one EC selection strategy is used
    assert not (top_ecs and min_ecs), "Cannot use both top_ecs and min_ecs at the same time"
    
    # Load test dataset
    test_dataset = ECEmbeddingDataset.from_file(SWISSPROT_UNMASKED_DATASET_FOLDER, split="test", model=ModelType.ESM3)

    # Set up EC classification level and mappings
    LEVEL_NUM = int(level_str.split("_")[-1])  # Extract level number (1-4)
    get_level_ec = lambda x: ".".join(x.split(".")[:LEVEL_NUM])  # Function to truncate EC to specified level
    NON_ENZ_EC = get_level_ec("EC:0.0.0.0")  # Non-enzymatic class identifier

    # Load EC class mappings
    level_sets = pkl.load(open(SWISSPROT_EC_FOLDER / LEVEL_SETS, "rb"))
    idx_to_ec = level_sets[level_str]
    ec_to_idx = {get_level_ec(ec): i for i, ec in idx_to_ec.items()}

    # Determine target EC classes based on selection strategy
    if target_ec is None:
        if top_ecs:
            # Use most frequent EC classes
            target_ecs = pkl.load(open(SWISSPROT_EC_FOLDER / "top_k_ecs.pkl", "rb"))
            target_ecs = [get_level_ec(ec) for ec in target_ecs]
            target_ecs = target_ecs[:1 + num_classes] # 1 is for the non-enzymatic class
            target_ecs = list(set(target_ecs) - set([NON_ENZ_EC]))
        elif min_ecs:
            # Use least frequent EC classes from test set
            train_dataset = ECEmbeddingDataset.from_file(SWISSPROT_UNMASKED_DATASET_FOLDER, split="train", model=ModelType.ESM3)
            non_neg_rows = torch.nonzero(test_dataset.labels_4.sum(dim=1) > 0).squeeze(1)
            label_counts = torch.sum(test_dataset.labels_4[non_neg_rows], dim=0)
            test_labels = torch.nonzero(label_counts > 0).squeeze(1)
            target_ecs = [get_level_ec(idx_to_ec[i]) for i in test_labels.tolist()]
            target_ecs = sorted(target_ecs, key=lambda x: label_counts[ec_to_idx[x]].item()) # Sort by frequency (ascending)
            target_ecs = target_ecs[:num_classes] # Take least frequent classes
        else:
            # Randomly select EC classes from test set
            non_neg_rows = torch.nonzero(test_dataset.labels_4.sum(dim=1) > 0).squeeze(1)
            test_labels = torch.nonzero(torch.sum(test_dataset.labels_4[non_neg_rows], dim=0) > 0).squeeze(1)
            test_ecs = [get_level_ec(idx_to_ec[i]) for i in test_labels.tolist()]
            target_ecs = sorted(list(set(test_ecs) - {NON_ENZ_EC}))
            np.random.seed(42)  # Set seed for reproducibility
            # Randomly select 10 target ECs from the available ECs
            target_ecs = np.random.choice(target_ecs, size=min(10, len(target_ecs)), replace=False).tolist()
    else:
        # Use specific target EC if provided
        target_ecs = [target_ec]

    return sorted(target_ecs)

def analyze_cache(
    mask_level = 0.8,           # Fraction of sequence to mask for generation
    use_tag = False,            # Whether to use sequence tags in guidance
    guidance_temp = 1.0,        # Temperature for guidance sampling
    x1_temp = 0.7,             # Temperature for x1 sampling
    stochasticity = 0.0,       # Level of stochasticity in generation
    num_per_class = 10,        # Number of sequences to generate per EC class
    num_classes = 10,          # Maximum number of EC classes to consider
    top_ecs = True,            # Whether to use top most frequent EC classes
    min_ecs = False,           # Whether to use least frequent EC classes
    unconditional = True,      # Whether to use unconditional generation
    target_ec: str = None,     # Specific EC class to target (if provided)
    step_strategy = "GILLESPIE", # Strategy for sampling steps
    num_steps = None,          # Number of steps for generation (if fixed strategy)
    dt = None,                 # Time step size (if custom strategy)
    level_str: str = "level_4", # EC hierarchy level to use
    contrast: bool = False,    # Whether to use contrastive guidance
):
    """
    Analyze the cache and determine which ec_idx values need to be run.
    Automatically merges and cleans up any temporary files before analyzing.
    """
    # Get the target ECs list (same as single EC script)
    target_ecs = get_target_ecs_list(
        top_ecs=top_ecs, min_ecs=min_ecs, num_classes=num_classes,
        target_ec=target_ec, level_str=level_str
    )
    
    # Convert step strategy to string representation for file naming
    from pdg.esm_ec.src.guidance import STEPS_CONFIG
    try:
        step_strategy_enum = STEPS_CONFIG[step_strategy]
    except KeyError:
        raise ValueError(f"Invalid step strategy: {step_strategy}")
    
    if step_strategy_enum == STEPS_CONFIG.ESM:
        step_strategy_str = "8divlen"
    elif step_strategy_enum == STEPS_CONFIG.FIXED:
        step_strategy_str = num_steps
    elif step_strategy_enum == STEPS_CONFIG.CUSTOM:
        step_strategy_str = int(1 / dt)
    elif step_strategy_enum == STEPS_CONFIG.ALL:
        step_strategy_str = "all"
    elif step_strategy_enum == STEPS_CONFIG.GILLESPIE:
        step_strategy_str = "gillespie"
    
    # Construct base file path
    base_data_file = (
        Path(DATA_FOLDER)
        / (
            f"esm3_fm_sequence_recovery_{'un' if unconditional else ''}conditional_"
            f"mask_level_{mask_level}_"
            f"guide_{guidance_temp}_"
            f"x1_temp_{x1_temp}_"
            f"stoch_{stochasticity}_"
            f"tag_{use_tag}_"
            f"steps_{step_strategy_str}_"
            f"{level_str}_"
            f"{'random_ecs_' if not (top_ecs or min_ecs) else ('min_ecs_' if min_ecs else '')}"
            f"contrast_{contrast}.pkl"
        )
    )
    
    print(f"Base data file: {base_data_file}")
    print(f"Target ECs ({len(target_ecs)}): {target_ecs}")
    print(f"Samples needed per EC: {num_per_class}")
    
    # First, automatically merge any temporary files
    temp_pattern = f"{base_data_file.stem}_temp_*.pkl"
    temp_files = list(base_data_file.parent.glob(temp_pattern))
    
    if temp_files:
        print(f"\nFound {len(temp_files)} temporary files - merging automatically...")
        try:
            from merge_ec_results import merge_results
        except ImportError:
            # Try relative import if absolute doesn't work
            import sys
            import os
            sys.path.append(os.path.dirname(os.path.abspath(__file__)))
            from merge_ec_results import merge_results
        
        merge_results(str(base_data_file), str(base_data_file), cleanup_temp_files=True)
        print("Temporary files merged and cleaned up.")
    
    # Now analyze the merged cache
    all_ec_counts = Counter()
    
    # Load main cache file if it exists
    if base_data_file.exists():
        print(f"\nLoading cache file...")
        with open(base_data_file, "rb") as f:
            saved = pkl.load(f)
        if "target_ec" in saved and saved["target_ec"]:
            existing_counts = Counter(saved["target_ec"])
            all_ec_counts.update(existing_counts)
            print(f"Found {len(saved['target_ec'])} existing sequences in cache")
            
            # Debug: Show all ECs in cache vs target ECs
            cache_ecs = set(existing_counts.keys())
            target_ecs_set = set(target_ecs)
            extra_ecs = cache_ecs - target_ecs_set
            missing_ecs = target_ecs_set - cache_ecs
            
            if extra_ecs:
                print(f"Cache contains {len(extra_ecs)} ECs not in current target list:")
                for ec in sorted(extra_ecs):
                    print(f"  {ec}: {existing_counts[ec]} sequences")
            
            if missing_ecs:
                print(f"Target list contains {len(missing_ecs)} ECs not in cache:")
                for ec in sorted(missing_ecs):
                    print(f"  {ec}: 0 sequences")
    else:
        print(f"\nNo existing cache file found")
    
    # Analyze what's missing
    missing_ec_indices = []
    completed_ecs = []
    partial_ecs = []
    
    print(f"\n{'EC':<15} {'Current':<8} {'Needed':<8} {'Status'}")
    print("-" * 50)
    
    for i, ec in enumerate(target_ecs):
        current_count = all_ec_counts.get(ec, 0)
        needed_count = max(0, num_per_class - current_count)
        
        if current_count >= num_per_class:
            status = "✓ Complete"
            completed_ecs.append(ec)
        elif current_count > 0:
            status = "⚠ Partial"
            partial_ecs.append(ec)
            missing_ec_indices.append(i)
        else:
            status = "✗ Missing"
            missing_ec_indices.append(i)
        
        print(f"{ec:<15} {current_count:<8} {needed_count:<8} {status}")
    
    # Summary
    print(f"\n=== SUMMARY ===")
    print(f"Total ECs: {len(target_ecs)}")
    print(f"Completed ECs: {len(completed_ecs)}")
    print(f"Partial ECs: {len(partial_ecs)}")
    print(f"Missing ECs: {len(target_ecs) - len(completed_ecs) - len(partial_ecs)}")
    
    # Debug: Show sequence count breakdown
    target_sequences_in_cache = sum(all_ec_counts.get(ec, 0) for ec in target_ecs)
    total_sequences_in_cache = sum(all_ec_counts.values())
    
    print(f"Total sequences found: {total_sequences_in_cache}")
    print(f"Sequences for target ECs: {target_sequences_in_cache}")
    print(f"Extra sequences (non-target ECs): {total_sequences_in_cache - target_sequences_in_cache}")
    print(f"Total sequences needed: {len(target_ecs) * num_per_class}")
    
    if missing_ec_indices:
        print(f"\n=== COMMANDS TO RUN ===")
        print(f"You need to run ec_idx values: {missing_ec_indices}")
        print(f"\nExample SLURM commands:")
        for ec_idx in missing_ec_indices[:5]:  # Show first 5 as examples
            print(f"sbatch --job-name=ec_{ec_idx} your_slurm_script.sh --ec_idx {ec_idx}")
        if len(missing_ec_indices) > 5:
            print(f"... and {len(missing_ec_indices) - 5} more")
        
        print(f"\nAfter all jobs complete, merge results with:")
        print(f"python merge_ec_results.py {base_data_file} --cleanup")
    else:
        print(f"\n✅ All ECs are complete! No additional jobs needed.")
    
    return missing_ec_indices, target_ecs, all_ec_counts

if __name__ == "__main__":
    import fire
    fire.Fire(analyze_cache)
