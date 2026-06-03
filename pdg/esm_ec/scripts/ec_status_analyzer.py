import torch
import numpy as np
import pickle as pkl
from pathlib import Path
from collections import Counter
from pdg.esm_ec.constants import DATA_FOLDER, SWISSPROT_EC_FOLDER, LEVEL_SETS, SWISSPROT_UNMASKED_DATASET_FOLDER
from pdg.esm_ec.src.data import ECEmbeddingDataset, ModelType

def get_target_ecs_list(
    top_ecs = True,            # Whether to use top most frequent EC classes
    min_ecs = False,           # Whether to use least frequent EC classes
    num_classes = 65,          # Maximum number of EC classes to consider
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

    return target_ecs

def analyze_ec_status(
    mask_level = 0.8,           # Fraction of sequence to mask for generation
    use_tag = False,            # Whether to use sequence tags in guidance
    guidance_temp = 1.0,        # Temperature for guidance sampling
    x1_temp = 0.7,             # Temperature for x1 sampling
    stochasticity = 0.0,       # Level of stochasticity in generation
    num_per_class = 10,        # Number of sequences to generate per EC class
    num_classes = 65,          # Maximum number of EC classes to consider
    top_ecs = True,            # Whether to use top most frequent EC classes
    min_ecs = False,           # Whether to use least frequent EC classes
    unconditional = True,      # Whether to use unconditional generation
    target_ec: str = None,     # Specific EC class to target (if provided)
    step_strategy = "GILLESPIE", # Strategy for sampling steps
    num_steps = None,          # Number of steps for generation (if fixed strategy)
    dt = None,                 # Time step size (if custom strategy)
    level_str: str = "level_4", # EC hierarchy level to use
    contrast: bool = False,    # Whether to use contrastive guidance
    generate_slurm_commands: bool = False, # Whether to generate slurm command examples
):
    # Validate that only one EC selection strategy is used
    assert not (top_ecs and min_ecs), "Cannot use both top_ecs and min_ecs at the same time"
    
    # Convert step strategy to string representation for file naming
    if step_strategy == "ESM":
        step_strategy_str = "8divlen"
    elif step_strategy == "FIXED":
        step_strategy_str = num_steps
    elif step_strategy == "CUSTOM":
        step_strategy_str = int(1 / dt)
    elif step_strategy == "ALL":
        step_strategy_str = "all"
    elif step_strategy == "GILLESPIE":
        step_strategy_str = "gillespie"
    else:
        step_strategy_str = step_strategy.lower()

    # Get consistent list of target ECs
    target_ecs = get_target_ecs_list(
        top_ecs=top_ecs, min_ecs=min_ecs, num_classes=num_classes, 
        target_ec=target_ec, level_str=level_str
    )

    # Construct output file path with all parameter information
    data_file = (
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

    print(f"Analyzing cache file: {data_file}")
    print(f"Total target ECs: {len(target_ecs)}")
    print(f"Target sequences per EC: {num_per_class}")
    print(f"Total target sequences: {len(target_ecs) * num_per_class}")
    print("=" * 60)

    # Check existing cache
    existing_ec_counts = {}
    total_existing_sequences = 0
    
    if data_file.exists():
        with open(data_file, "rb") as f:
            saved = pkl.load(f)
        
        if "target_ec" in saved and saved["target_ec"]:
            existing_ec_counts = Counter(saved["target_ec"])
            total_existing_sequences = len(saved["target_ec"])
        
        print(f"Cache file exists with {total_existing_sequences} sequences")
    else:
        print("Cache file does not exist")

    # Analyze each EC
    completed_ecs = []
    incomplete_ecs = []
    missing_ecs = []
    
    for i, ec in enumerate(target_ecs):
        existing_count = existing_ec_counts.get(ec, 0)
        
        if existing_count >= num_per_class:
            completed_ecs.append((i, ec, existing_count))
        elif existing_count > 0:
            incomplete_ecs.append((i, ec, existing_count))
        else:
            missing_ecs.append((i, ec, existing_count))

    # Print summary
    print(f"\nSTATUS SUMMARY:")
    print(f"Completed ECs: {len(completed_ecs)}/{len(target_ecs)}")
    print(f"Incomplete ECs: {len(incomplete_ecs)}/{len(target_ecs)}")
    print(f"Missing ECs: {len(missing_ecs)}/{len(target_ecs)}")
    print(f"Total existing sequences: {total_existing_sequences}/{len(target_ecs) * num_per_class}")

    # Show detailed status
    if completed_ecs:
        print(f"\n✓ COMPLETED ECs ({len(completed_ecs)}):")
        for idx, ec, count in completed_ecs[:10]:  # Show first 10
            print(f"  ec_idx={idx:2d}: {ec} ({count}/{num_per_class})")
        if len(completed_ecs) > 10:
            print(f"  ... and {len(completed_ecs) - 10} more")

    if incomplete_ecs:
        print(f"\n⚠ INCOMPLETE ECs ({len(incomplete_ecs)}):")
        for idx, ec, count in incomplete_ecs:
            print(f"  ec_idx={idx:2d}: {ec} ({count}/{num_per_class}) - needs {num_per_class - count} more")

    if missing_ecs:
        print(f"\n✗ MISSING ECs ({len(missing_ecs)}):")
        for idx, ec, count in missing_ecs[:10]:  # Show first 10
            print(f"  ec_idx={idx:2d}: {ec} (0/{num_per_class})")
        if len(missing_ecs) > 10:
            print(f"  ... and {len(missing_ecs) - 10} more")

    # List ec_idx values that need to be run
    needed_ec_indices = [idx for idx, ec, count in incomplete_ecs + missing_ecs]
    
    if needed_ec_indices:
        print(f"\nEC_IDX VALUES TO RUN ({len(needed_ec_indices)}):")
        
        # Print in chunks of 20 for readability
        chunk_size = 20
        for i in range(0, len(needed_ec_indices), chunk_size):
            chunk = needed_ec_indices[i:i+chunk_size]
            chunk_str = " ".join(map(str, chunk))
            print(f"  {chunk_str}")
        
        print(f"\nRange: {min(needed_ec_indices)} to {max(needed_ec_indices)}")
        
        # Generate example slurm commands if requested
        if generate_slurm_commands:
            print(f"\nEXAMPLE SLURM COMMANDS:")
            print("# Single job example:")
            print(f"sbatch --job-name=ec_gen_0 your_slurm_script.sh python ec_recovery_generation_single.py --ec_idx 0 --mask_level {mask_level} --num_per_class {num_per_class} --num_classes {num_classes} --top_ecs {top_ecs} --min_ecs {min_ecs} --unconditional {unconditional} --level_str {level_str} --contrast {contrast}")
            
            print("\n# Batch submission script example:")
            print("#!/bin/bash")
            print("for ec_idx in", " ".join(map(str, needed_ec_indices[:5])), "...; do")
            print(f"  sbatch --job-name=ec_gen_$ec_idx your_slurm_script.sh python ec_recovery_generation_single.py --ec_idx $ec_idx --mask_level {mask_level} --num_per_class {num_per_class} --num_classes {num_classes} --top_ecs {top_ecs} --min_ecs {min_ecs} --unconditional {unconditional} --level_str {level_str} --contrast {contrast}")
            print("done")
    else:
        print(f"\n🎉 ALL ECs ARE COMPLETE! No ec_idx values need to be run.")

    print("=" * 60)
    return needed_ec_indices, completed_ecs, incomplete_ecs, missing_ecs

if __name__ == "__main__":
    import fire
    fire.Fire(analyze_ec_status)
