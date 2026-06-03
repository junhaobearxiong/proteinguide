import torch
import numpy as np
import pickle as pkl
from tqdm import tqdm
from pathlib import Path
from collections import Counter
from esm.models.esm3 import ESM3
from pdg.esm_ec.src.model import ESM1b_Embedding, SingleClassifier
from pdg.esm_ec.constants import DATA_FOLDER, SWISSPROT_EC_FOLDER, LEVEL_SETS, SWISSPROT_UNMASKED_DATASET_FOLDER
from pdg.esm_ec.src.data import ECEmbeddingDataset, ModelType
from pdg.esm_ec.src.guidance import esm3_class_guide_seq
from pdg.esm_ec.src.eval import get_esm3_structs
from pdg.esm_ec.src.utils import mask
from pdg.esm_ec.src.guidance import STEPS_CONFIG

def main(
    mask_level = 0.8,           # Fraction of sequence to mask for generation
    use_tag = False,            # Whether to use tag to do approximate guidance
    guidance_temp = 1.0,        # Temperature for guidance sampling
    x1_temp = 0.7,             # Temperature for x1 sampling
    stochasticity = 0.0,       # Level of stochasticity in generation
    num_per_class = 10,        # Number of sequences to generate per EC class
    num_classes = 10,          # Maximum number of EC classes to consider
    top_ecs = True,            # Whether to use top most frequent EC classes
    min_ecs = False,           # Whether to use least frequent EC classes
    batch_size = 3,            # Batch size for generation
    unconditional = True,      # Whether to use unconditional generation
    target_ec: str = None,     # Specific EC class to target (if provided)
    step_strategy = "GILLESPIE", # Strategy for sampling steps
    num_steps = None,          # Number of steps for generation (if fixed strategy)
    dt = None,                 # Time step size (if custom strategy)
    exit_after_patch = False,  # Whether to exit after patching existing data
    level_str: str = "level_4", # EC hierarchy level to use
    contrast: bool = False,    # Whether to use contrastive guidance
    predictor_hash: str = "mrdh1641", # Hash identifier for the classifier model
    dataset: str = "cond_success", # Dataset to use
):
    # Validate that only one EC selection strategy is used
    assert not (top_ecs and min_ecs), "Cannot use both top_ecs and min_ecs at the same time"
    
    # Parse and validate step strategy
    try:
        step_strategy = STEPS_CONFIG[step_strategy]
    except KeyError:
        raise ValueError(f"Invalid step strategy: {step_strategy}. Must be one of {STEPS_CONFIG._member_names_}")
    
    # Check compatibility with partially unmasked sequences
    if step_strategy != STEPS_CONFIG.GILLESPIE:
        raise NotImplementedError("Only GILLESPIE can deal with partially unmasked sequences for now.")
    
    # Convert step strategy to string representation for file naming
    if step_strategy == STEPS_CONFIG.ESM:
        step_strategy_str = "8divlen"
    elif step_strategy == STEPS_CONFIG.FIXED:
        step_strategy_str = num_steps
    elif step_strategy == STEPS_CONFIG.CUSTOM:
        step_strategy_str = int(1 / dt)
    elif step_strategy == STEPS_CONFIG.ALL:
        step_strategy_str = "all"
    elif step_strategy == STEPS_CONFIG.GILLESPIE:
        step_strategy_str = "gillespie"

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
            f"{'' if dataset == 'swissprot' else (dataset + '_')}"
            f"contrast_{contrast}.pkl"
        )
    )
    print(f"Data file: {data_file}")
    
    # Initialize ESM3 model and move to GPU
    device = "cuda"
    esm = ESM3.from_pretrained("esm3-sm-open-v1").to(device)
    esm.to(dtype=torch.float32)

    # Set up EC classification level and mappings
    LEVEL_NUM = int(level_str.split("_")[-1])  # Extract level number (1-4)
    get_level_ec = lambda x: ".".join(x.split(".")[:LEVEL_NUM])  # Function to truncate EC to specified level
    NON_ENZ_EC = get_level_ec("EC:0.0.0.0")  # Non-enzymatic class identifier

    # Load EC class mappings
    level_sets = pkl.load(open(SWISSPROT_EC_FOLDER / LEVEL_SETS, "rb"))
    idx_to_ec = level_sets[level_str]
    ec_to_idx = {get_level_ec(ec): i for i, ec in idx_to_ec.items()}

    # Load test dataset
    if dataset == "swissprot":
        test_dataset = ECEmbeddingDataset.from_file(SWISSPROT_UNMASKED_DATASET_FOLDER, split="test", model=ModelType.ESM3)
    elif dataset == "cond_success":
        from collections import namedtuple
        DatasetSplit = namedtuple("DatasetSplit", ["sequences", "labels_4"])
        generation_cache_file = Path(DATA_FOLDER) / "cond_1.0.pkl"
        generation_cache = pkl.load(open(generation_cache_file, "rb"))
        labels = [ec_to_idx[ec] for ec in generation_cache["ec"]]
        labels = torch.nn.functional.one_hot(torch.tensor(labels), num_classes=len(level_sets["level_4"]))
        test_dataset = DatasetSplit(
            sequences=generation_cache["sequences"],
            labels_4=labels
        )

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
            print("Num generations per class")
            print([label_counts[ec_to_idx[ec]].item() for ec in target_ecs])
            print(sum([label_counts[ec_to_idx[ec]].item() for ec in target_ecs]))

            # Print training set statistics for comparison
            train_label_counts = torch.sum(train_dataset.labels_4, dim=0)
            target_train_counts = [train_label_counts[ec_to_idx[ec]].item() for ec in target_ecs]
            print("Num training samples per class")
            print(target_train_counts)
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

    print(f"Number of total samples: {num_per_class * len(target_ecs)}")

    # Define keys for data storage
    keys = ["sequences", "structures", "plddt_mean", "plddt_median", "plddt_min", "plddt_max", "plddt_std", "ptm", "target_ec", "paths", "logits_px", "logits_pyx"]
    struct_keys = ["structures", "plddt_mean", "plddt_median", "plddt_min", "plddt_max", "plddt_std", "ptm"]

    # Check existing cache and filter out completed target ECs
    existing_ec_counts = {}
    total_existing_sequences = 0
    if data_file.exists():
        with open(data_file, "rb") as f:
            saved = pkl.load(f)
            
        # Count existing samples per target EC
        if "target_ec" in saved and saved["target_ec"]:
            existing_ec_counts = Counter(saved["target_ec"])
            total_existing_sequences = len(saved["target_ec"])
            
        # Filter out target ECs that already have enough samples
        original_target_ecs = target_ecs.copy()
        target_ecs = [ec for ec in target_ecs if existing_ec_counts.get(ec, 0) < num_per_class]
        
        completed_ecs = [ec for ec in original_target_ecs if ec not in target_ecs]
        if completed_ecs:
            print(f"Skipping {len(completed_ecs)} already completed target ECs: {completed_ecs}")
        if not target_ecs:
            print("All target ECs already have sufficient samples. Nothing to generate.")
            return
            
        print(f"Remaining target ECs to process: {len(target_ecs)}")
        for ec in target_ecs:
            existing_count = existing_ec_counts.get(ec, 0)
            remaining = num_per_class - existing_count
            print(f"  {ec}: {existing_count}/{num_per_class} existing, will generate {remaining} more")
    else:
        original_target_ecs = target_ecs.copy()
        completed_ecs = []

    # Print initial progress summary
    total_target_ecs = len(original_target_ecs)
    completed_ec_count = len(completed_ecs)
    remaining_ec_count = len(target_ecs)
    total_sequences_needed = num_per_class * total_target_ecs
    remaining_sequences_needed = sum(num_per_class - existing_ec_counts.get(ec, 0) for ec in target_ecs)
    
    print(f"\n=== PROGRESS SUMMARY ===")
    print(f"Total sequences existing: {total_existing_sequences}/{total_sequences_needed}")
    print(f"Completed ECs: {completed_ec_count}/{total_target_ecs}")
    print(f"Remaining ECs: {remaining_ec_count}/{total_target_ecs}")
    print(f"Sequences left to generate: {remaining_sequences_needed}")
    print(f"========================\n")

    # Initialize classifier for guidance
    label_mask = list(range(len(level_sets["level_4"])))
    classifier = SingleClassifier(classifier_hash=predictor_hash, levels_dict=level_sets, label_mask=label_mask, time_disc=2.0)

    # Move models to GPU
    esm.to(device)
    classifier.to(device)
    
    # Generate sequences for each target EC class
    for ec in tqdm(target_ecs, desc="Target EC progress"):
        # Get the index for current EC class
        idx = ec_to_idx[ec]
        
        # Calculate how many samples we still need for this EC
        existing_count = existing_ec_counts.get(ec, 0)
        samples_needed = num_per_class - existing_count
        
        if samples_needed <= 0:
            continue  # Skip if we already have enough samples
        
        # Select appropriate label tensor based on hierarchy level
        if level_str == "level_1":
            labels = test_dataset.labels_1
        elif level_str == "level_2":
            labels = test_dataset.labels_2
        elif level_str == "level_3":
            labels = test_dataset.labels_3
        elif level_str == "level_4":
            labels = test_dataset.labels_4
            
        # Find sequences that belong to the target EC class
        indices = torch.nonzero(labels[:, idx] == 1).squeeze(1)
        sequence_indices = np.random.choice(indices, size=min(samples_needed, len(indices)), replace=False)
        
        # Handle case where there aren't enough sequences
        if len(sequence_indices) < samples_needed:
            # print(f"Not enough sequences for {ec}: {len(sequence_indices)} < {samples_needed}, continuing with {len(sequence_indices)}")
            print(f"Sampling with replacement because < {samples_needed} sequences available for {ec}")
            sequence_indices = np.random.choice(indices, size=samples_needed, replace=True)

        # Get sequences and create masked versions for generation
        sequences = [test_dataset.sequences[i] for i in sequence_indices]
        mask_num = [int(len(s) * mask_level) for s in sequences]
        masked_seqs = [mask(s, mask_num=m) for s, m in zip(sequences, mask_num)]

        # Process sequences in batches
        for batch_st in range(0, len(masked_seqs), batch_size):
            batch_seqs = masked_seqs[batch_st:batch_st+batch_size]
            
            # Generate sequences using guided sampling
            samples = esm3_class_guide_seq(
                esm, classifier, target_class=(LEVEL_NUM - 1, idx), masked_sequences=batch_seqs, progress_bar=True,
                guide_temp=guidance_temp, use_tag=use_tag, batch_size=batch_size, x1_temp=x1_temp,
                stochasticity=stochasticity, num_classes=len(idx_to_ec), steps_strategy=step_strategy,
                dt=dt, num_steps=num_steps, contrast=contrast, verbose=True, unconditional=unconditional,
            )
            sampled_seqs, sampled_paths, logits_px, logits_pyx = samples
            
            # Skip batch if any sequence exceeds maximum length
            if any([len(s) > ESM1b_Embedding.ESM_MAX_LEN for s in sampled_seqs]):
                print(f"Sampled sequence length exceeds max length: {ESM1b_Embedding.ESM_MAX_LEN}")
                continue

            # Generate 3D structures and compute quality metrics
            sampled_structs, plddt, ptm = get_esm3_structs(esm, sampled_seqs)

            # Handle existing data file - load and potentially patch missing structure data
            if data_file.exists():
                with open(data_file, "rb") as f:
                    saved = pkl.load(f)
                    
                # Check if structure data is missing and regenerate if needed
                if not all(k in saved for k in struct_keys):
                    for k in struct_keys:
                        if k in saved: # Remove existing incomplete data
                            del saved[k]
                        saved[k] = []
                    # Regenerate structures for all existing sequences
                    for i in tqdm(range(0, len(saved["sequences"]), batch_size), desc="Regenerating structures"):
                        prev_struct, prev_plddt, prev_ptm = get_esm3_structs(esm, saved["sequences"][i:i+batch_size])
                        saved["structures"].extend(prev_struct)
                        saved["plddt_mean"].extend([plddt.mean().item() for plddt in prev_plddt])
                        saved["plddt_median"].extend([plddt.median().item() for plddt in prev_plddt])
                        saved["plddt_min"].extend([plddt.min().item() for plddt in prev_plddt])
                        saved["plddt_max"].extend([plddt.max().item() for plddt in prev_plddt])
                        saved["plddt_std"].extend([plddt.std().item() for plddt in prev_plddt])
                        saved["ptm"].extend([p.item() for p in prev_ptm])
                        
                # Check for any other missing keys and pad with None
                if not all(k in saved for k in keys):
                    print(f"Missing keys in {data_file}: {keys}")
                    print("Padding with None")
                    for k in keys:
                        if k not in saved:
                            saved[k] = [None] * len(saved["sequences"])
                            
                # Save patched data
                with open(data_file, "wb") as f:
                    pkl.dump(saved, f)
                    
                # Exit early if only patching was requested
                if exit_after_patch:
                    print("Exiting after patching data file")
                    return
            else:
                # Initialize new data structure
                keys = ["sequences", "structures", "plddt_mean", "plddt_median", "plddt_min", "plddt_max", "plddt_std", "ptm", "target_ec", "paths", "logits_px", "logits_pyx"]
                saved = {k: [] for k in keys}

            # Add new batch data to saved results
            saved["sequences"].extend(sampled_seqs)
            saved["structures"].extend(sampled_structs)
            saved["plddt_mean"].extend([plddt.mean().item() for plddt in plddt])
            saved["plddt_median"].extend([plddt.median().item() for plddt in plddt])
            saved["plddt_min"].extend([plddt.min().item() for plddt in plddt])
            saved["plddt_max"].extend([plddt.max().item() for plddt in plddt])
            saved["plddt_std"].extend([plddt.std().item() for plddt in plddt])
            saved["ptm"].extend([p.item() for p in ptm])
            saved["target_ec"].extend([ec] * len(sampled_seqs))
            saved["paths"].extend(sampled_paths)
            saved["logits_px"].extend(logits_px)
            saved["logits_pyx"].extend(logits_pyx)

            # Save updated data to file
            with open(data_file, "wb") as f:
                pkl.dump(saved, f)

            # Update and print progress after each batch
            current_total_sequences = len(saved["sequences"])
            current_ec_counts = Counter(saved["target_ec"]) if saved["target_ec"] else {}
            current_completed_ecs = [ec for ec in original_target_ecs if current_ec_counts.get(ec, 0) >= num_per_class]
            current_remaining_ecs = [ec for ec in original_target_ecs if current_ec_counts.get(ec, 0) < num_per_class]
            
            sequences_generated_this_batch = len(sampled_seqs)
            current_remaining_sequences = sum(max(0, num_per_class - current_ec_counts.get(ec, 0)) for ec in original_target_ecs)
            
            print(f"Generated {sequences_generated_this_batch} sequences for {ec}")
            print(f"Total saved sequences: {current_total_sequences} | "
                  f"Progress: {current_total_sequences}/{total_sequences_needed} | "
                  f"Completed ECs: {len(current_completed_ecs)}/{total_target_ecs} | "
                  f"Remaining ECs: {len(current_remaining_ecs)}/{total_target_ecs} | "
                  f"Sequences left: {current_remaining_sequences}")
        
        # Check if this EC is now complete after all batches
        final_ec_count = current_ec_counts.get(ec, 0) if 'current_ec_counts' in locals() else existing_ec_counts.get(ec, 0)
        if final_ec_count >= num_per_class:
            print(f"✓ EC {ec} completed with {final_ec_count}/{num_per_class} sequences")
        else:
            print(f"⚠ EC {ec} partially completed with {final_ec_count}/{num_per_class} sequences")

    # Final progress summary
    if data_file.exists():
        with open(data_file, "rb") as f:
            final_saved = pkl.load(f)
        final_total_sequences = len(final_saved["sequences"]) if "sequences" in final_saved else 0
        final_ec_counts = Counter(final_saved["target_ec"]) if "target_ec" in final_saved and final_saved["target_ec"] else {}
        final_completed_ecs = [ec for ec in original_target_ecs if final_ec_counts.get(ec, 0) >= num_per_class]
        final_remaining_ecs = [ec for ec in original_target_ecs if final_ec_counts.get(ec, 0) < num_per_class]
        
        print(f"\n=== FINAL SUMMARY ===")
        print(f"Total sequences generated: {final_total_sequences}/{total_sequences_needed}")
        print(f"Completed ECs: {len(final_completed_ecs)}/{total_target_ecs}")
        print(f"Remaining ECs: {len(final_remaining_ecs)}/{total_target_ecs}")
        if final_remaining_ecs:
            print(f"ECs still needing samples: {final_remaining_ecs}")
        print(f"=====================\n")

if __name__ == "__main__":
    import fire
    fire.Fire(main)