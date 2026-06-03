from pathlib import Path
import pickle as pkl

import torch
import numpy as np

from pdg.esm_ec.constants import SWISSPROT_UNMASKED_DATASET_FOLDER, SWISSPROT_EC_FOLDER, LEVEL_SETS, DATA_FOLDER 
from pdg.esm_ec.src.data import ECEmbeddingDataset, ModelType
from pdg.esm_ec.src.guidance import STEPS_CONFIG


def construct_data_file(class_specific_classifier, combined, cls_1_temp, cls_2_temp, unconditional, natural_language_condition, lora, x1_temp, stochasticity, guidance_temp, use_tag, step_strategy, num_steps, dt, level_str, contrast, mask_level=None, top_ecs=False, min_ecs=False):
        # Parse and validate step strategy
        try:
            step_strategy = STEPS_CONFIG[step_strategy]
        except KeyError:
            raise ValueError(f"Invalid step strategy: {step_strategy}. Must be one of {STEPS_CONFIG._member_names_}")
        
        # Check compatibility with partially unmasked sequences
        if step_strategy != STEPS_CONFIG.GILLESPIE and mask_level is not None and mask_level < 1.0:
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

        if natural_language_condition:
            generation_strategy = "nl_conditioned"
        elif combined:
            generation_strategy = "combined"
        elif lora:
            generation_strategy = "lora"
        elif unconditional:
            generation_strategy = "unconditional"
        elif class_specific_classifier:
            generation_strategy = "class_specific"
        else:
            generation_strategy = "conditional"

        # Construct output file path with all parameter information
        base_data_file = (
            Path(DATA_FOLDER)
            / (
                f"esm3_fm_sequence_recovery_{generation_strategy}_"
                f"{'mask_level_' + str(mask_level) + '_' if mask_level != None else ''}"
                f"guide_{guidance_temp}_"
                f"{'' if generation_strategy != 'combined' else f'cls1temp_{cls_1_temp}_cls2temp_{cls_2_temp}_'}"
                f"x1_temp_{x1_temp}_"
                f"stoch_{stochasticity}_"
                f"tag_{use_tag}_"
                f"steps_{step_strategy_str}_"
                f"{level_str}_"
                f"{'random_ecs_' if not (top_ecs or min_ecs) else ('min_ecs_' if min_ecs else '')}"
                f"contrast_{contrast}.pkl"
            )
        )
        return base_data_file


def get_target_ecs(top_ecs=True, min_ecs=False, num_classes=10, target_ec=None, level_str="level_4"):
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

    return sorted(target_ecs)
