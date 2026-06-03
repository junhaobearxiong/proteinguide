import random
from pathlib import Path
import pickle as pkl

from esm.models.esm3 import ESM3
from tqdm import tqdm
from pdg.esm_ec.constants import DATA_FOLDER
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pdg.esm_ec.src.guidance import STEPS_CONFIG
from pdg.esm_ec.src.utils import get_level_ec, find_masked_match
from pdg.esm_ec.constants import SWISSPROT_EC_FOLDER, LEVEL_SETS, SWISSPROT_UNMASKED_DATASET_FOLDER
from pdg.esm_ec.src.model import HierarchicalAggregation
from pdg.esm_utils.inverse_folding_utils import hamming_distance
from pdg.esm_ec.src.data import ECEmbeddingDataset, ModelType, ECMaskedSequenceDataset
from pdg.esm_ec.src.eval import get_clean_labels, get_esm3_structs, get_predictor_labels
from pdg.esm_ec.src.script_utils import construct_data_file
level_sets = pkl.load(open(SWISSPROT_EC_FOLDER / LEVEL_SETS, "rb"))
h = HierarchicalAggregation(levels_dict=level_sets, classifier=None)

def load_experiment_data(
    data_file = None,
    mask_level = 0.5,
    use_tag = False,
    guidance_temp = 1.0,
    x1_temp = 0.7,
    stochasticity = 0.0,
    unconditional = True,
    natural_language_condition = False,
    step_strategy = "GILLESPIE",
    num_steps = None,
    dt = None,
    level_str: str = "level_4",
    contrast: bool = False,
    top_ecs: bool = False,
    min_ecs: bool = False,
):
    if data_file is None:
        data_file = construct_data_file(
            False, False, None, None, unconditional, natural_language_condition,
            False, x1_temp, stochasticity, guidance_temp, use_tag, step_strategy,
            num_steps, dt, level_str, contrast, mask_level=mask_level,
            top_ecs=top_ecs, min_ecs=min_ecs
        )
    else:
        data_file = Path(data_file)
    print(f"Data file: {data_file}")
    with open(data_file, "rb") as f:
        data = pkl.load(f)
    print(f"Loaded {len(data['sequences'])} sequences from {data_file}")
    return data

# def eval_by_level(experiment_data, guidance_level, label, clean=True):
def eval_by_level(experiment_data, guidance_level, label, clean=False):
    # Print five random sequences from unconditional samples
    print(f"{label} Samples:")
    idx_to_ec = level_sets[f"level_{guidance_level}"]
    idx_to_ec = {k: get_level_ec(v, guidance_level) for k, v in idx_to_ec.items()}
    seqs = experiment_data['sequences']
    S = len(seqs)
    print(f"Number of sequences: {S}")
    # targets = experiment_data['target_ec']
    # logit_pyx_STC = experiment_data["logits_pyx"]
    # logit_pyx_SC = torch.stack([l[-1] for l in logit_pyx_STC])
    all_indices = list(range(S))
    success_indices = []
    labels = experiment_data["target_ec"]
    if clean:
        preds, pred_probs = get_clean_labels(seqs)
        labels = [[l.replace("EC:", "")] for l in labels]
    else:
        preds, pred_probs = get_predictor_labels(seqs)

    level_matches = [[] for _ in range(4)]
    for i in range(len(all_indices)):
        idx = all_indices[i]
        for level in range(1, 5):
            pred_level = []
            for pred in preds[idx]:
                if isinstance(pred, list):
                    pred_level.append([
                        get_level_ec(p, level)
                        for p in pred
                    ])
                else:
                    pred_level.append(get_level_ec(pred, level))
            target_level = [get_level_ec(l, level).replace("EC:", "") for l in labels[idx]]
            # if any(pred_level == l for l in target_level):
            if set(pred_level).intersection(set(target_level)) == set(target_level):
                level_matches[level-1].append(idx)

    print("Level Matches:")
    for level in range(1, 5):
        print(f"Level {level}: {len(level_matches[level-1])} matches")

    print(f"{100 * len(level_matches[level-1]) / len(all_indices):.2f}% Accuracy at Level {level}")
    success_indices = level_matches[guidance_level - 1]

    return success_indices


def eval_by_top_n(experiment_data, guidance_level, n_top, n_total, target_labels, gen_labels=None, use_clean=True):
    idx_to_ec = level_sets[f"level_{guidance_level}"]
    idx_to_ec = {k: get_level_ec(v, guidance_level) for k, v in idx_to_ec.items()}
    ec_to_idx = {v: k for k, v in idx_to_ec.items()}
    all_seqs = experiment_data['sequences']
    S = len(all_seqs)
    print(f"Number of sequences: {S}")
    success_indices = []
    indices = []
    all_indices = list(range(S))
    if use_clean:
        sample_preds, pred_probs = get_clean_labels(all_seqs)
        logit_pyx_STC = experiment_data["logits_pyx"]
        logit_pyx_SC = torch.stack([l[-1] for l in logit_pyx_STC])
    else:
        sample_preds, pred_probs = get_predictor_labels(all_seqs)
        logit_pyx_SC = pred_probs


    # best of n resampling, get n_total random samples
    # then pick the n with highest logit_pyc_SC[target]
    # generate the preds and labels lists using the sample_preds and sample_labels accordingly
    preds = []
    labels = []
    for target in target_labels:
        if gen_labels is None:
            class_seqs = all_seqs
            class_indices = all_indices
        else:
            class_seqs = [s for i, s in enumerate(all_seqs) if gen_labels[i] == target]
            class_indices = [i for i, s in enumerate(all_seqs) if gen_labels[i] == target]
        class_logits_pyx_SC = logit_pyx_SC[all_indices]
        class_preds = [sample_preds[i] for i in class_indices]
        if len(class_seqs) < n_total:
            print(f"Warning: Not enough sequences for class {target}, found {len(class_seqs)}, needed {n_total}")
            continue
        n_idx = np.random.choice(range(len(class_seqs)), n_total, replace=True)
        n_idx = torch.tile(torch.tensor(n_idx), (class_logits_pyx_SC.shape[1], 1)).T
        logits = torch.gather(class_logits_pyx_SC, dim=0, index=n_idx)
        top_k = torch.topk(logits[:, ec_to_idx[target]], n_top)
        top_idx = top_k.indices
        preds.extend([class_preds[n_idx[i, 0]] for i in top_idx])
        labels.extend([[target]] * n_top)
        indices.extend([class_indices[n_idx[i, 0]] for i in top_idx])
        target = target.replace("EC:", "")
        n_success = sum([
            1 for i in top_idx
            if target in class_preds[n_idx[i, 0]]
            or (isinstance(class_preds[n_idx[i, 0]], list) and any(p == target for p in class_preds[n_idx[i, 0]]))
        ])
        print(f"Class {target}: {n_success}/{n_top} success rate")

    level_matches = [[] for _ in range(4)]
    for i in range(len(indices)):
        for level in range(1, 5):
            pred_level = []
            for pred in preds[i]:
                if isinstance(pred, list):
                    pred_level.append([
                        get_level_ec(p, level)
                        for p in pred
                    ])
                else:
                    pred_level.append(get_level_ec(pred, level))
            target_level = [get_level_ec(l, level).replace("EC:", "") for l in labels[i]]
            # if any(pred_level == l for l in target_level):
            if set(pred_level).intersection(set(target_level)) == set(target_level):
                level_matches[level-1].append(i)

    print("Level Matches:")
    for level in range(1, 5):
        print(f"Level {level}: {len(level_matches[level-1])} matches")

    print(f"{100 * len(level_matches[level-1]) / len(indices):.2f}% Accuracy at Level {level}")
    success_indices = level_matches[guidance_level - 1]
    return success_indices, indices

test_set = ECEmbeddingDataset.from_file(
    SWISSPROT_UNMASKED_DATASET_FOLDER,
    split="test_overrep",
    model=ModelType.ESM3
)

def calc_class_hamming_distances(samples_list, target_ecs, samples_per_class=10):
    batched_samples_list = []
    for i in range(0, len(samples_list), samples_per_class):
        batched_samples_list.append(samples_list[i:i + samples_per_class])
    samples_list = batched_samples_list
    # Convert ec to label index
    guidance_level = 4  # TODO make general
    idx_to_ec = level_sets[f"level_{guidance_level}"]
    ec_to_idx = {v: k for k, v in idx_to_ec.items()}
    
    avg_hamming_distances = []
    
    for samples, target_ec in zip(samples_list, target_ecs):
        idx = ec_to_idx[target_ec]
        # Filter sequences using the labels
        target_mask = test_set.labels_4[:, idx] == 1.0
        class_sequences = [s for i, s in enumerate(test_set.sequences) if target_mask[i]]
        
        hamming_distances = []
        for sample in samples:
            sample = sample.replace("<mask>", "?")
            wt = find_masked_match(sample, class_sequences)
            if wt is None:
                print(f"Warning: No match found for sample in class {target_ec}")
                wt = find_masked_match(sample, class_sequences)
                hamming_distances.append(1.0)
                continue
            # Calculate hamming distance
            hamming_distances.append(hamming_distance(wt, sample) / len(sample))
        
        # Calculate average hamming distance for this EC
        avg_hamming = sum(hamming_distances) / len(hamming_distances) if hamming_distances else 1.0
        avg_hamming_distances.append(avg_hamming)
    
    return avg_hamming_distances

def main(plddt_cutoffs=[0.0, 0.7, 0.8, 0.9], n_top=10, n_total=210):
    # baseline_samples = load_experiment_data(
    #     data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_nl_conditioned_guide_1.0_x1_temp_0.7_stoch_0.0_tag_True_steps_all_level_4_random_ecs_contrast_False.pkl"
    # )
    # baseline_samples = load_experiment_data(mask_level=mask_level, unconditional=False, natural_language_condition=False,
    #     use_tag=False, x1_temp=0.7, num_steps=None, dt=None,
    #     guidance_temp=1.0, step_strategy="GILLESPIE", level_str="level_4", contrast=False, stochasticity=0.0,
    #     top_ecs=top_ecs, min_ecs=min_ecs)
    # baseline_samples = load_experiment_data(mask_level=mask_level, unconditional=True, step_strategy="ALL", level_str="level_4", top_ecs=top_ecs, min_ecs=min_ecs)
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_unconditional_guide_0.1_x1_temp_0.7_stoch_0.0_tag_True_steps_all_level_4_random_ecs_contrast_False.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_nl_conditioned_guide_1.0_x1_temp_0.7_stoch_0.0_tag_True_steps_all_level_4_random_ecs_contrast_False.pkl")
    # baseline_samples = load_experiment_data(
    #     data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_lora_guide_0.1_x1_temp_0.7_stoch_0.0_tag_False_steps_all_level_4_contrast_False_lora_f67d3kw1.pkl"
    # )
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_conditional_mask_level_1.0_guide_1.0_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_conditional_guide_0.5_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False.pkl")
    # baseline_samples = load_experiment_data(mask_level=mask_level, unconditional=True, natural_language_condition=True,
    #     use_tag=False, x1_temp=0.7, num_steps=None, dt=None, stochasticity=0.0, contrast=False,
    #     guidance_temp=1.0, step_strategy="ALL", level_str="level_4", top_ecs=top_ecs, min_ecs=min_ecs)
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/unconditional.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/nat_lang.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/lora_w7q86o33.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/cond_1.0.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/cond_1.0_min.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_conditional_guide_1.0_x1_temp_0.3_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_conditional_guide_1.0_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_min_ecs_contrast_False.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_unconditional_mask_level_0.8_guide_1.0_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_cond_success_contrast_False.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_1.0_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False.pkl")

    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_1.0_cls1temp_1.0_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_1.0_cls1temp_0.5_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_1.0_cls1temp_2.0_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_ualtwvxr.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_1.0_cls1temp_1.0_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.1_cls1temp_2.0_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.1_cls1temp_3.0_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")

    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.1_cls1temp_1.0_cls2temp_1.0_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.1_cls1temp_2.0_cls2temp_1.0_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.1_cls1temp_3.0_cls2temp_1.0_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.1_cls1temp_1.0_cls2temp_0.5_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.1_cls1temp_2.0_cls2temp_0.5_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.1_cls1temp_3.0_cls2temp_0.5_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.5_cls1temp_1.0_cls2temp_1.0_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.5_cls1temp_2.0_cls2temp_1.0_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.5_cls1temp_3.0_cls2temp_1.0_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.5_cls1temp_1.0_cls2temp_0.5_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.5_cls1temp_2.0_cls2temp_0.5_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")

    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.1_cls1temp_3.0_cls2temp_0.1_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.1_cls1temp_3.0_cls2temp_0.25_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.1_cls1temp_5.0_cls2temp_0.1_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.1_cls1temp_5.0_cls2temp_0.25_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.1_cls1temp_5.0_cls2temp_0.5_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.1_cls1temp_10.0_cls2temp_0.1_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.1_cls1temp_10.0_cls2temp_0.25_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_combined_guide_0.1_cls1temp_10.0_cls2temp_0.5_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False_rfpynexd.pkl")

    # single classifier experiments
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_class_specific_guide_0.1_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False.pkl")
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_class_specific_guide_1.0_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False.pkl")

    # benchmark swissprot test set
    # top 10 classes
    # baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/swissprot_top.pkl")

    if "target_ec" not in baseline_samples:
        baseline_samples["target_ec"] = baseline_samples["ec"]
    if "plddt_median" not in baseline_samples:
        baseline_samples["plddt_median"] = baseline_samples["plddt"]
    target_ecs = set(baseline_samples["target_ec"])
    print("Number of unique target ECs:", len(target_ecs))

    print("Experiment mean median pLDDTs")
    print(np.array(baseline_samples["plddt_median"]).mean())

    # Hamming distances seemed to be close to max
    # initial_unconditional_paths = [path[0] for path in unconditional_samples["paths"]]
    # initial_conditional_paths = [path[0] for path in conditional_samples["paths"]]
    # unconditional_hamming = calc_class_hamming_distances(initial_unconditional_paths, unconditional_samples["target_ec"])
    # conditional_hamming = calc_class_hamming_distances(initial_conditional_paths, conditional_samples["target_ec"])
    # print("Unconditional samples")
    # print(np.array(unconditional_hamming).mean())
    # print("Conditional samples")
    # print(np.array(conditional_hamming).mean())

    # conditional_success = eval_by_level(conditional_samples, 4, "Conditional", clean=True)
    # unconditional_success = eval_by_level(unconditional_samples, 4, "Unconditional", clean=True)
    baseline_idx = None
    baseline_success = eval_by_level(baseline_samples, 4, "Conditional", clean=True)
    # baseline_success, baseline_idx = eval_by_top_n(baseline_samples, 4, n_top, n_total, target_ecs, use_clean=False)
    # baseline_success, baseline_idx = eval_by_top_n(baseline_samples, 4, n_top, n_total, target_ecs, gen_labels=baseline_samples["target_ec"], use_clean=False)
    # baseline_success = eval_by_level(baseline_samples, 4, "Unconditional")
    if baseline_idx is None:
        baseline_idx = list(range(len(baseline_samples["target_ec"])))

    n_pass_thresh = lambda plddts, success, cutoff: sum([
        p > cutoff
        for i, p in enumerate(plddts)
        if i in success
    ])
    for cutoff in plddt_cutoffs:
        print(f"Success pLDDT Threshold Rate (> {cutoff})")
        success_rates = []
        final_success_rate = []
        for target in sorted(target_ecs):
            class_indices = [sample_i for eval_i, sample_i in enumerate(baseline_idx) if baseline_samples["target_ec"][sample_i] == target]
            class_successes = [baseline_idx[i] for i in baseline_success if baseline_idx[i] in class_indices]
            class_plddts = [baseline_samples["plddt_median"][i] for i in class_indices]
            print(f"    Class {target}: {len(class_successes)}/{len(class_indices)} ({len(class_successes) / max(len(class_indices), 1):.3f}) overall")
            plddt_comp_idx = [class_indices.index(i) for i in class_successes if i in class_indices]
            plddt_success_rate = n_pass_thresh(class_plddts, plddt_comp_idx, cutoff) / len(class_successes) if len(class_successes) > 0 else 0
            print(f"        w/ pLDDT: {n_pass_thresh(class_plddts, plddt_comp_idx, cutoff)}/{len(class_successes)} ({plddt_success_rate:.3f})")
            success_rates.append(len(class_successes) / len(class_indices) if len(class_indices) > 0 else 0.0)
            final_success_rate.append(plddt_success_rate)
        overall_rate = np.mean(success_rates) if success_rates else 0
        overall_final_rate = np.mean(final_success_rate) if final_success_rate else 0
        print(f"  Overall: {overall_rate:.3f}")
        print(f"  Final Overall (pLDDT > {cutoff}): {overall_final_rate:.3f}")

if __name__ == "__main__":
    import fire
    fire.Fire(main)
