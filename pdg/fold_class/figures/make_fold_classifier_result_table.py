from pdg.fold_class.utils import *
from pdg.fold_class.datasets.cath_dataset import *
from pdg.fold_class.utils.io import read_list, write_list
from pdg.fold_class.generation.generation_utils import *
import json
import os
from collections import defaultdict
from tqdm import tqdm
import torch
import torch.nn.functional as F

# Directory where outputs and checkpoints are saved
output_dir = base_dir / "outputs"
figure_dir = base_dir / "figures"


def _get_fold_classifier_test_set_accuracies(
    token_classifier, noisy_input_eval: bool = False
):
    # Get the test files
    input_data_dir = data_dir / "fold_classifier" / "esm_structure_tokens"
    test_file_names = read_list(input_data_dir / "test_file_names.txt")

    classifier_outputs = compute_accuracies_on_test_set(
        token_classifier,
        test_file_names=test_file_names,
        input_data_dir=input_data_dir,
        noisy_input_eval=noisy_input_eval,
    )

    # Print accuracies where a prediction is considered correct
    # if it matches any of the label (when there are multiple labels)
    return_outputs = {}
    for k, v in classifier_outputs["metrics"].items():
        if "domain" in k:
            print(f"{k}: {v:.4f}, ")
            return_outputs[k] = v.item()
    return return_outputs


def save_clean_classifier_test_set_accuracies(save_path=None):
    ckpt_path = (
        output_dir
        / "fold_classifier"
        / "03312025"
        / "checkpoints"
        / "epoch=70-step=26057.ckpt"
    )
    # Load the clean fold classifier with structure tokens
    # This is not necessary but for sanity checking evaluation
    token_classifier = load_structure_token_fold_classifier(ckpt_path=ckpt_path)
    print(f"Token classifier #params: {count_params(token_classifier)}")
    results = _get_fold_classifier_test_set_accuracies(
        token_classifier=token_classifier, noisy_input_eval=False
    )
    if save_path is None:
        save_path = base_dir / "figures" / "clean_classifier_test_set_accuracies.json"
    with open(save_path, "w") as f:
        json.dump(results, f)


def save_noisy_classifier_test_set_accuracies(
    noisy_input_eval: bool = False, save_path=None
):
    ckpt_path = (
        output_dir
        / "fold_classifier"
        / "04012025_noisy"
        / "checkpoints"
        / "epoch=146-step=53949.ckpt"
    )
    # Accuracies of the noisy classifier
    # We use the not one-hot encoded version for faster evaluation of test set performance
    # Note: this is not needed for sampling
    noisy_classifier_not_ohe = load_structure_token_fold_classifier(
        ckpt_path=ckpt_path, one_hot_encode_input=False
    )
    # Note: we evaluate with noisy inputs averaged over all level of t if noisy_input_eval=True
    # Else only evaluate at t=0
    results = _get_fold_classifier_test_set_accuracies(
        token_classifier=noisy_classifier_not_ohe, noisy_input_eval=noisy_input_eval
    )
    if save_path is None:
        save_path = base_dir / "figures" / "noisy_classifier_test_set_accuracies.json"
    with open(save_path, "w") as f:
        json.dump(results, f)


def compute_per_class_test_accuracy(token_classifier, noisy_input_eval: bool = False):
    """
    Compute per-level, per-class accuracy and counts on the test set.

    Returns a nested dict: level -> code -> {correct, total, acc}
    """
    # Prepare test loader
    input_data_dir = data_dir / "fold_classifier" / "esm_structure_tokens"
    test_file_names = read_list(input_data_dir / "test_file_names.txt")

    test_dm = ESMStructureTokensCATHLabelsDataModule(
        data_dir=input_data_dir, test_file_names=test_file_names, num_workers=0
    )
    test_dm.setup("test")
    test_loader = test_dm.test_dataloader()

    # Determine if model expects one-hot input
    one_hot_input = hasattr(token_classifier.encoder, "one_hot_linear")

    # Mapping index -> code per level
    idx_to_code = create_mapping_label_to_cath_code()

    per_class_counters = {
        k: defaultdict(lambda: {"correct": 0, "total": 0}) for k in ["C", "A", "T"]
    }

    for batch in tqdm(test_loader):
        tokens = batch["tokens"]
        all_domain_labels = batch["all_domain_labels"]

        # Ensure tokens are clean (no mask token present)
        assert STRUCTURE_MASK_TOKEN not in tokens

        if noisy_input_eval:
            batch_size = tokens.shape[0]
            t = torch.rand((batch_size,)).to(tokens.device)
            tokens = sample_xt(
                x1=tokens,
                t=t,
                mask_idx=STRUCTURE_MASK_TOKEN,
                pad_idx=STRUCTURE_PAD_TOKEN,
            )

        if one_hot_input:
            tokens = F.one_hot(tokens, num_classes=VQVAE_VOCAB_SIZE).float()

        # Predictions
        predictions = get_token_fold_classifier_predictions(
            token_classifier=token_classifier, tokens=tokens
        )
        preds_argmax = {
            level: logits.argmax(dim=1).detach().cpu()
            for level, logits in predictions.items()
        }

        # For each sample, for each level, for each true class appearing in the domain labels,
        # increment that class's total; if prediction equals that class index, increment correct
        for pred_C, pred_A, pred_T, labels_list in zip(
            preds_argmax["C"], preds_argmax["A"], preds_argmax["T"], all_domain_labels
        ):
            # Collect true label indices appearing for this sample per level
            if len(labels_list) == 0:
                continue
            true_indices_by_level = {"C": set(), "A": set(), "T": set()}
            for lab in labels_list:
                # lab may be a list/tuple[int], a tensor of shape (3,), or a CATH code string
                if isinstance(lab, (list, tuple)) and len(lab) >= 3:
                    c_idx, a_idx, t_idx = int(lab[0]), int(lab[1]), int(lab[2])
                elif torch.is_tensor(lab) and lab.numel() >= 3:
                    c_idx, a_idx, t_idx = int(lab[0]), int(lab[1]), int(lab[2])
                elif isinstance(lab, str):
                    labels_triplet = get_label_for_cath_code(lab)
                    c_idx, a_idx, t_idx = (
                        int(labels_triplet[0]),
                        int(labels_triplet[1]),
                        int(labels_triplet[2]),
                    )
                else:
                    continue
                if c_idx != CATH_LABEL_NULL_IDX:
                    true_indices_by_level["C"].add(c_idx)
                if a_idx != CATH_LABEL_NULL_IDX:
                    true_indices_by_level["A"].add(a_idx)
                if t_idx != CATH_LABEL_NULL_IDX:
                    true_indices_by_level["T"].add(t_idx)

            for level, pred_idx in [
                ("C", int(pred_C)),
                ("A", int(pred_A)),
                ("T", int(pred_T)),
            ]:
                for true_idx in true_indices_by_level[level]:
                    # Map label index to code string; skip if missing mapping
                    code = idx_to_code[level].get(true_idx, None)
                    if code is None:
                        continue
                    per_class_counters[level][code]["total"] += 1
                    if pred_idx == true_idx:
                        per_class_counters[level][code]["correct"] += 1

    # Compute accuracies
    results = {}
    for level, code_counts in per_class_counters.items():
        results[level] = {}
        for code, ctr in code_counts.items():
            total = ctr["total"]
            correct = ctr["correct"]
            acc = (correct / total) if total > 0 else 0.0
            results[level][code] = {
                "correct": int(correct),
                "total": int(total),
                "acc": acc,
            }

    # Log a brief summary
    for level in ["C", "A", "T"]:
        num_classes = len(results[level])
        total_samples = sum(v["total"] for v in results[level].values())
        print(
            f"Per-class test metrics level {level}: {num_classes} classes, {total_samples} total labels"
        )

    return results


def save_per_class_test_metrics(
    save_path=None, ckpt_path=None, noisy_input_eval: bool = False
):
    """
    Compute and save per-class test metrics JSON under figures/ by default.
    """
    if ckpt_path is None:
        ckpt_path = (
            output_dir
            / "fold_classifier"
            / "03312025"
            / "checkpoints"
            / "epoch=70-step=26057.ckpt"
        )

    token_classifier = load_structure_token_fold_classifier(ckpt_path=ckpt_path)
    print(f"Token classifier #params: {count_params(token_classifier)}")
    results = compute_per_class_test_accuracy(
        token_classifier=token_classifier, noisy_input_eval=noisy_input_eval
    )
    if save_path is None:
        save_path = base_dir / "figures" / "per_class_test_metrics.json"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(results, f)


def main():
    # save_clean_classifier_test_set_accuracies()
    # save_noisy_classifier_test_set_accuracies()
    save_per_class_test_metrics()


if __name__ == "__main__":
    main()
