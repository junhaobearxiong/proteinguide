import csv
import random
import pickle as pkl
from copy import deepcopy as copy

import numpy as np
import torch
from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error, r2_score

from pdg.pbrr.constants import (
    FC_CSV, PREDICTOR_CHECKPOINT, ORACLE_CHECKPOINT,
    SEQ_TOKENS_PATH, X_TENSOR_PATH, Y_TENSOR_PATH, SPLITS_DICT_PATH,
    SSM_MASKED_WT_TOKENIZED_SEQ_PATH
)
from pdg.pbrr.src.models import KernelPredictorWSoftplus
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

mutations, pb_fc, zn_fc, seq = [], [], [], []
with FC_CSV.open("r") as f:
    reader = csv.reader(f)
    header = next(reader)
    for i, row in enumerate(reader):
        def mutations_from_row(row):
            mut_str = row[0]
            if mut_str == "WT":
                return []
            muts = mut_str.split("_")
            mut_tuples = [(int(m[1:-1]) , m[0], m[-1]) for m in muts]
            return mut_tuples
        mutations.append(mutations_from_row(row))
        pb_fc.append(float(row[1]))
        zn_fc.append(float(row[2]))
        seq.append(row[3])
pb_fc, zn_fc = np.array(pb_fc), np.array(zn_fc)
L = len(seq[0])  # sequence length
print(f"Length of PbrR sequence: {L}")
print(len(seq))

tokenizer = EsmSequenceTokenizer()
singles_indices = np.array([i for i, muts in enumerate(mutations) if len(muts) == 1])
multi_indices = np.array([i for i, muts in enumerate(mutations) if len(muts) >= 2])
print(f"Number of single mutation entries: {len(singles_indices)}")
X_tokenized = torch.cat([
        tokenizer(seq[i], return_tensors="pt")["input_ids"] for i in range(len(seq))
    ], dim=0
)
X = torch.nn.functional.one_hot(X_tokenized, num_classes=tokenizer.vocab_size).float()
X = X.view(X.size(0), -1)  # flatten
WT = X[-1:]
X = X - WT  # center around WT
Y_raw = torch.tensor(np.vstack([pb_fc, zn_fc]).T).float()
Y_raw_lfc = torch.log(Y_raw)  # model log fold change
eps = 1e-1
Y = torch.log(torch.exp(Y_raw_lfc - (Y_raw_lfc.min(dim=0).values - eps)) - 1)  # inverse softplus transformation
print(f"Feature matrix shape: {X.shape}")
print(f"Target matrix shape: {Y.shape}")

def label_to_log_fc(label):
    return torch.log(1 + torch.exp(label)) + (Y_raw_lfc.min(dim=0).values - eps)

print(Y.isinf().sum())
print(Y.isnan().sum())
print(label_to_log_fc(Y).isinf().sum())
print(label_to_log_fc(Y).isnan().sum())

positions_to_exclude = [64, 104]
position_excluded_indices = [
    i for i, muts in enumerate(mutations)
    if any(p in positions_to_exclude for (p, _, _) in muts)
    and len(muts) > 1
]
print(f"Number of test entries (with multiple mutations at positions {positions_to_exclude}): {len(position_excluded_indices)}")

non_single_good_indices = [
    i for i, muts in enumerate(mutations)
    if len(muts) > 1
    and pb_fc[i] > 2
    and zn_fc[i] < 0.6
]
print(f"Number of non-singleton good entries (Pb FC > 2 and Zn FC < 0.6): {len(non_single_good_indices)}")

excluded_indices = list(set(position_excluded_indices) | set(non_single_good_indices))

success_indices = [
    i for i, muts in enumerate(mutations)
    if np.log(zn_fc[i]) < 3.5 * np.log(pb_fc[i]) - 2.5
]

test_indices = np.array(list((set(position_excluded_indices) | set(non_single_good_indices))))
train_indices = np.setdiff1d(np.arange(len(mutations)), test_indices)
train_successful_indices = np.intersect1d(train_indices, success_indices)
print(len(train_successful_indices))
print(f"Train set size: {len(train_indices)}, Test set size: {len(test_indices)}")


# Save a version of the CSV with only the training indices
header = ["Variant", "Pb", "Zn", "seq"]
with open(FC_CSV.with_stem(FC_CSV.stem + "_train"), 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(header)
    for i in train_indices:
        row = [
            "WT" if len(mutations[i]) == 0 else "_".join([f"{aa_from}_{pos}_{aa_to}" for (pos, aa_from, aa_to) in mutations[i]]),
            f"{pb_fc[i]:.4f}",
            f"{zn_fc[i]:.4f}",
            seq[i]
        ]
        writer.writerow(row)
print(f"Training CSV saved to {FC_CSV.with_stem(FC_CSV.stem + '_train')}")


multi_mut_w_excluded = [
    i for i in position_excluded_indices
    if len(mutations[i]) >= 3
    and sum(1 for (p, _, _) in mutations[i] if p in positions_to_exclude) >= 2
]

only_ala_positions = [p for p in range(1, L + 1)
    if {AMINO_ACIDS.index(aa) for muts in mutations for (pos, _, aa) in muts if pos == p} == {AMINO_ACIDS.index('A')}
    or not any(pos == p for muts in mutations for (pos, _, _) in muts)]
SSM_POSITIONS = [i for i in range(1, L + 1) if i not in only_ala_positions]

singles_indices = np.array([i for i, muts in enumerate(mutations) if len(muts) <= 1])
multi_indices = np.array([i for i, muts in enumerate(mutations) if len(muts) >= 2])
test_indices = np.random.choice(multi_indices, size=len(multi_indices)//2, replace=False)
train_indices = np.setdiff1d(np.arange(len(mutations)), test_indices)
X_train, Y_train = X[train_indices], Y[train_indices]
X_test, Y_test = X[test_indices], Y[test_indices]
X_hard = X[multi_mut_w_excluded]
Y_hard = Y[multi_mut_w_excluded]
Y_success_train = Y[train_successful_indices]

print(f"Train set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}, Hard Test set size: {X_hard.shape[0]}")


torch.save(X_tokenized, SEQ_TOKENS_PATH)
torch.save(X, X_TENSOR_PATH)
torch.save(Y, Y_TENSOR_PATH)
splits_dict = {
    "train": train_indices,
    "train_success": train_successful_indices,
    "val": test_indices,
    "hard": multi_mut_w_excluded
}
pkl.dump(splits_dict, SPLITS_DICT_PATH.open("wb"))



oracle_deg = 3
lambda_reg_oracle = 0.1
oracle = KernelPredictorWSoftplus(WT, X.clone(), Y.clone(), Y_raw_lfc.min(dim=0).values, deg=oracle_deg, lambda_reg=lambda_reg_oracle)


train_indices = splits_dict["train"]
test_indices = list(set(splits_dict["val"]) | set(splits_dict["hard"]))
X_train = X[train_indices]
Y_train = Y[train_indices]
X_test = X[test_indices]
Y_test = Y[test_indices]
lambda_reg_predictor = 1e-1
predictor_deg = 2
predictor = KernelPredictorWSoftplus(WT, X_train.clone(), Y_train.clone(), Y_raw_lfc.min(dim=0).values, deg=predictor_deg, lambda_reg=lambda_reg_predictor)

predictor_copies = []
for i in range(10):
    copy_indices = torch.randperm(X_train.size(0))[:int(X_train.size(0) * 0.9)]
    predictor_copy = KernelPredictorWSoftplus(WT, X_train[copy_indices], Y_train[copy_indices], Y_raw_lfc.min(dim=0).values, deg=2, lambda_reg=lambda_reg_predictor)
    predictor_copies.append(predictor_copy)


# Evaluate oracle
Y_oracle_lfc = oracle(X)
for i, metal in enumerate(["Pb", "Zn"]):
    mse = mean_squared_error(label_to_log_fc(Y)[:, i].numpy(), Y_oracle_lfc[:, i].numpy())
    r2 = r2_score(label_to_log_fc(Y)[:, i].numpy(), Y_oracle_lfc[:, i].numpy())
    spearman_corr, _ = spearmanr(label_to_log_fc(Y)[:, i].numpy(), Y_oracle_lfc[:, i].numpy())
    print(f"Oracle {metal} - MSE: {mse:.4f}, R^2: {r2:.4f}, Spearman: {spearman_corr:.4f}")


# Evaluate predictor on test set
Y_predictor_test_lfc = predictor(X_test)
for i, metal in enumerate(["Pb", "Zn"]):
    rmse = np.sqrt(mean_squared_error(label_to_log_fc(Y_test)[:, i].numpy(), Y_predictor_test_lfc[:, i].numpy()))
    r2 = r2_score(label_to_log_fc(Y_test)[:, i].numpy(), Y_predictor_test_lfc[:, i].numpy())
    spearman_corr, _ = spearmanr(label_to_log_fc(Y_test)[:, i].numpy(), Y_predictor_test_lfc[:, i].numpy())
    print(f"Predictor Test Set {metal} - RMSE: {rmse:.4f}, R^2: {r2:.4f}, Spearman: {spearman_corr:.4f}")


torch.save(predictor.state_dict(), PREDICTOR_CHECKPOINT)
torch.save(oracle.state_dict(), ORACLE_CHECKPOINT)


ssm_masked_wt = X_tokenized[-1]
ssm_masked_wt[SSM_POSITIONS] = tokenizer.mask_token_id
torch.save(ssm_masked_wt, SSM_MASKED_WT_TOKENIZED_SEQ_PATH)
