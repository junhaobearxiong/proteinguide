import torch
from tqdm import tqdm
import pickle as pkl
from Bio.Align import PairwiseAligner, substitution_matrices
from pdg.esm_ec.scripts.eval_generations import load_experiment_data
from pdg.esm_ec.src.data import ECEmbeddingDataset
from pdg.esm_ec.constants import SWISSPROT_UNMASKED_DATASET_FOLDER, ModelType, LEVEL_SETS, SWISSPROT_EC_FOLDER

# samples = load_experiment_data("/data/ishan/ec_guidance/cond_1.0.pkl")
samples = load_experiment_data("/data/ishan/ec_guidance/lora_f67d3kw1.pkl")

if "target_ec" not in samples:
    samples["target_ec"] = samples["ec"]

sequences = samples["sequences"]
target_ecs = samples["target_ec"]

train_dataset = ECEmbeddingDataset.from_file(SWISSPROT_UNMASKED_DATASET_FOLDER, split="train_overrep", model=ModelType.ESM3)
level_idx_to_ec = pkl.load(open(SWISSPROT_EC_FOLDER / LEVEL_SETS, "rb"))
ec_to_idx = {v: k for k, v in level_idx_to_ec["level_4"].items()}

aligner = PairwiseAligner()

def max_similarity_to(test_seqs, ref_seqs=None):
    max_similarities = []
    for test_seq in test_seqs:
        max_sim = 0
        if ref_seqs is None:
            ref_seqlist = list(set(test_seqs) - {test_seq})
        else:
            ref_seqlist = ref_seqs
        for ref_seq in ref_seqlist:
            alignment = aligner.align(test_seq, ref_seq)
            score = alignment.score / len(test_seq)
            if score > max_sim:
                max_sim = score
        max_similarities.append(max_sim)

    avg_max_sim = sum(max_similarities) / len(max_similarities) if max_similarities else 0
    return avg_max_sim

for ec in sorted(list(set(target_ecs))):
    ec_idx = ec_to_idx.get(ec)
    data_sample_idx = torch.nonzero(train_dataset.labels_4[:, ec_idx]).squeeze().tolist()
    ec_train_seqs = [train_dataset.sequences[i] for i in data_sample_idx]
    gen_seqs = [sequences[i] for i in range(len(sequences)) if target_ecs[i] == ec]
    avg_max_sim = max_similarity_to(gen_seqs, ec_train_seqs)
    print(f"{ec}, Average Max Similarity to Training Set: {avg_max_sim:.4f}")
    avg_self_sim = max_similarity_to(gen_seqs, None)
    print(f"{ec}, Average Max Self-Similarity: {avg_self_sim:.4f}")
    print()

