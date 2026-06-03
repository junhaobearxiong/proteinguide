import torch
import pickle as pkl
import random
from torch.utils.data import Dataset
from pdg.pbrr.constants import SEQ_TOKENS_PATH, SPLITS_DICT_PATH

class NoisySequenceDataset(Dataset):
    def __init__(self, mask_token, split):
        self.seq_tokens = torch.load(SEQ_TOKENS_PATH)
        split_indices = pkl.load(SPLITS_DICT_PATH.open("rb"))[split]
        self.seq_tokens = [self.seq_tokens[i] for i in split_indices]
        self.split = split
        self.mask_token = mask_token

    def __len__(self):
        return len(self.seq_tokens)
    
    def __getitem__(self, idx):
        t = random.random()
        seq_mask = torch.rand(self.seq_tokens[idx].shape) < t
        seq_mask[0] = False  # Do not mask start token
        seq_mask[-1] = False  # Do not mask end token
        noisy_seq = self.seq_tokens[idx].clone()
        noisy_seq[seq_mask] = self.mask_token
        return noisy_seq, self.seq_tokens[idx]

    def get_collator_fn(self):
        def collate_fn(batch):
            noisy_seqs, true_seqs = zip(*batch)
            noisy_seqs = torch.stack(noisy_seqs)
            true_seqs = torch.stack(true_seqs)
            return {
                "masked": noisy_seqs,
                "label": true_seqs
            }
        return collate_fn