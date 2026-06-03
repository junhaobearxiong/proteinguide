import torch
import pickle
import pandas as pd
from CLEAN.infer import maximum_separation, infer_confidence_gmm
from CLEAN.distance_map import get_dist_map_test

class CustomFastaBatchedDataset(object):
    def __init__(self, fasta_obj, fasta_start=0, fasta_end=None):
        """
        Initialize the dataset from a pysam.FastaFile object.

        Parameters:
            fasta_obj (pysam.FastaFile): The pysam FASTA file object.
            fasta_start (int, optional): Start index (inclusive) for slicing references. Defaults to 0.
            fasta_end (int, optional): End index (exclusive) for slicing references.
                                       If None, all sequences from fasta_start onward are used.
        """
        # Get all references from the FASTA object.
        refs = fasta_obj.references
        if fasta_end is None:
            fasta_end = len(refs)

        self.sequence_indices_labels_dict = {
            i:label for i, label in zip(
                range(len(refs)), refs)
        }
        self.sequence_labels_indices_dict = {
            label:i for i, label in zip(
                range(len(refs)), refs)
        }
        # Slice the list of references.
        subset_refs = refs[fasta_start:fasta_end]
        # Populate the sequence labels and the sequence strings.
        self.sequence_labels = list(subset_refs)
        self.sequence_strs = [fasta_obj.fetch(ref) for ref in subset_refs]
        

    def __len__(self):
        return len(self.sequence_labels)

    def __getitem__(self, idx):
        return self.sequence_labels[idx], self.sequence_strs[idx]

    def get_batch_indices(self, toks_per_batch, extra_toks_per_seq=0):
        sizes = [(len(s), i) for i, s in enumerate(self.sequence_strs)]
        sizes.sort()
        batches = []
        buf = []
        max_len = 0

        def _flush_current_buf():
            nonlocal max_len, buf
            if len(buf) == 0:
                return
            batches.append(buf)
            buf = []
            max_len = 0

        for sz, i in sizes:
            sz += extra_toks_per_seq
            if max(sz, max_len) * (len(buf) + 1) > toks_per_batch:
                _flush_current_buf()
            max_len = max(max_len, sz)
            buf.append(i)

        _flush_current_buf()
        return batches


def get_last_layer_emb(args, model, toks, strs, repr_layers):
    if torch.cuda.is_available() and not args.gpu_id:
        toks = toks.to(device="cuda", non_blocking=True)
    with torch.no_grad():
        out = model(toks, repr_layers=repr_layers, return_contacts=False)
        representations = {
            layer: t.to(device="cpu") for layer, t in out["representations"].items()
        }
        representations = representations[repr_layers[0]] # only use the last layer
        truncate_lens = [min(args.truncation_seq_length, len(strs_i)) for strs_i in strs]
        embeddings = [emb[1 : truncate_len + 1].mean(0).clone() for emb,truncate_len 
                        in zip(representations, truncate_lens)]
    return embeddings

def get_max_sep_predictions_dict(inference_df, gmm):
    max_sep_predictions = {}
    for sequence_label in inference_df.columns:
        smallest_10_dist_df = inference_df[sequence_label].nsmallest(10)
        dist_lst = list(smallest_10_dist_df)
        max_sep_i = maximum_separation(dist_lst, True, False)
        ec = []
        for i in range(max_sep_i+1):
            EC_i = smallest_10_dist_df.index[i]
            dist_i = smallest_10_dist_df[i]
            if gmm != None:
                gmm_lst = pickle.load(open(gmm, 'rb'))
                dist_i = infer_confidence_gmm(dist_i, gmm_lst)
            dist_str = "{:.4f}".format(dist_i)
            ec.append('EC:' + str(EC_i) + '/' + dist_str)
        max_sep_predictions[sequence_label] = ec
    return max_sep_predictions


def CLEAN_max_sep_predictions(CLEAN_model, sequence_label_esm_emb_dict, emb_train, ec_id_dict_train, gmm, device):
    esm_emb_inference = torch.cat(
        [sequence_label_esm_emb_dict[label].unsqueeze(0) 
            for label in sequence_label_esm_emb_dict])
    id_ec_inference_dummy = {seq_label:[] for seq_label in sequence_label_esm_emb_dict}
    with torch.no_grad():
        model_emb_inference  = CLEAN_model(esm_emb_inference.to(device)).to("cpu").clone()
    inference_dist = get_dist_map_test(
        emb_train, model_emb_inference, ec_id_dict_train, id_ec_inference_dummy, "cpu", torch.float32)
    inference_df = pd.DataFrame.from_dict(inference_dist)
    max_sep_predictions_dict = get_max_sep_predictions_dict(inference_df, gmm)
    return max_sep_predictions_dict