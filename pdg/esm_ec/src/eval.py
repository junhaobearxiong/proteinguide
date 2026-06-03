import os
import shutil
import tempfile
import pickle as pkl
from pathlib import Path
from tqdm import tqdm
from typing import List

import torch
import pandas as pd

from esm.models.esm3 import ESM3
from esm.sdk.api import LogitsConfig
from esm.utils.sampling import _BatchedESMProteinTensor
from CLEAN.model import LayerNormNet
from CLEAN.utils import get_ec_id_dict, seed_everything
from CLEAN.distance_map import get_dist_map_test
from CLEAN.evaluate import write_max_sep_choices, get_pred_labels, get_pred_probs, get_eval_metrics

from pdg.esm_ec.src.model import ESM1b_Embedding
from pdg.esm_ec.constants import (
    OUTPUT_FOLDER, CLEAN_MLP, CLEAN_DATA_FOLDER, CLEAN_RESULTS_TMP_FILE, CLEAN_GMM,
)


def gen_samples_esm_and_clean_emb(sample_file: str, rebuild: bool = True):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not isinstance(sample_file, Path):
        sample_file = Path(sample_file)
    samples_dict = pkl.load(open(sample_file, "rb"))
    samples = samples_dict["sequences"]
    samples = [s.replace(" ", "") for s in samples]
    samples_dict["sequences"] = samples

    print(device)
    esm1b = ESM1b_Embedding()
    esm3 = ESM3.from_pretrained("esm3-sm-open-v1")
    esm1b.to(device)
    esm3.to(device)
    model = LayerNormNet(512, 128, device, torch.float32)
    checkpoint = torch.load(CLEAN_MLP, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()
    model.to(device)

    esm_emb_file = OUTPUT_FOLDER / f"{sample_file.stem}_esm_embeddings.pt"
    esm3_emb_file = OUTPUT_FOLDER / f"{sample_file.stem}_esm3_embeddings.pt"
    clean_emb_file = OUTPUT_FOLDER / f"{sample_file.stem}_clean_embeddings.pt"
    if not esm_emb_file.exists() or rebuild:
    # if not esm_emb_file.exists():
        esm_emb = get_esm1b_embeddings(esm1b, samples)
        torch.save(esm_emb, esm_emb_file)
    esm_emb = torch.load(esm_emb_file, map_location=device)

    if not esm3_emb_file.exists() or rebuild:
        esm3_emb = get_esm3_embeddings(esm3, samples)
        torch.save(esm3_emb, esm3_emb_file)

    esm3_emb = torch.load(esm3_emb_file, map_location=device)
    if not clean_emb_file.exists() or rebuild:
        clean_emb = []
        for i in range(0, len(esm_emb), 128):
            clean_emb.append(model(esm_emb[i:i + 128].to(device)))
        clean_emb = torch.cat(clean_emb, dim=0)
        torch.save(clean_emb, clean_emb_file)

    clean_emb = torch.load(clean_emb_file, map_location=device)

    return esm_emb, esm3_emb, clean_emb


from typing import List

_esm1b = None
_model = None
_predictor = None
_tokenizer = None
_device = "cuda" if torch.cuda.is_available() else "cpu"

def get_predictor_labels(samples: List[str]):
    from pdg.esm_ec.constants import SWISSPROT_EC_FOLDER, LEVEL_SETS
    level_sets = pkl.load(open(SWISSPROT_EC_FOLDER / LEVEL_SETS, "rb"))
    idx_to_ec = level_sets["level_4"]

    global _predictor
    if _predictor is None:
        from pdg.esm_ec.src.model import SingleClassifier
        label_mask = list(range(len(level_sets["level_4"])))
        _predictor = SingleClassifier(classifier_hash="mrdh1641", levels_dict=level_sets, label_mask=label_mask, time_disc=2.0)
        _predictor.to(_device)
        _predictor.eval()

    global _tokenizer
    if _tokenizer is None:
        from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer
        _tokenizer = EsmSequenceTokenizer()

    with torch.no_grad():
        logp_y_g_x_BC = []
        batch_size = 4
        for i in tqdm(range(0, len(samples), batch_size), desc="Predictor eval"):
            batch = _tokenizer._batch_encode_plus(samples[i:i + batch_size], return_tensors="pt", padding_strategy="max_length")["input_ids"].to(_device)
            logp_y_g_x_LBC_batch, logits_xtilde_g_x_BSA = _predictor.forward_tokenized_w_logprobs(batch)
            logp_y_g_x_BC.append(logp_y_g_x_LBC_batch[-1]) # get the last EC level
        logp_y_g_x_BC = torch.cat(logp_y_g_x_BC, dim=0)
    top_ec = torch.argmax(logp_y_g_x_BC, dim=1)
    sample_preds = [idx_to_ec[top_ec[i].item()] for i in range(len(top_ec))]
    return sample_preds, logp_y_g_x_BC.detach().cpu()

def get_spt_labels(samples: List[str], checkpoint_hash: str):
    global _predictor
    if _predictor is None:
        from pdg.esm_ec.src.model import SingleClassifier
        from pdg.esm_ec.constants import CHECKPOINT_FOLDER
        checkpoint_path = CHECKPOINT_FOLDER / f"run_{checkpoint_hash}" / "best_model.pt"
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        _predictor = SingleClassifier(classifier_hash=checkpoint_hash, levels_dict=ckpt["levels_dict"], label_mask=None, time_disc=2.0)
        _predictor.to(_device)
        _predictor.eval()

    global _tokenizer
    if _tokenizer is None:
        from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer
        _tokenizer = EsmSequenceTokenizer()

    with torch.no_grad():
        logp_y_g_x_BC = []
        batch_size = 4
        for i in tqdm(range(0, len(samples), batch_size), desc="Predictor eval"):
            esm_embeds_BH = _predictor.embed(samples[i:min(i+batch_size, len(samples))])
            logp_y_g_x_BC_batch = _predictor.classifier(esm_embeds_BH, mask_frac=torch.zeros_like(esm_embeds_BH[:, 0]))
            logp_y_g_x_BC.append(logp_y_g_x_BC_batch) # get the last EC level
        logp_y_g_x_BC = torch.cat(logp_y_g_x_BC, dim=0)
    sample_preds = (torch.argmax(logp_y_g_x_BC, dim=1) == 0).long()
    return sample_preds, logp_y_g_x_BC[:, 0].detach().cpu()

def get_clean_labels(samples: List[str], predictor_non_enz: bool = False):
    global _esm1b, _model
    if _esm1b is None:
        _esm1b = ESM1b_Embedding()
        _esm1b.to(_device)
    if _model is None:
        _model = LayerNormNet(512, 128, _device, torch.float32)
        checkpoint = torch.load(CLEAN_MLP, map_location=_device)
        _model.load_state_dict(checkpoint)
        _model.eval()
        _model.to(_device)
    esm_emb = get_esm1b_embeddings(_esm1b, samples, verbose=False)
    clean_emb = _model(esm_emb.to(_device))
    pred_labels, pred_probs = clean_labels_probs_from_emb(clean_emb, verbose=False)
    if predictor_non_enz:
        predictor_labels, pred_labels_probs = get_predictor_labels(samples)
        for clean_pred, predictor_pred in zip(pred_labels, predictor_labels):
            if predictor_pred == "EC:0.0.0.0":
                clean_pred = ["EC:0.0.0.0"]
    return pred_labels, pred_probs

def get_clean_embs(samples: List[str], verbose=False):
    global _esm1b, _model
    if _esm1b is None:
        _esm1b = ESM1b_Embedding()
        _esm1b.to(_device)
    if _model is None:
        _model = LayerNormNet(512, 128, _device, torch.float32)
        checkpoint = torch.load(CLEAN_MLP, map_location=_device)
        _model.load_state_dict(checkpoint)
        _model.eval()
        _model.to(_device)
    esm_emb = get_esm1b_embeddings(_esm1b, samples, verbose=verbose)
    clean_emb = _model(esm_emb.to(_device))
    return clean_emb

def free_clean_eval_model():
    global _esm1b, _model
    if _esm1b is not None:
        del _esm1b
        _esm1b = None
    if _model is not None:
        del _model
        _model = None
    torch.cuda.empty_cache()

def free_predictor_model():
    global _predictor, _tokenizer
    if _predictor is not None:
        del _predictor
        _predictor = None
    if _tokenizer is not None:
        del _tokenizer
        _tokenizer = None
    torch.cuda.empty_cache()

def free_spt_model():
    global _predictor, _tokenizer
    if _predictor is not None:
        del _predictor
        _predictor = None
    if _tokenizer is not None:
        del _tokenizer
        _tokenizer = None
    torch.cuda.empty_cache()


def clean_labels_probs_from_emb(clean_emb, verbose=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    id_ec_train, ec_id_dict_train = get_ec_id_dict(CLEAN_DATA_FOLDER / "split100.csv")
    id_ec_test = {i: None for i in range(len(clean_emb))} # it's expecting a dict of ids to something
    emb_train = torch.load(CLEAN_DATA_FOLDER / 'pretrained/100.pt', map_location=device) # cluster embeddings, not model checkpoint

    # eval_dist = get_dist_map_test(emb_train, clean_emb, ec_id_dict_train, id_ec_test, device, torch.float32, verbose=verbose)
    eval_dist = get_dist_map_test(emb_train, clean_emb, ec_id_dict_train, id_ec_test, device, torch.float32)

    seed_everything()
    eval_df = pd.DataFrame.from_dict(eval_dist)
    out_filename = str(CLEAN_RESULTS_TMP_FILE) # since this is originally a path
    write_max_sep_choices(eval_df, out_filename, gmm=CLEAN_GMM)

    pred_label = get_pred_labels(out_filename, pred_type='_maxsep')
    pred_probs = get_pred_probs(out_filename, pred_type='_maxsep')
    return pred_label, pred_probs

from esm.sdk.api import ESMProtein, GenerationConfig
def get_esm3_structs(esm, new_pred_seqs):
    # Generate structure from the newly predicted sequences.
    struct_prompts = [ESMProtein(sequence=s) for s in new_pred_seqs]
    struct_configs = [
        GenerationConfig(
            track="structure",
            num_steps=max(len(new_pred_seqs[i]) // 8, 1),
            temperature=0.7
        )
        for i in range(len(new_pred_seqs))
    ]
    esm.eval()
    with torch.no_grad():
        structs = esm.batch_generate(struct_prompts, struct_configs)
    # Move structure tensors to CPU.
    new_pred_structs = [struct.coordinates[:, :3].cpu() for struct in structs] # they take care of unpadding correctly for us
    new_plddt = [struct.plddt.cpu() for struct in structs]
    new_ptm = [struct.ptm.cpu() for struct in structs]
    return new_pred_structs, new_plddt, new_ptm


def get_esm1b_embeddings(model: ESM1b_Embedding, seqs: List[str], batch_size: int = 8, verbose=True, return_per_residue_and_tokens=False):
    # should err on the side of smaller batches to reduce the compute spend on padding tokens
    # Create a temporary directory for caching batches
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    tmp_dir = tempfile.mkdtemp(prefix="esm1b_embeddings_cache_")
    embeddings = []
    per_residue_embeddings = [] if return_per_residue_and_tokens else None
    tokenized_sequences = [] if return_per_residue_and_tokens else None
    chunk_files = []
    per_residue_chunk_files = [] if return_per_residue_and_tokens else None
    tokenized_chunk_files = [] if return_per_residue_and_tokens else None
    batch_count = 0

    for i in tqdm(range(0, len(seqs), batch_size), desc="Computing embeddings", disable=not verbose):
        batch = seqs[i:i+batch_size]
        with torch.no_grad():
            esm_embeddings, masks = model(batch)
            if return_per_residue_and_tokens:
                tokenized_sequences.extend([model.tokenize(seq) for seq in batch])
            for i, (embedding, mask) in enumerate(zip(esm_embeddings, masks)):
                idx = mask.nonzero(as_tuple=True)[0]
                esm_embedding = embedding[idx].cpu() # position-wise get all the non-padding embedding

                # Per-residue data
                if return_per_residue_and_tokens:
                    per_residue_emb = esm_embedding[1:len(esm_embedding) - int(model.has_eos)]
                    per_residue_embeddings.append(per_residue_emb)

                # Mean embedding
                esm_embedding = esm_embedding[1:len(embedding) - int(model.has_eos)].mean(dim=0)
                embeddings.append(esm_embedding)
        batch_count += 1

        if batch_count % 100 == 0:
            # Save the current batch embeddings to a temporary file
            chunk_file = os.path.join(tmp_dir, f"chunk_{batch_count//100}.pt")
            torch.save(torch.stack(embeddings).cpu(), chunk_file)
            chunk_files.append(chunk_file)

            if return_per_residue_and_tokens:
                per_res_chunk_file = os.path.join(tmp_dir, f"per_residue_chunk_{batch_count//100}.pkl")
                tokenized_chunk_file = os.path.join(tmp_dir, f"tokenized_chunk_{batch_count//100}.pkl")
                with open(per_res_chunk_file, 'wb') as f:
                    pkl.dump(per_residue_embeddings, f)
                with open(tokenized_chunk_file, 'wb') as f:
                    pkl.dump(tokenized_sequences, f)
                per_residue_chunk_files.append(per_res_chunk_file)
                tokenized_chunk_files.append(tokenized_chunk_file)
                per_residue_embeddings = []
                tokenized_sequences = []

            embeddings = []  # reset for next batches

    # Save any remaining embeddings that haven't been cached yet
    if embeddings:
        chunk_file = os.path.join(tmp_dir, f"chunk_{(batch_count // 100) + 1}.pt")
        torch.save(torch.stack(embeddings), chunk_file)
        chunk_files.append(chunk_file)

        if return_per_residue_and_tokens:
            per_res_chunk_file = os.path.join(tmp_dir, f"per_residue_chunk_{(batch_count // 100) + 1}.pkl")
            tokenized_chunk_file = os.path.join(tmp_dir, f"tokenized_chunk_{(batch_count // 100) + 1}.pkl")
            with open(per_res_chunk_file, 'wb') as f:
                pkl.dump(per_residue_embeddings, f)
            with open(tokenized_chunk_file, 'wb') as f:
                pkl.dump(tokenized_sequences, f)
            per_residue_chunk_files.append(per_res_chunk_file)
            tokenized_chunk_files.append(tokenized_chunk_file)

    # Load all chunk files in order and concatenate them into one tensor
    all_embeddings = []
    for file in sorted(chunk_files, key=lambda x: int(x.split('_')[-1].split('.')[0])):
        all_embeddings.append(torch.load(file))

    try:
        final_embeddings = torch.cat(all_embeddings, dim=0)
    except RuntimeError as e:
        print(f"Error concatenating embeddings: {e}")
        raise

    # Load per-residue data if requested
    if return_per_residue_and_tokens:
        all_per_residue = []
        all_tokenized = []
        for per_res_file, tok_file in zip(per_residue_chunk_files, tokenized_chunk_files):
            with open(per_res_file, 'rb') as f:
                all_per_residue.extend(pkl.load(f))
            with open(tok_file, 'rb') as f:
                all_tokenized.extend(pkl.load(f))

    # Delete the temporary directory after successful concatenation
    shutil.rmtree(tmp_dir)

    if return_per_residue_and_tokens:
        return final_embeddings, all_per_residue, all_tokenized
    return final_embeddings

def get_esm3_embeddings(model: ESM3, seqs: List[str], batch_size: int = 4, return_per_residue_and_tokens=False):
    logits_config = LogitsConfig(sequence=True, return_embeddings=True)
    tmp_dir = tempfile.mkdtemp(prefix="esm3_embeddings_cache_")
    chunk_files = []
    cache_index = 0
    batch_counter = 0
    embeddings_LRE = []
    per_residue_embeddings = [] if return_per_residue_and_tokens else None
    tokenized_sequences = [] if return_per_residue_and_tokens else None
    per_residue_chunk_files = [] if return_per_residue_and_tokens else None
    tokenized_chunk_files = [] if return_per_residue_and_tokens else None
    for batch_st in tqdm(range(0, len(seqs), batch_size), desc="Shard progress"):
        batch_counter += 1
        batch_seqs = seqs[batch_st:batch_st+batch_size]
        tokenized_seqs = [model.tokenizers.sequence.encode(seq) for seq in batch_seqs]
        if return_per_residue_and_tokens:
            tokenized_sequences.extend([torch.tensor(seq) for seq in tokenized_seqs])
        max_len = max(len(seq) for seq in tokenized_seqs)
        padded_seqs_BR = [seq + [1] * (max_len - len(seq)) for seq in tokenized_seqs]  # 1 is the padding token for ESM3
        padded_seqs_BR = torch.tensor(padded_seqs_BR).cuda()
        padded_seqs_BR = _BatchedESMProteinTensor(sequence=padded_seqs_BR)
        with torch.no_grad():
            logits = model.logits(padded_seqs_BR, logits_config)
            for tokenized_seq, embedding_RE in zip(tokenized_seqs, logits.embeddings):
                embedding_RE = embedding_RE[:len(tokenized_seq)]
                if return_per_residue_and_tokens:
                    per_residue_embeddings.append(embedding_RE.cpu())
                embeddings_LRE.append(embedding_RE.mean(dim=0).cpu())
        if batch_counter % 200 == 0:
            cache_file = os.path.join(tmp_dir, f"chunk_{cache_index}.pt")
            torch.save(torch.stack(embeddings_LRE), cache_file)
            chunk_files.append(cache_file)

            if return_per_residue_and_tokens:
                per_res_cache_file = os.path.join(tmp_dir, f"per_residue_chunk_{cache_index}.pkl")
                tokenized_cache_file = os.path.join(tmp_dir, f"tokenized_chunk_{cache_index}.pkl")
                with open(per_res_cache_file, 'wb') as f:
                    pkl.dump(per_residue_embeddings, f)
                with open(tokenized_cache_file, 'wb') as f:
                    pkl.dump(tokenized_sequences, f)
                per_residue_chunk_files.append(per_res_cache_file)
                tokenized_chunk_files.append(tokenized_cache_file)
                per_residue_embeddings = []
                tokenized_sequences = []

            cache_index += 1
            embeddings_LRE = []


    if len(embeddings_LRE) > 0:
        cache_file = os.path.join(tmp_dir, f"chunk_{cache_index}.pt")
        torch.save(torch.stack(embeddings_LRE).cpu(), cache_file)
        chunk_files.append(cache_file)

        if return_per_residue_and_tokens:
            per_res_cache_file = os.path.join(tmp_dir, f"per_residue_chunk_{cache_index}.pkl")
            tokenized_cache_file = os.path.join(tmp_dir, f"tokenized_chunk_{cache_index}.pkl")
            with open(per_res_cache_file, 'wb') as f:
                pkl.dump(per_residue_embeddings, f)
            with open(tokenized_cache_file, 'wb') as f:
                pkl.dump(tokenized_sequences, f)
            per_residue_chunk_files.append(per_res_cache_file)
            tokenized_chunk_files.append(tokenized_cache_file)

        cache_index += 1
        embeddings_LRE = []  # Clear the current embeddings

    # Load all cached embeddings and concatenate them in order
    # for file in sorted(chunk_files, key=lambda x: int(x.split('_')[-1].split('.')[0])):
    #     all_embeddings.append(torch.load(file))
    all_embeddings = [torch.load(file).cpu() for file in chunk_files]
    final_embeddings = torch.cat(all_embeddings, dim=0) # since we stacked them before saving

    # Load per-residue data if requested
    if return_per_residue_and_tokens:
        all_per_residue = []
        all_tokenized = []
        for per_res_file, tok_file in zip(per_residue_chunk_files, tokenized_chunk_files):
            with open(per_res_file, 'rb') as f:
                all_per_residue.extend(pkl.load(f))
            with open(tok_file, 'rb') as f:
                all_tokenized.extend(pkl.load(f))

    shutil.rmtree(tmp_dir)

    if return_per_residue_and_tokens:
        return final_embeddings, all_per_residue, all_tokenized
    return final_embeddings
