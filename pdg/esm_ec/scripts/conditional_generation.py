import torch
import numpy as np
import pickle as pkl
from tqdm import tqdm
from esm.models.esm3 import ESM3
from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer
from esm.sdk.api import FunctionAnnotation
from pdg.esm_ec.src.model import ESM1b_Embedding, SingleClassifier, CombinedClassifier, ESM3_LoRA, BinaryClassifier
from pdg.esm_ec.constants import CHECKPOINT_FOLDER, LEVEL_SETS, SWISSPROT_MASKED_DATASET_FOLDER, SWISSPROT_UNMASKED_DATASET_FOLDER, SWISSPROT_EC_FOLDER
from pdg.esm_ec.src.data import ECEmbeddingDataset, ECMaskedSequenceDataset, ModelType
from pdg.esm_ec.src.guidance import esm3_class_guide_seq, esm3_lora_sampling, esm3_class_combined_guide_seq, esm3_single_class_guide_seq
from pdg.esm_ec.src.eval import get_esm3_structs
from pdg.esm_ec.src.train import get_best_checkpoint
from pdg.esm_ec.src.script_utils import construct_data_file, get_target_ecs
# from thefuzz import process

tokenizer = EsmSequenceTokenizer()
def sequence_paths_to_ordering(paths):
    orderings = []
    choices = []
    for path in paths:
        path = [p.replace("<cls>", "").replace("<pad>", "").replace("<eos>", "").replace("<unk>", "") for p in path] # the tokenizer will add back the <cls> and <eos> tokens
        ordering = []
        seq_choices = []
        # one by one add a list of the positions that were changed in each step
        for i in range(1, len(path)):
            prev_seq, curr_seq = tokenizer(path[i-1])["input_ids"], tokenizer(path[i])["input_ids"]
            changed_positions = [j for j in range(len(prev_seq)) if prev_seq[j] != curr_seq[j]]
            ordering.append(changed_positions)
            seq_choices.append([curr_seq[j] for j in changed_positions])
        orderings.append(ordering)
        choices.append(seq_choices)
    return orderings, choices

def filter_logits_by_choices(logits, orderings, choices, pos_only, choice_offset=0):
    filtered_logits = []
    for seq_logits, seq_ordering, seq_choices in zip(logits, orderings, choices):
        seq_filtered = []
        for step_logits, positions, step_choices in zip(seq_logits, seq_ordering, seq_choices):
            if pos_only:
                step_filtered = [torch.clone(step_logits[pos]) for pos in positions]
            else:
                step_filtered = [torch.clone(step_logits[pos][choice - choice_offset]) for pos, choice in zip(positions, step_choices)]
            seq_filtered.append(step_filtered)
        filtered_logits.append(seq_filtered)
    return filtered_logits

def main(
    checkpoint_hash = "8iozrh0r",
    # checkpoint_hash = None,
    class_specific_classifier = True,
    # combined = True,
    # cls_1_temp = 10.0,
    # cls_2_temp = 0.25,
    combined = False,
    cls_1_temp = None,
    cls_2_temp = None,
    unconditional = False,
    natural_language_condition = False,
    use_tag = False,
    # lora = True,
    # lora_hash = "b5wnmfru",
    lora = False,
    lora_hash = None,
    cfg = False,
    guidance_temp = 0.5,
    x1_temp = 0.7,
    stochasticity = 0.0,
    top_ecs = True,
    min_ecs = False,
    num_per_class = 10,
    num_classes = 10,
    batch_size = 3,
    step_strategy = "GILLESPIE", # ALL, GILLESPIE, or NONE
    num_steps = 10000,
    dt = None,
    exit_after_patch = False,
    level_str: str = "level_4",
    contrast: bool = False,
    device: str = "cuda",
    file_name_suffix: str = "",
    max_len: int = None
):
    if max_len is None:
        max_len = ESM1b_Embedding.ESM_MAX_LEN
    data_file = construct_data_file(class_specific_classifier, combined, cls_1_temp, cls_2_temp, unconditional, natural_language_condition, lora, x1_temp, stochasticity, guidance_temp, use_tag, step_strategy, num_steps, dt, level_str, contrast, mask_level=None, top_ecs=top_ecs, min_ecs=min_ecs)
    if lora_hash is not None:
        assert lora, "lora_hash can only be set if lora is True"
        data_file = data_file.parent / (data_file.stem + f"_lora_{lora_hash}" + f"{'' if not cfg else '_cfg'}" + data_file.suffix)
    if combined:
        data_file = data_file.parent / (data_file.stem + f"_{checkpoint_hash}" + data_file.suffix)
    if file_name_suffix != "":
        data_file = data_file.parent / (data_file.stem + f"_{file_name_suffix}" + data_file.suffix)
    print(f"Data file: {data_file}")
    # keys for the saved data file
    keys = ["sequences", "structures", "plddt_mean", "plddt_median", "plddt_min", "plddt_max", "plddt_std", "ptm", "target_ec", "paths", "logits_px", "logits_pyx"]
    struct_keys = ["structures", "plddt_mean", "plddt_median", "plddt_min", "plddt_max", "plddt_std", "ptm"] # just used to check if structure data is present
    
    train_dataset = ECEmbeddingDataset.from_file(SWISSPROT_UNMASKED_DATASET_FOLDER, split="train_overrep", model=ModelType.ESM3)
    test_dataset = ECEmbeddingDataset.from_file(SWISSPROT_UNMASKED_DATASET_FOLDER, split="test", model=ModelType.ESM3)
    target_ecs = get_target_ecs(top_ecs=top_ecs, min_ecs=min_ecs, num_classes=num_classes, target_ec=None, level_str=level_str)
    if level_str == "level_1":
        labels = train_dataset.labels_1
    elif level_str == "level_2":
        labels = train_dataset.labels_2
    elif level_str == "level_3":
        labels = train_dataset.labels_3
    elif level_str == "level_4":
        labels = train_dataset.labels_4

    level_sets = pkl.load(open(SWISSPROT_EC_FOLDER / LEVEL_SETS, "rb"))
    LEVEL_NUM = int(level_str.split("_")[-1])
    idx_to_ec = level_sets[level_str]
    ec_to_idx = {ec: i for i, ec in idx_to_ec.items()}

    label_mask = list(range(len(level_sets["level_4"])))
    esm = ESM3.from_pretrained("esm3-sm-open-v1").to(device).to(torch.float32)

    if unconditional or natural_language_condition:
        classifier = None
    elif lora:
        resume_hash = lora_hash
        checkpoint_path = CHECKPOINT_FOLDER / f"run_{resume_hash}" / "best_model.pt"
        if checkpoint_path.exists():
            print(f"Resuming from checkpoint: {checkpoint_path}")
            model, _ = ESM3_LoRA.from_checkpoint(checkpoint_path, device)
            model.to(device)
        else:
            raise ValueError(f"Checkpoint not found: {checkpoint_path}")
        assert model.ec in target_ecs, f"Model EC {model.ec} not in target ECs {target_ecs}"
        target_ecs = [model.ec]
    elif class_specific_classifier:
        checkpoint_path = get_best_checkpoint(checkpoint_hash)
        classifier, checkpoint = BinaryClassifier.from_checkpoint(checkpoint_path, checkpoint_hash)
        classifier.ec = idx_to_ec[classifier.ec]
        print(f"Loaded class-specific classifier from {checkpoint_path}, trained for EC {classifier.ec}")
        classifier.to(device)
        target_ecs = [classifier.ec]
    elif combined:
        # classifier = CombinedClassifier(classifier_hash="mrdh1641", discriminator_hash="ualtwvxr", levels_dict=level_sets, label_mask=label_mask, time_disc=2.0, preclassifier_temp=cls_1_temp)
        # classifier = CombinedClassifier(classifier_hash="mrdh1641", discriminator_hash="rfpynexd", levels_dict=level_sets, label_mask=label_mask, time_disc=2.0, preclassifier_temp=cls_1_temp)
        classifier = CombinedClassifier(classifier_hash="mrdh1641", discriminator_hash=checkpoint_hash, levels_dict=level_sets, label_mask=label_mask, time_disc=2.0, preclassifier_temp=cls_1_temp, postclassifier_temp=cls_2_temp)
        classifier.to(device)
    else:
        classifier = SingleClassifier(classifier_hash="mrdh1641", levels_dict=level_sets, label_mask=label_mask, time_disc=2.0)
        classifier.to(device)


    # Load cache file if it exists and patch if necessary
    if data_file.exists():
        with open(data_file, "rb") as f:
            saved = pkl.load(f)
        if not all(k in saved for k in struct_keys):
            for k in struct_keys:
                if k in saved: # just regenerate all for simplicity
                    del saved[k]
                saved[k] = []
            for i in tqdm(range(0, len(saved["sequences"]), batch_size), desc="Regenerating structures"):
                prev_struct, prev_plddt, prev_ptm = get_esm3_structs(esm, saved["sequences"][i:i+batch_size])
                saved["structures"].extend(prev_struct)
                saved["plddt_mean"].extend([plddt.mean().item() for plddt in prev_plddt])
                saved["plddt_median"].extend([plddt.median().item() for plddt in prev_plddt])
                saved["plddt_min"].extend([plddt.min().item() for plddt in prev_plddt])
                saved["plddt_max"].extend([plddt.max().item() for plddt in prev_plddt])
                saved["plddt_std"].extend([plddt.std().item() for plddt in prev_plddt])
                saved["ptm"].extend([p.item() for p in prev_ptm])
        if not all(k in saved for k in keys):
            print(f"Missing keys in {data_file}: {keys}")
            print("Padding with None")
            for k in keys:
                if k not in saved:
                    saved[k] = [None] * len(saved["sequences"])
        with open(data_file, "wb") as f:
            pkl.dump(saved, f)
        if exit_after_patch:
            print("Exiting after patching data file")
            return
    else:
        saved = {k: [] for k in keys}

    for ec in tqdm(target_ecs, desc="Target EC progress"):
        num_existing = saved["target_ec"].count(ec)
        if num_existing >= num_per_class:
            print(f"Skipping {ec}, already have {num_existing} samples")
            continue
        num_to_gen = num_per_class - num_existing
        print(f"Generating for EC {ec}, already have {num_existing} samples, need {num_to_gen} more")

        # sample lengths and get masked sequences
        # set model sampling function and log prob function to match target class
        # go through batches to get the samples
        # save the samples, and structure metrics, along with the target EC
        idx = ec_to_idx[ec]
        indices = torch.nonzero(labels[:, idx] == 1).squeeze(1)
        train_dataset_ec = train_dataset.split(indices)
        lengths = [len(s) for s in train_dataset_ec.sequences]
        pre_filter_len = len(lengths)
        lengths = list(filter(lambda x: x < max_len, lengths))
        if len(lengths) == 0 and pre_filter_len > 0:
            lengths = [max_len - 1]
        elif len(lengths) == 0:
            test_indices = torch.nonzero(test_dataset.labels_4[:, idx] == 1).squeeze(1)
            test_dataset_ec = test_dataset.split(test_indices)
            lengths = [len(s) for s in test_dataset_ec.sequences]
            lengths = list(filter(lambda x: x < max_len, lengths))
            if len(lengths) == 0:
                print(f"No sequences found for EC {ec} in train or test, skipping")
                continue

        for batch_st in range(0, num_to_gen, batch_size):
            gen_len = np.random.choice(lengths, size=1, replace=True)[0]
            batch_seqs = ["".join(["<mask>"] * gen_len) for _ in range(min(batch_size, num_to_gen - batch_st))]

            if natural_language_condition:
                ec_to_name = {
                    "EC:2.3.2.27": "RING-type E3 ubiquitin transferase",
                    "EC:2.7.11.1": "Non-specific serine threonine protein kinase",
                    "EC:2.7.7.6": "DNA-directed RNA polymerase",
                    "EC:3.1.26.4": "ribonuclease H",
                    "EC:3.6.4.12": "DNA helicase",
                    "EC:3.6.4.13": "RNA helicase",
                    "EC:4.2.1.33": "3-isopropylmalate dehydratase",
                    "EC:5.2.1.8": "peptidylprolyl isomerase",
                    "EC:7.1.1.2": "NADH:ubiquinone reductase (H(+)-translocating)",
                    "EC:7.1.2.2": "H(+)-transporting two-sector ATPase",

                }
                ec_to_keywords = {
                    "EC:2.3.2.27": ["ring type", "e3 ubiquitin", "ubiquitin transferase"],
                    "EC:2.7.11.1": ["non specific", "serinethreonine kinase"],
                    "EC:2.7.7.6": ["dna directed", "rna polymerase"],
                    "EC:3.1.26.4": ["ribonuclease h"],
                    "EC:3.6.4.12": ["dna helicase"],
                    "EC:3.6.4.13": ["rna helicase"],
                    "EC:4.2.1.33": ["3 isopropylmalate", "isopropylmalate dehydratase"],
                    "EC:5.2.1.8": ["peptidyl prolyl", "isomerase"],
                    "EC:7.1.1.2": ["nadh ubiquinone", "ubiquinone reductase", "proton", "translocating"],
                    "EC:7.1.2.2": ["proton", "transporting", "two sector", "sector atpase"]

                }
                # keywords = process.extract(ec_to_name[ec], esm.tokenizers.function.keywords)
                keywords = ec_to_keywords[ec]
            else:
                keywords = None

            if lora:
                with torch.no_grad():
                    samples = esm3_lora_sampling(
                        model,
                        masked_sequences=batch_seqs,
                        save_paths=True,
                        save_logits=True,
                    )
            elif combined:
                samples = esm3_class_combined_guide_seq(
                    esm, classifier, target_class=(LEVEL_NUM - 1, idx), masked_sequences=batch_seqs, progress_bar=True,
                    guide_temp=guidance_temp, use_tag=use_tag, keywords=keywords, unconditional=unconditional,
                    batch_size=batch_size, x1_temp=x1_temp, stochasticity=stochasticity, num_classes=len(idx_to_ec),
                    steps_strategy=step_strategy, dt=dt, num_steps=num_steps, contrast=contrast, verbose=True,
                )
            elif class_specific_classifier:
                samples = esm3_single_class_guide_seq(
                    esm, classifier, target_class=(LEVEL_NUM - 1, idx), masked_sequences=batch_seqs, progress_bar=True,
                    guide_temp=guidance_temp, use_tag=use_tag, keywords=keywords, unconditional=unconditional,
                    batch_size=batch_size, x1_temp=x1_temp, stochasticity=stochasticity, num_classes=len(idx_to_ec),
                    steps_strategy=step_strategy, dt=dt, num_steps=num_steps, contrast=contrast, verbose=True,
                )
            else:
                samples = esm3_class_guide_seq(
                    esm, classifier, target_class=(LEVEL_NUM - 1, idx), masked_sequences=batch_seqs, progress_bar=True,
                    guide_temp=1.0, use_tag=use_tag, keywords=keywords, unconditional=unconditional,
                    batch_size=batch_size, x1_temp=x1_temp, stochasticity=stochasticity, num_classes=len(idx_to_ec),
                    steps_strategy=step_strategy, dt=dt, num_steps=num_steps, contrast=contrast, verbose=True,
                )
            if not(unconditional or natural_language_condition or lora):
                sampled_seqs, sampled_paths, logits_px, logits_pyx = samples
            else:
                sampled_seqs, sampled_paths, logits_px = samples
                logits_pyx = None
            if any([len(s) > ESM1b_Embedding.ESM_MAX_LEN for s in sampled_seqs]):
                print(f"Sampled sequence length exceeds max length: {ESM1b_Embedding.ESM_MAX_LEN}")
                continue

            with torch.no_grad():
                sampled_structs, plddt, ptm = get_esm3_structs(esm, sampled_seqs)

            saved["sequences"].extend(sampled_seqs)
            saved["structures"].extend(sampled_structs)
            saved["plddt_mean"].extend([plddt.mean().item() for plddt in plddt])
            saved["plddt_median"].extend([plddt.median().item() for plddt in plddt])
            saved["plddt_min"].extend([plddt.min().item() for plddt in plddt])
            saved["plddt_max"].extend([plddt.max().item() for plddt in plddt])
            saved["plddt_std"].extend([plddt.std().item() for plddt in plddt])
            saved["ptm"].extend([p.item() for p in ptm])
            saved["target_ec"].extend([ec] * len(sampled_seqs))
            ordering, choices = sequence_paths_to_ordering(sampled_paths)
            saved["paths"].extend(ordering)
            saved["logits_px"].extend(filter_logits_by_choices(logits_px, ordering, choices, pos_only=False))
            if not lora and not unconditional and not natural_language_condition:
                if class_specific_classifier:
                    pos_to_pick = [[[1] for t in sample] for sample in ordering]
                else:
                    pos_to_pick = [[[idx] for t in sample] for sample in ordering]
                saved["logits_pyx"].extend(filter_logits_by_choices(logits_pyx, pos_to_pick, choices, pos_only=True))

            with open(data_file, "wb") as f:
                pkl.dump(saved, f)

if __name__ == "__main__":
    import fire
    fire.Fire(main)
