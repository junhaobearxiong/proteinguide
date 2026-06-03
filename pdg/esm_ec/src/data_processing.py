import sys

old_python = sys.version_info < (3, 9)
if old_python:
    # For Python versions less than 3.9, use dummy classes
    class ProteinferExample(dict):
        pass

    class ECExample(dict):
        pass
else:
    import torch
    from typing import TypedDict, Dict

    class ProteinferExample(TypedDict):
        label: list[bytes]  # list of labels from various ontologies (EC, GO, STRING, SMR, Pfam, etc.) as bytes
        id: bytes  # uniprot id as bytes
        sequence: bytes # protein sequence as bytes

    class ECExample(TypedDict):
        id: str  # uniprot id
        sequence: str  # protein sequence, may include <mask> tokens
        ec_labels: list[str]  # list of EC labels as strings
        level_1: list[str]  # EC labels at level 1
        level_2: list[str]  # EC labels at level 2
        level_3: list[str]  # EC labels at level 3
        level_4: list[str]  # EC labels at level 4
        label_1: torch.Tensor  # multi-hot label for level 1
        label_2: torch.Tensor  # multi-hot label for level 2
        label_3: torch.Tensor  # multi-hot label for level 3
        label_4: torch.Tensor  # multi-hot label for level 4

def proteinfer_example_to_ec_guidance(exp: ProteinferExample) -> ECExample:
    # do some basic cleanup to get rid of metadata we don't need
    ec_labels = [l.decode("utf-8") for l in exp['label'] if b'EC:' in l] # filter out Gene Ontology labels, etc.
    if len(ec_labels) == 0: # non-enzyme
        ec_labels = ["EC:0.-.-.-", "EC:0.0.-.-", "EC:0.0.0.-", "EC:0.0.0.0"]
    id = exp['id'].decode("utf-8")
    seq = exp['sequence'].decode("utf-8")
    example = {
        "id": id,
        "sequence": seq,
        "ec_labels": ec_labels,
    }
    
    # separate out the labels by level explicitly to make it easy to keep track of unique ids per level
    labels = example['ec_labels']
    example["level_1"] = [l for l in labels if "-.-.-" in l]
    example["level_2"] = [l for l in labels if "-.-" in l and "-.-.-" not in l]
    example["level_3"]= [l for l in labels if ".-" in l and "-.-" not in l]
    example["level_4"] = [l for l in labels if "-" not in l]
    
    # if there aren't any put a None here so that we propagate it through and don't calculate/check the multi-hot labels for it either
    for i in range(1, 5):
        if len(example[f"level_{i}"]) == 0:
            example[f"level_{i}"] = None
    return example

# level_ec_to_idx is Dict[str, Dict[str, int]]]
def add_multihot_labels(examples: ECExample, level_ec_to_idx: dict) -> ECExample:
    """
    Add multi-hot labels to the example.
    """
    if old_python:
        raise Exception("Can't use torch with the old python environment.")

    import torch
    for i in range(1, 5):
        level_list = sorted(list(level_ec_to_idx[f"level_{i}"].values()))
        for example in examples:
            if example[f"level_{i}"] is not None:
                example[f"label_{i}"] = torch.zeros(len(level_ec_to_idx[f"level_{i}"]), dtype=torch.float32)
                for l in example[f"level_{i}"]:
                    idx = level_list.index(l)
                    example[f"label_{i}"][idx] = 1.0
            else:
                example[f"label_{i}"] = None
    return examples