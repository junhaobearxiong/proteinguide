import json
import copy
import numpy as np
import pickle as pkl
from tqdm import tqdm
from pathlib import Path
from pdg.esm_ec.constants import SWISSPROT_RECORDS_FOLDER, SWISSPROT_EC_FOLDER, LEVEL_SETS
from pdg.esm_ec.src.data_processing import proteinfer_example_to_ec_guidance, add_multihot_labels, old_python

num_mask = 9 # so that 10 masked sequences are generated total
shard_size = 10000

if old_python: # just doing initial cleanup using proteinfer
    """
    level_1 has 8 unique ECs
    level_2 has 74 unique ECs
    level_3 has 259 unique ECs
    level_4 has 4366 unique ECs
    Saved 40 shards to /data/ishan/ec_guidance/swiss_prot_ec: 390487 original sequences, 0 masked sequences
    """
    from pdg.esm_ec.protein_dataset import yield_examples
    examples = []
    num_seq = 0
    num_noised = 0
    n_shards = 0
    dataset_level_uq_ecs = {f"level_{i}": set() for i in range(1, 4 + 1)}
    all_records = list(SWISSPROT_RECORDS_FOLDER.glob("*.tfrecord")) # proteinfer records from gcloud
    for record_file in tqdm(all_records):
        for exp in yield_examples(str(record_file)):
            example = proteinfer_example_to_ec_guidance(exp)
            for i in range(1, 4 + 1):
                if example[f"level_{i}"] is not None:
                    dataset_level_uq_ecs[f"level_{i}"].update(example[f"level_{i}"])
            examples.append(example)

            # omitting the masked sequence generation for now
            # # add the example to the dataset
            # mask_levels = np.random.choice(list(range(1, len(seq) + 1)), size=min(num_mask, len(seq)), replace=False)
            # mask_levels = [0] + mask_levels.tolist()
            # for m in mask_levels:
            #     example_masked = copy.deepcopy(example)
            #     masked_positions = sorted(np.random.choice(list(range(len(seq))), size=m, replace=False).tolist()) + [len(seq)]
            #     seq = example_masked["sequence"]
            #     masked_seq = ""
            #     if masked_positions[0] != 0:
            #         masked_seq += seq[:masked_positions[0]]
            #     for i in range(len(masked_positions) - 1):
            #         # note that we are "masking" the first position
            #         st, end = masked_positions[i] + 1, masked_positions[i + 1] 
            #         masked_seq += "<mask>"
            #         masked_seq += seq[st:end]
            #     example_masked["sequence"] = masked_seq
            #     examples.append(example_masked)
            num_seq += 1
            # num_noised += len(mask_levels)
            if len(examples) >= shard_size:
                shard_id = n_shards
                shard_file = SWISSPROT_EC_FOLDER / f"shard_{shard_id}.json"
                json.dump(examples, shard_file.open("w"))
                n_shards += 1
                examples = []

    if len(examples) > 0:
        shard_id = n_shards
        shard_file = SWISSPROT_EC_FOLDER / f"shard_{shard_id}.json"
        json.dump(examples, shard_file.open("w"))
        n_shards += 1

    dataset_level_uq_ecs = {k: sorted(list(v)) for k, v in dataset_level_uq_ecs.items()} # even with the dict, we want the order to be consistent across levels
    dataset_level_uq_ecs = {k: {id: pos for id, pos in enumerate(v)} for k, v in dataset_level_uq_ecs.items()} # level -> ec str -> index
    # to get the indices corresponding to the parent level, we can ge the min/max indices of children in the lower level
    with open(SWISSPROT_EC_FOLDER / LEVEL_SETS, "wb") as f:
        pkl.dump(dataset_level_uq_ecs, f)
    for level, ec_dict in dataset_level_uq_ecs.items():
        print(f"{level} has {len(ec_dict)} unique ECs")
    print(f"Saved {n_shards} shards to {SWISSPROT_EC_FOLDER}: {num_seq} original sequences, {num_noised} masked sequences")
else:
    from pdg.esm_ec.src.data import add_multihot_labels
    add_multihot_labels(SWISSPROT_EC_FOLDER)