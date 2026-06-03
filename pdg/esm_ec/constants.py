import os
from enum import Enum
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import login
load_dotenv()


# Load environment variables from .env file
load_dotenv()

# hf_token = os.getenv("HF_TOKEN")
# if hf_token:
#     login(token=hf_token)
#     print("Logged in to Hugging Face successfully!")
# else:
#     print("HUGGINGFACE_TOKEN not found in .env file.")

# level_1 has 8 unique ECs
# level_2 has 74 unique ECs
# level_3 has 259 unique ECs
# level_4 has 4366 unique ECs

DATA_FOLDER = Path("/data/ishan/ec_guidance")
SWISSPROT_FASTA = DATA_FOLDER / "uniprot_sprot.fasta"
OUTPUT_FOLDER = Path(__file__).parent / "output"

# DON'T CHANGE: SET ACCORDING TO THE CONSTANTS SET IN esm_ec/notebooks/proteinfer_dataset_reprocessing.ipynb
SWISSPROT_RECORDS_FOLDER = DATA_FOLDER / "proteinfer_dataset"
SWISSPROT_EC_FOLDER = DATA_FOLDER / "swiss_prot_ec/" # contains the transformed samples from the proteinfer dataset as json, along with the versions with multi-hot torch.tensor labels, saved as pkl
SWISSPROT_MULTIHOT_FOLDER = DATA_FOLDER / "swiss_prot_ec_multi_hot"
SWISSPROT_EMBED_ESM1_FOLDER = DATA_FOLDER / "swiss_prot_ec_embeddings_esm1b"
SWISSPROT_EMBED_ESM3_FOLDER = DATA_FOLDER / "swiss_prot_ec_embeddings_esm3"
SWISSPROT_UNMASKED_DATASET_FOLDER = DATA_FOLDER / "swiss_prot_ec_unmasked_dataset" # contains the cache files for different splits for the unmasked dataset
SWISSPROT_MASKED_DATASET_FOLDER = DATA_FOLDER / "swiss_prot_ec_masked_dataset" # contains the cache files for different splits for the masked dataset

ESM_EC_FOLDER = DATA_FOLDER / "esm_samples"
SWISSPROT_DISCRIM_DATASET_FOLDER = DATA_FOLDER / "swiss_prot_discriminator_dataset"

LEVEL_SETS = "level_ec_to_idx.pkl"

for folder in [
    SWISSPROT_RECORDS_FOLDER,
    SWISSPROT_EC_FOLDER,
    SWISSPROT_MULTIHOT_FOLDER,
    SWISSPROT_EMBED_ESM1_FOLDER,
    SWISSPROT_EMBED_ESM3_FOLDER,
    SWISSPROT_UNMASKED_DATASET_FOLDER,
    SWISSPROT_MASKED_DATASET_FOLDER
]:
    if not folder.exists():
        folder.mkdir()

CLEAN_FOLDER = Path("/home/ishan/local_dependencies/CLEAN/app/")
CLEAN_DATA_FOLDER = CLEAN_FOLDER / "data"
CLEAN_CHECKPOINT_FOLDER = CLEAN_DATA_FOLDER / "pretrained"
CLEAN_MLP = CLEAN_CHECKPOINT_FOLDER / "split100.pth"
CLEAN_RESULTS_TMP_FILE = CLEAN_FOLDER / "results"
CLEAN_GMM = CLEAN_CHECKPOINT_FOLDER / "gmm_ensumble.pkl"

UNMASKED_DATASET_EMBEDDINGS = SWISSPROT_UNMASKED_DATASET_FOLDER / "clean_embeddings.pt"
UNMASKED_DATASET_LABELS = {f"level_{i}": SWISSPROT_UNMASKED_DATASET_FOLDER / f"labels_level_{i}.pt" for i in range(1, 5)}
UNMASKED_DATASET_PIDS = SWISSPROT_UNMASKED_DATASET_FOLDER / "protein_ids.pkl"

class ModelType(Enum):
    ESM1 = "esm1b"
    ESM3 = "esm3"

CHECKPOINT_FOLDER = Path("/home/ishan/protein_discrete_guidance/pdg/esm_ec/checkpoints")
CLEAN_CLUSTER_CENTERS = CHECKPOINT_FOLDER / "cluster_centers.pt"