import os
from pathlib import Path

# Global variables
# Working directory of the fold_class module
base_dir = Path(__file__).parent.parent
# The working base directory of the proteina submodule
base_dir_proteina = base_dir / "proteina"
# Directory storing data from proteina
data_dir = base_dir / "data"

# The index for CATH label wheen the label is non-present for a level
CATH_LABEL_NULL_IDX = -1
CATH_ALL_LEVELS = ["C", "A", "T"]
# Cookbook size + 5 special tokens
VQVAE_VOCAB_SIZE = 4096 + 5
# The number of classes for each of the CATH level
CATH_NUM_CLASSES = [("C", 5), ("A", 43), ("T", 1336)]

ESM_LOGIN_TOKEN = os.environ.get("HF_TOKEN", "")
