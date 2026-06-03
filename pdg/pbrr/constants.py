import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_FOLDER = Path(os.environ.get("PBRR_DATA_DIR", BASE_DIR / "data")).expanduser()
FC_CSV = DATA_FOLDER / "PbrR_Pb_Zn_FC.csv"
SEQ_TOKENS_PATH = DATA_FOLDER / "tokens.pt"
X_TENSOR_PATH = DATA_FOLDER / "X_tensor.pt"
Y_TENSOR_PATH = DATA_FOLDER / "Y_tensor.pt"
SPLITS_DICT_PATH = DATA_FOLDER / "splits_dict.pt"
SSM_MASKED_WT_TOKENIZED_SEQ_PATH = DATA_FOLDER / "ssm_masked_wt_tokenized_seq.pt"
GUIDED_GENERATIONS_PATH = DATA_FOLDER / "generations_guided.pt"
GUIDED_DECODE_ORDERS_PATH = DATA_FOLDER / "generation_decode_orders.pt"
GUIDED_LOGPX_PATH = DATA_FOLDER / "logp_x_g_xt_y.pt"
GUIDED_PY_PATH = DATA_FOLDER / "p_y_B.pt"

CHECKPOINT_FOLDER = DATA_FOLDER / "checkpoints"
PREDICTOR_CHECKPOINT = CHECKPOINT_FOLDER / "predictor.pth"
ORACLE_CHECKPOINT = CHECKPOINT_FOLDER / "oracle.pth"
OUTPUTS_FOLDER = BASE_DIR / "outputs"

MOCE_GENERATIONS_PATH = DATA_FOLDER / "generations_moce.pt"
