# Fully pip install to ensure torch is compatible with torch geometric dependencies
# e.g. torch-scatter, torch-cluster

pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install esm
pip install torch-scatter torch-cluster -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
pip install torch_geometric lightning biopandas loguru wget wandb cpdb-protein jaxtyping dm-tree seaborn hydra-core dotenv py3Dmol