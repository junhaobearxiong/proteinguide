# ESM-EC Protein Design with Discrete Guidance

This directory contains the implementation for protein design using ESM3 with discrete guidance for enzyme classification (EC) prediction.

## Environment Setup

### Prerequisites
- Anaconda or Miniconda
- Mamba (recommended for faster installation)
- Git

### Creating the Conda Environment

1. **Install dependencies using mamba** (recommended for faster builds):
    ```bash
    mamba env create -f {pdg_repo_home}/env.yml
    ```
    
    Or with conda if mamba is not available:
    ```bash
    conda env create -f {pdg_repo_home}/env.yml
    ```

2. **Activate the environment**:
    ```bash
    conda activate pdg
    ```

3. **Install pip requirements**:
    ```bash
    pip install -r requirements.txt
    ```

4. **Install the PDG package in development mode**:
    ```bash
    cd {pdg_repo_home}
    echo -e "from setuptools import setup, find_packages\n\nsetup(name='prot_dg', version='1.0', packages=find_packages())" > setup.py
    pip install -e .
    ```

## Dataset and Dependencies Setup

### Data Organization

1. **Create a data directory**:
    ```bash
    mkdir /path/to/your/DATA_FOLDER
    export DATA_FOLDER=/path/to/your/DATA_FOLDER
    ```

2. **Extract the ESM-EC dataset**:
    - Download `esm_ec.tar.gz` from [zenodo](https://zenodo.org/records/15635061)
    - Extract the archive outside the PDG repository:
    ```bash
    tar -xzf esm_ec.tar.gz
    ```

### Dataset Structure

The extracted archive contains four main components:

1. **`checkpoints/`**: Pre-trained noisy predictor models
2. **`dataset/`**: Training and testing data
    - `swiss_prot_ec/`: Post-processed dataset from proteinfer
    - `swiss_prot_ec_masked_dataset/`: Train/test splits for noisy predictor
    - `swiss_prot_ec_unmasked_dataset/`: Train/test splits for denoised predictor
3. **`CLEAN/`**: Forked CLEAN repository with necessary data files
4. **`esm/`**: Forked ESM3 repository

### Installation Steps

1. **Move checkpoints**:
    ```bash
    mv checkpoints {pdg_repo_home}/pdg/esm_ec/
    ```

2. **Configure data path**:
    ```bash
    # Move dataset to your chosen location
    mv dataset/* $DATA_FOLDER/
    
    # Create environment configuration
    echo "DATA_FOLDER=$DATA_FOLDER" > {pdg_repo_home}/pdg/esm_ec/.env
    ```

3. **Install CLEAN dependency**:
    ```bash
    cd CLEAN/app
    python build.py install
    ```
    > **Note**: Original repository: https://github.com/ishan-gaur/CLEAN.git

4. **Install ESM dependency**:
    ```bash
    cd esm
    pip install -e .
    ```
    > **Note**: Original repository: https://github.com/evolutionaryscale/esm.git

## Training the Noisy Classifier

To retrain the ensemble masked predictor:

```bash
python pdg/esm_ec/scripts/train_ensemble_masked.py
```

**Important**: Monitor the Weights & Biases (wandb) experiment to obtain the checkpoint hash needed for the generation script.

TODO: Add configuration options and hyperparameters documentation

## Protein Redesign Generation

Use the following script to generate redesigned protein sequences:

```bash
python pdg/esm_ec/scripts/ec_recovery_generation.py
```

### Key Parameters

| Parameter | Example | Description |
|-----------|---------|-------------|
| `mask_level` | 0.8 | Proportion of residues to redesign (0.0-1.0) |
| `unconditional` | True | If True: sample using ESM3 only; If False: use noisy predictor guidance |
| `predictor_hash` | "mrdh1641" | Checkpoint hash of the predictor for guidance |
| `num_per_class` | 10 | Number of samples to generate per enzyme class |
| `target_ec` | "EC:6.3.5.2" | Specific enzyme class to sample from |
| `num_classes` | 65 | Number of classes to sample from (ignored if `target_ec` is set) |
| `top_ecs` | False | Use top-n most represented enzyme classes |
| `min_ecs` | True | Use top-n least represented enzyme classes |
| `batch_size` | 3 | Controls caching frequency (batching not fully implemented) |

### Usage Examples

TODO: Add specific command examples for different use cases

## Dataset Reproduction

To reproduce the dataset from scratch:

1. **Download the proteinfer dataset** from [Google Cloud Storage](https://console.cloud.google.com/storage/browser/brain-genomics-public/research/proteins/proteinfer/datasets/swissprot/random)

2. **Clone the proteinfer repository**:
    ```bash
    git clone https://github.com/google-research/proteinfer.git
    ```

3. **Run the preprocessing notebook**:
    ```bash
    jupyter notebook pdg/esm_ec/notebooks/proteinfer_dataset_reprocessing.ipynb
    ```

TODO: Add detailed steps for dataset preprocessing and requirements

## Troubleshooting

TODO: Add common issues and solutions
