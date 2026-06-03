"""
Download proteina dataset
"""

from pdg.fold_class.utils import data_dir, base_dir_proteina
import hydra
import os
import pytorch_lightning as pl


def prepare_proteina_cath_datasets(config_name: str = "fold_classifier"):
    """
    Download all PDB files and processing them into torch geometric data
    according to the processing criteria defined in the config file.

    Note: Running this requires installing the proteina environment
    This can take a long time for the first time, est. 1-2 days
    """
    os.environ["DATA_PATH"] = str(data_dir)

    pl.seed_everything(43)
    version_base = hydra.__version__
    config_path = base_dir_proteina / "configs" / "datasets_config"
    hydra.initialize_config_dir(
        config_dir=f"{config_path}/pdb", version_base=version_base
    )

    cfg = hydra.compose(
        config_name=config_name,
        return_hydra_config=True,
    )
    pdb_datamodule = hydra.utils.instantiate(cfg.datamodule)
    pdb_datamodule.prepare_data()
    pdb_datamodule.setup("fit")


def main():
    prepare_proteina_cath_datasets()


if __name__ == "__main__":
    main()
