import fire
from datasets import load_dataset
from pdg.esm_ec.constants import SWISSPROT_FASTA

def merge_ec_ds_with_swissprot(swissprot_fasta: str = SWISSPROT_FASTA):
    """
    Merge the EC dataset with the full SwissProt dataset.
    """
    ec_ds = load_dataset("lightonai/SwissProt-EC-leaf").with_format("torch")
    pass

if __name__ == "__main__":
    fire.Fire(merge_ec_ds_with_swissprot)
