#!/usr/bin/env python3
"""
Sampling test script for ESM3 with two modes:

- cond_annot: Run annotation-conditioned sampling via esm_structure_cond_annot_sample
- sft:        Load an SFT checkpoint and sample via esm_structure_default_sample
"""

import os
import torch
from pathlib import Path
import lightning as pl

# Add project root to path
import sys
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from esm.models.esm3 import ESM3
from huggingface_hub import login
from pdg.esm_utils.esm_sampling import (
    esm_structure_cond_annot_sample,
    esm_structure_default_sample,
)
from pdg.fold_class.datasets.create_cath_interpro_mapping import map_cath_code_to_interpro_labels
from pdg.fold_class.generation.generation_utils import tokens_to_pdb
from pdg.utils.model_utils import (
    load_esm3_pretrained,
    load_sft_into_esm3,
)

# Try to load ESM login token
try:
    from pdg.fold_class.utils.globals import ESM_LOGIN_TOKEN
    os.environ["HF_TOKEN"] = ESM_LOGIN_TOKEN
except ImportError:
    pass  # Will use HF_TOKEN environment variable if available

def _is_lora_checkpoint_state(state_dict: dict) -> bool:
    """Heuristically detect if the Lightning checkpoint contains PEFT/LoRA params.

    We look for common PEFT markers in keys like 'lora_A', 'lora_B', or 'peft_config'.
    """
    for k in state_dict.keys():
        if "lora_A" in k or "lora_B" in k or "lora_" in k or "peft" in k:
            return True
    return False


def _infer_adapter_dir_from_ckpt(ckpt_path: str | Path) -> Path | None:
    # Deprecated local copy kept for backward compatibility if needed by callers
    from pdg.utils.model_utils import infer_adapter_dir_from_ckpt
    return infer_adapter_dir_from_ckpt(ckpt_path)


def _load_sft_checkpoint_into_model(model: ESM3, ckpt_path: str, device: torch.device, lora_adapter_dir: str | None = None):
    # Delegate to shared utility; returns the (possibly PEFT-wrapped) model
    return load_sft_into_esm3(
        base_model=model,
        ckpt_path=ckpt_path,
        device=device,
        lora_adapter_dir=lora_adapter_dir,
        is_trainable=False,
        make_eval=True,
    )


def main():
    import argparse
    parser = argparse.ArgumentParser(description="ESM3 sampling test")
    parser.add_argument("--mode", type=str, choices=["cond_annot", "sft"], default="cond_annot")
    parser.add_argument("--length", type=int, default=150)
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--cath_code", type=str, default="2.60.40")
    parser.add_argument("--x1_temp", type=float, default=0.7)
    parser.add_argument("--sft_checkpoint", type=str, default=None, help="Path to SFT checkpoint when mode=sft")
    parser.add_argument("--lora_adapter_dir", type=str, default=None, help="Optional path to LoRA adapter dir. If omitted, will auto-detect.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    # Set up output directory
    out_dir_name = "output_sft_test" if args.mode == "sft" else "output_cond_annot_test"
    output_dir = Path(f"tests/{out_dir_name}")
    output_dir.mkdir(exist_ok=True)
    
    # Set up device
    device = torch.device("cuda")
    print(f"Using device: {device}")
    
    # Load ESM3 model
    print("Loading ESM3 model...")
    # Login with token (assumes ESM_LOGIN_TOKEN environment variable is set)
    esm_token = os.getenv("HF_TOKEN")
    if esm_token:
        login(token=esm_token)
    
    pl.seed_everything(args.seed)
    model = load_esm3_pretrained(device=device)
    if args.mode == "sft":
        assert args.sft_checkpoint is not None, "--sft_checkpoint is required when mode=sft"
        model = _load_sft_checkpoint_into_model(model, args.sft_checkpoint, device, lora_adapter_dir=args.lora_adapter_dir)
    
    # Prepare batch inputs
    batch_lengths = torch.tensor([args.length] * args.num_samples, device=device)

    if args.mode == "cond_annot":
        print("Loading CATH to InterPro mapping...")
        # Get the InterPro labels for the CATH code
        interpro_labels = map_cath_code_to_interpro_labels(args.cath_code)
        print(f"CATH code {args.cath_code} maps to InterPro labels: {interpro_labels}")
        batch_function_annotations = [interpro_labels] * args.num_samples  # List of lists
    
    # Extract C-level class from CATH code (e.g., "2.60.40" -> 2)
    c_level_class = int(args.cath_code.split('.')[0])
    batch_c_level_classes = [c_level_class] * args.num_samples
    
    print(f"Mode: {args.mode}")
    print(f"Generating {args.num_samples} samples with length {args.length}...")
    print(f"C-level class: {c_level_class}")
    print(f"Temperature: {args.x1_temp}")
    
    # Generate samples
    try:
        if args.mode == "cond_annot":
            outputs = esm_structure_cond_annot_sample(
                model=model,
                batch_lengths=batch_lengths,
                batch_function_annotations=batch_function_annotations,
                batch_c_level_classes=batch_c_level_classes,
                num_samples=args.num_samples,
                x1_temp=args.x1_temp,
                return_decoded_tokens=True,
                annotation_is_interpro_tag=True,
                use_secondary_structure_with_function_annotations=False,
            )
        else:
            outputs = esm_structure_default_sample(
                model=model,
                batch_lengths=batch_lengths,
                num_samples=args.num_samples,
                x1_temp=args.x1_temp,
                return_decoded_tokens=True,
            )
        
        print(f"Generated {len(outputs['coords'])} samples successfully!")
        
        # Save samples as PDB files
        for i, (tokens, length_tensor, coords, plddt, ptm) in enumerate(zip(
            outputs['structure_tokens'], outputs['lengths'], outputs['coords'], outputs['plddt'], outputs['ptm']
        )):
            tag = args.mode
            pdb_path = output_dir / f"sample_{i+1}_{tag}_cath_{args.cath_code}.pdb"
            
            # Use the same PDB saving utility as the main generation script
            tokens_to_pdb(esm_model=model, tokens=tokens, output_path=str(pdb_path))
            
            ptm_score = ptm.item() if ptm is not None else "N/A"
            mean_plddt = plddt.mean().item() if plddt is not None else "N/A"
            
            print(f"  Sample {i+1}: {pdb_path}")
            print(f"    PTM: {ptm_score:.3f}")
            print(f"    Mean pLDDT: {mean_plddt:.3f}")
        
        print(f"\nAll samples saved to: {output_dir}")
        print("Please visually inspect the PDB files to verify structural quality!")
        
    except Exception as e:
        print(f"Error during generation: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
