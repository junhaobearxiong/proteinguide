#!/usr/bin/env python3
"""
Minimal benchmark to sample ESM3 structure tokens for a single CATH code and length
using three samplers: unguided (default ESM), unguided_fm (flow matching), guided
(flow matching with fold-class predictor guidance).

Purpose: Quickly visualize a few examples, see metrics, and measure sampling time.

Outputs:
- PDBs saved under: pdg/fold_class/tests/output_sampling_test/<sampler_name>/pdb_files/
- Metrics saved under: pdg/fold_class/tests/output_sampling_test/<sampler_name>/metrics/

Notes:
- Requires ESM3 access token configured via pdg.fold_class.utils.globals.ESM_LOGIN_TOKEN
- Uses default classifier checkpoints if not specified (see metrics.py)
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any

import torch
from huggingface_hub import login

from pdg.fold_class.generation.generation_utils import (
    get_fold_class_predictor_log_prob_func,
    load_structure_token_fold_classifier,
    tokens_to_pdb,
)
from pdg.fold_class.generation.metrics import compute_fold_class_generation_metrics
from pdg.fold_class.utils.globals import ESM_LOGIN_TOKEN
from pdg.esm_utils.esm_sampling import (
    esm_structure_fm_sample,
    esm_structure_default_sample,
)
from pdg.utils.model_utils import load_esm3_pretrained


def _prepare_output_dirs(base_dir: Path, sampler_name: str) -> Dict[str, Path]:
    out_dir = base_dir / sampler_name
    pdb_dir = out_dir / "pdb_files"
    metrics_dir = out_dir / "metrics"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    return {"base": out_dir, "pdb": pdb_dir, "metrics": metrics_dir}


def _save_tokens_as_pdbs(model, outputs: Dict[str, Any], cath_code: str, pdb_dir: Path):
    # Save a PDB per sample with descriptive names
    for i, (tokens, length) in enumerate(
        zip(outputs["structure_tokens"], outputs["lengths"])  # type: ignore
    ):
        fname = f"cath_{cath_code.replace('.', '_')}-len_{int(length)}-sample_{i+1}.pdb"
        tokens_to_pdb(esm_model=model, tokens=tokens, output_path=str(pdb_dir / fname))


def run_unguided(
    model, length: int, num_samples: int, x1_temp: float
) -> Dict[str, Any]:
    batch_lengths = torch.tensor([length] * num_samples, device=model.device)
    t0 = time.time()
    outputs = esm_structure_default_sample(
        model=model,
        batch_lengths=batch_lengths,
        num_samples=num_samples,
        x1_temp=x1_temp,
        return_decoded_tokens=False,
    )
    dt = time.time() - t0
    return {"outputs": outputs, "sampling_time": dt}


def run_unguided_fm(
    model,
    length: int,
    num_samples: int,
    x1_temp: float,
    dt: float,
    stochasticity: float,
) -> Dict[str, Any]:
    batch_lengths = torch.tensor([length] * num_samples, device=model.device)
    t0 = time.time()
    outputs = esm_structure_fm_sample(
        model=model,
        batch_lengths=batch_lengths,
        num_samples=num_samples,
        dt=dt,
        x1_temp=x1_temp,
        stochasticity=stochasticity,
        return_decoded_tokens=False,
    )
    dur = time.time() - t0
    return {"outputs": outputs, "sampling_time": dur}


def run_guided(
    model,
    length: int,
    num_samples: int,
    x1_temp: float,
    dt: float,
    guide_temp: float,
    stochasticity: float,
    cath_code: str,
    classifier_ckpt: str | None,
) -> Dict[str, Any]:
    batch_lengths = torch.tensor([length] * num_samples, device=model.device)

    # Load fold classifier and build predictor log-prob function
    if classifier_ckpt is None:
        # Let metrics default handle ckpt discovery; here we still need a model for guidance
        # Use same default as metrics.py when fold_classifier_type=="token"
        from pdg.fold_class.utils.globals import base_dir as _base

        classifier_ckpt = str(
            Path(_base)
            / "outputs"
            / "fold_classifier"
            / "03312025"
            / "checkpoints"
            / "epoch=70-step=26057.ckpt"
        )

    token_classifier = load_structure_token_fold_classifier(
        ckpt_path=classifier_ckpt,
        device=model.device,
        one_hot_encode_input=True,
    )

    # Convert cath_code to labels using dataset utility via fold_class_guidance
    from pdg.fold_class.datasets.cath_dataset import (
        get_label_for_cath_code,
        create_mapping_cath_code_to_label,
    )

    mapping = create_mapping_cath_code_to_label()
    labels_list = [
        get_label_for_cath_code(cath_code=cath_code, cath_code_to_label_mapping=mapping)
        for _ in range(num_samples)
    ]
    labels = torch.tensor(labels_list, device=model.device)

    predictor_log_prob = get_fold_class_predictor_log_prob_func(
        noisy_classifier=token_classifier,
        labels=labels,
        sum_level=False,
    )

    t0 = time.time()
    outputs = esm_structure_fm_sample(
        model=model,
        batch_lengths=batch_lengths,
        num_samples=num_samples,
        dt=dt,
        x1_temp=x1_temp,
        guide_temp=guide_temp,
        stochasticity=stochasticity,
        predictor_log_prob=predictor_log_prob,
        return_decoded_tokens=False,
    )
    dur = time.time() - t0
    return {"outputs": outputs, "sampling_time": dur}


def compute_and_move_metrics(sample_dir: Path, metrics_dir: Path) -> Dict[str, Any]:
    # Compute metrics in place (writes to sample_dir)
    results = compute_fold_class_generation_metrics(
        output_dir=str(sample_dir),
        fold_classifier_type="token",
        recompute_predictions=True,
        verbose=False,
        batch_size=64,
    )

    # Move JSONs into metrics_dir
    for name in [
        "reclassification_results.json",
        "reclassification_metrics.json",
        "reclassification_metrics_per_class.json",
    ]:
        src = sample_dir / name
        if src.exists():
            dst = metrics_dir / name
            if dst.exists():
                dst.unlink()
            src.replace(dst)

    return results


def main():
    parser = argparse.ArgumentParser(description="Test fold class samplers")
    parser.add_argument(
        "--cath_code",
        type=str,
        default="2.40",
        help="Target CATH code, e.g. 2.40 or 2.40.190",
    )
    parser.add_argument(
        "--length", type=int, default=150, help="Sequence length to generate"
    )
    parser.add_argument("--num_samples", type=int, default=50)
    parser.add_argument("--x1_temp", type=float, default=0.7)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--stochasticity", type=float, default=0.0)
    parser.add_argument("--guide_temp", type=float, default=0.01)
    parser.add_argument(
        "--classifier_ckpt",
        type=str,
        default=None,
        help="Optional path to fold classifier ckpt for guidance",
    )
    parser.add_argument("--gpu", type=int, default=None, help="Optional GPU id")
    args = parser.parse_args()

    base_output = Path(__file__).resolve().parent / "output_sampling_test"
    base_output.mkdir(parents=True, exist_ok=True)

    # Device
    if (
        args.gpu is not None
        and torch.cuda.is_available()
        and args.gpu < torch.cuda.device_count()
    ):
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(args.gpu)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Models
    login(token=ESM_LOGIN_TOKEN)
    esm_model = load_esm3_pretrained(device=device)

    summary = {}

    # unguided (default ESM sampling)
    dirs = _prepare_output_dirs(base_output, "unguided")
    res = run_unguided(
        model=esm_model,
        length=args.length,
        num_samples=args.num_samples,
        x1_temp=args.x1_temp,
    )
    _save_tokens_as_pdbs(esm_model, res["outputs"], args.cath_code, dirs["pdb"])  # type: ignore
    metrics = compute_and_move_metrics(dirs["base"], dirs["metrics"])  # type: ignore
    summary["unguided"] = {
        "sampling_time": res["sampling_time"],
        "samples_per_sec": args.num_samples / max(res["sampling_time"], 1e-6),
        "metrics_dir": str(dirs["metrics"]),
    }

    # unguided_fm
    dirs = _prepare_output_dirs(base_output, "unguided_fm")
    res = run_unguided_fm(
        model=esm_model,
        length=args.length,
        num_samples=args.num_samples,
        x1_temp=args.x1_temp,
        dt=args.dt,
        stochasticity=args.stochasticity,
    )
    _save_tokens_as_pdbs(esm_model, res["outputs"], args.cath_code, dirs["pdb"])  # type: ignore
    metrics = compute_and_move_metrics(dirs["base"], dirs["metrics"])  # type: ignore
    summary["unguided_fm"] = {
        "sampling_time": res["sampling_time"],
        "samples_per_sec": args.num_samples / max(res["sampling_time"], 1e-6),
        "metrics_dir": str(dirs["metrics"]),
    }

    # guided
    dirs = _prepare_output_dirs(base_output, "guided")
    res = run_guided(
        model=esm_model,
        length=args.length,
        num_samples=args.num_samples,
        x1_temp=args.x1_temp,
        dt=args.dt,
        guide_temp=args.guide_temp,
        stochasticity=args.stochasticity,
        cath_code=args.cath_code,
        classifier_ckpt=args.classifier_ckpt,
    )
    _save_tokens_as_pdbs(esm_model, res["outputs"], args.cath_code, dirs["pdb"])  # type: ignore
    metrics = compute_and_move_metrics(dirs["base"], dirs["metrics"])  # type: ignore
    summary["guided"] = {
        "sampling_time": res["sampling_time"],
        "samples_per_sec": args.num_samples / max(res["sampling_time"], 1e-6),
        "metrics_dir": str(dirs["metrics"]),
    }

    # Print concise summary
    print("\n=== Fold Class Sampling Test Summary ===")
    for k, v in summary.items():
        print(
            f"{k:<12} time: {v['sampling_time']:.2f}s, samples/s: {v['samples_per_sec']:.2f}, metrics: {v['metrics_dir']}"
        )

    # Save JSON summary next to outputs
    with open(base_output / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n✅ Sampling tests completed!")


if __name__ == "__main__":
    main()
