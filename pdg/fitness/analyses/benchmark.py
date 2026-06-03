"""Timing benchmark: unguided vs guided vs SFT wall-clock for the ESM3 fitness experiment.

Measures pure sequence-sampling wall-clock for each method, exactly as it is run to
produce the paper figures (plain fp32, no autocast/TF32/compile; trajectory bookkeeping
excluded so only the cost of generating sequences is timed):

  * unguided : ESM3 native iterative decoding (esm_sequence_default_sample), L steps, temp 0.7
  * guided   : masked flow-matching with TAG joint-predictor guidance (dt=0.01, gamma=10), temp 0.7
  * sft      : LoRA-adapted ESM3, same native decoding as unguided

Each method's sampling settings (predictor dir, y*, schedule, adapter, temperature, steps)
are read from configs/generation/generate_{protein}_{method}.yaml, so this tracks whatever
the figures used. Only num_samples/batch_size are overridden (default 100, single batch).

Unguided and guided share one base ESM3; SFT loads a fresh base ESM3 per protein and attaches
the protein-specific LoRA adapter (PEFT injects layers in place, so it cannot reuse the base).

Usage:
    python pdg/fitness/analyses/benchmark.py \
        [--proteins creilov pabp ube4b] [--methods unguided guided sft] \
        [--num_samples 100] [--reps 3] [--warmup 1] [--out path/to/timing.csv]
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import os
import time
from statistics import mean
from typing import Callable, Dict, List, Tuple

os.environ.setdefault("TQDM_DISABLE", "1")

import sys

import torch
import yaml
from loguru import logger

logger.remove()  # drop default DEBUG handler (silences per-Euler-step guidance logs)
logger.add(sys.stderr, level="INFO")

from pdg.fitness.constants import BASE_DIR, get_wt_seq
from pdg.fitness.utils import (
    create_esm_x1_cond,
    esm_sequence_default_sample,
    esm_sequence_fm_sample,
    get_guidance_log_prob,
    load_predictor_models_from_run_dir,
    prepare_sequence_and_fixed_positions,
)
from pdg.fitness.generation import (
    _resolve_latest_lora_adapter_dir_from_run,
    _resolve_lora_adapter_dir_from_run,
    _resolve_step_lora_adapter_dir_from_run,
)
from pdg.utils.model_utils import attach_lora_adapters, load_esm3_pretrained

CONFIG_DIR = BASE_DIR / "configs" / "generation"
METHOD_TO_SAMPLER = {"unguided": "default", "guided": "guided", "sft": "sft"}


def _load_gen_cfg(protein: str, method: str) -> dict:
    sampler = METHOD_TO_SAMPLER[method]
    cfg_path = CONFIG_DIR / f"generate_{protein}_{sampler}.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Generation config not found: {cfg_path}")
    with open(cfg_path, "r") as f:
        return yaml.safe_load(f)


def _timeit(fn: Callable[[], None], reps: int, warmup: int) -> float:
    """Mean wall-clock per call over `reps`, after `warmup` untimed calls."""
    quiet = io.StringIO()
    with contextlib.redirect_stdout(quiet):  # silence sampler prints / progress
        for _ in range(warmup):
            fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def _resolve_sft_adapter(cfg: dict):
    sft = cfg.get("sft", {}) or {}
    run_dir = BASE_DIR / sft["run_dir"]
    mode = sft.get("adapter_dir_mode", "from_ckpt")
    if mode == "from_step":
        return _resolve_step_lora_adapter_dir_from_run(run_dir, int(sft["adapter_step"]))
    if mode == "latest":
        return _resolve_latest_lora_adapter_dir_from_run(run_dir)
    return _resolve_lora_adapter_dir_from_run(run_dir)


def _make_default_runner(model, x1_cond, num_samples: int, cfg: dict) -> Callable[[], None]:
    s = cfg.get("sampling", {})
    x1_temp = float(s.get("x1_temp", 0.7))
    num_steps = s.get("num_steps")
    num_steps = int(num_steps) if num_steps is not None else None

    def run():
        esm_sequence_default_sample(
            model=model,
            x1_cond=x1_cond,
            num_samples=num_samples,
            x1_temp=x1_temp,
            num_steps=num_steps,
        )

    return run


def _make_guided_runner(
    model, x1_cond, num_samples: int, cfg: dict, protein: str, mutated_region
) -> Callable[[], None]:
    s = cfg["sampling"]
    dt = float(s.get("dt", 0.01))
    x1_temp = float(s.get("x1_temp", 0.7))
    guide_temp = float(s.get("guide_temp", 1.0))
    use_tag = bool(s.get("use_tag", True))
    y_star = float(s.get("y_star", 0.0))
    stochasticity = float(s.get("stochasticity", 0.0))
    schedule = s.get("joint_predictor_schedule")

    predictor_run_dir = BASE_DIR / s["predictor_run_dir"]
    models = load_predictor_models_from_run_dir(run_dir=str(predictor_run_dir))
    x1_cond_seq_only = x1_cond[:, 1:-1]

    def predictor_log_prob(xt, t):
        return get_guidance_log_prob(
            models=models,
            xt=xt,
            y_star=y_star,
            t=t,
            dataset_name=protein,
            full_length_input=False,
            mutated_region=mutated_region,
            joint_predictor_schedule=schedule,
        )

    def run():
        esm_sequence_fm_sample(
            model=model,
            x1_cond=x1_cond_seq_only,
            num_samples=num_samples,
            dt=dt,
            x1_temp=x1_temp,
            stochasticity=stochasticity,
            predictor_log_prob=predictor_log_prob,
            guide_temp=guide_temp,
            use_tag=use_tag,
            batch_size=num_samples,
            return_trajectory=False,
            verbose=False,
        )

    return run


def benchmark(
    proteins: List[str],
    methods: List[str],
    num_samples: int,
    reps: int,
    warmup: int,
) -> List[Dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        logger.warning("CUDA not available; timings on CPU are not representative.")

    model_base = None
    if any(m in ("unguided", "guided") for m in methods):
        logger.info("Loading base ESM3 (shared by unguided + guided)...")
        model_base = load_esm3_pretrained(device=device)

    rows: List[Dict] = []
    for protein in proteins:
        wt = get_wt_seq(protein)
        input_seq, fixed_positions, mutated_region = prepare_sequence_and_fixed_positions(
            dataset_name=protein, full_length_input=False, wt_seq=wt
        )
        x1_cond = create_esm_x1_cond(
            wt_seq=input_seq,
            fixed_positions=fixed_positions or [],
            mask_fraction=1.0,  # fully masked, matching the generation configs
            batch_size=num_samples,
            device=device,
        )
        L = x1_cond.shape[1] - 2  # designed residues (excl. BOS/EOS)

        for method in methods:
            cfg = _load_gen_cfg(protein, method)
            if method == "unguided":
                runner = _make_default_runner(model_base, x1_cond, num_samples, cfg)
                sft_model = None
            elif method == "guided":
                runner = _make_guided_runner(
                    model_base, x1_cond, num_samples, cfg, protein, mutated_region
                )
                sft_model = None
            elif method == "sft":
                adapter_dir = _resolve_sft_adapter(cfg)
                logger.info(f"[{protein}] attaching LoRA adapter: {adapter_dir}")
                sft_model = attach_lora_adapters(
                    load_esm3_pretrained(device=device), str(adapter_dir), is_trainable=False
                )
                sft_model.eval()
                runner = _make_default_runner(sft_model, x1_cond, num_samples, cfg)
            else:
                raise ValueError(f"Unknown method: {method}")

            t = _timeit(runner, reps=reps, warmup=warmup)
            rows.append(
                {
                    "protein": protein,
                    "method": method,
                    "L": L,
                    "num_samples": num_samples,
                    "sec_total": t,
                    "ms_per_sample": 1000.0 * t / num_samples,
                }
            )
            logger.info(
                f"[{protein}] {method}: {t:.3f}s for {num_samples} samples "
                f"({1000.0 * t / num_samples:.1f} ms/sample)"
            )

            if sft_model is not None:
                del sft_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    return rows


def _print_table(rows: List[Dict]) -> None:
    proteins = sorted({r["protein"] for r in rows})
    methods = [m for m in ("unguided", "guided", "sft") if any(r["method"] == m for r in rows)]
    by = {(r["protein"], r["method"]): r for r in rows}

    print(f"\nPer-protein wall-clock for {rows[0]['num_samples']} samples (seconds)\n")
    header = f"{'protein':<10}{'L':>5}" + "".join(f"{m:>12}" for m in methods)
    if "unguided" in methods and "guided" in methods:
        header += f"{'g/u':>8}"
    if "unguided" in methods and "sft" in methods:
        header += f"{'sft/u':>8}"
    print(header)
    print("-" * len(header))
    for p in proteins:
        L = next(by[(p, m)]["L"] for m in methods if (p, m) in by)
        line = f"{p:<10}{L:>5}"
        for m in methods:
            line += f"{by[(p, m)]['sec_total']:>12.3f}" if (p, m) in by else f"{'--':>12}"
        if "unguided" in methods and "guided" in methods and (p, "unguided") in by and (p, "guided") in by:
            line += f"{by[(p, 'guided')]['sec_total'] / by[(p, 'unguided')]['sec_total']:>7.2f}x"
        if "unguided" in methods and "sft" in methods and (p, "unguided") in by and (p, "sft") in by:
            line += f"{by[(p, 'sft')]['sec_total'] / by[(p, 'unguided')]['sec_total']:>7.2f}x"
        print(line)
    print("-" * len(header))

    if "unguided" in methods and "guided" in methods:
        ratios = [
            by[(p, "guided")]["sec_total"] / by[(p, "unguided")]["sec_total"]
            for p in proteins
            if (p, "guided") in by and (p, "unguided") in by
        ]
        if ratios:
            print(f"\nMean guided/unguided ratio: {mean(ratios):.2f}x")
    if "unguided" in methods and "sft" in methods:
        ratios = [
            by[(p, "sft")]["sec_total"] / by[(p, "unguided")]["sec_total"]
            for p in proteins
            if (p, "sft") in by and (p, "unguided") in by
        ]
        if ratios:
            print(f"Mean SFT/unguided ratio:     {mean(ratios):.2f}x")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--proteins", nargs="+", default=["creilov", "pabp", "ube4b"])
    ap.add_argument(
        "--methods", nargs="+", default=["unguided", "guided", "sft"],
        choices=["unguided", "guided", "sft"],
    )
    ap.add_argument("--num_samples", type=int, default=100)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1, help="Untimed calls to absorb CUDA init.")
    ap.add_argument(
        "--out", type=str, default=str(BASE_DIR / "outputs" / "timing" / "fitness_timing.csv")
    )
    args = ap.parse_args()

    rows = benchmark(
        proteins=args.proteins,
        methods=args.methods,
        num_samples=args.num_samples,
        reps=args.reps,
        warmup=args.warmup,
    )

    _print_table(rows)

    out_path = args.out
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["protein", "method", "L", "num_samples", "sec_total", "ms_per_sample"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved timing CSV to {out_path}")


if __name__ == "__main__":
    main()
