"""Timing benchmark: unguided vs guided wall-clock for one sampler.

Guided is measured on the optimized deployment basis (TF32 + compiled predictor +
bf16 autocast, compile cost excluded via warmup); the unguided baseline is the
plain sampler (no predictor, no autocast) — i.e. exactly how each is run for the
figure. The guided/unguided ratio is the over-generation budget for the
wall-clock-matched filtered baselines in figures/make_figures.py: a filtered
baseline draws as many samples as guidance produces in the same wall-clock, then
keeps the top num_samples by the oracle. So filter_budget = round(ratio * num_samples).

  * FM : guided is sampled per Euler step (dt=1/L).
  * AR : guided reuses the TAG gradient every --tag_cache_steps decoded positions.

Usage:
    python pdg/pmpnn_stability/experiment/benchmark.py --base_sampler ar \
        [--clusters 105 146 ...] [--num_samples 100] [--tag_cache_steps 4] [--reps 3]
"""
import argparse
import os
import time
import types
from statistics import mean

os.environ.setdefault("TQDM_DISABLE", "1")

import torch

from pdg.pmpnn_stability.utils import BASE_DIR
from pdg.pmpnn_stability.utils.generate_utils import (
    load_stability_model, get_cond_extra_inputs, get_rocklin_single_cluster_df,
)
import pdg.pmpnn_stability.experiment.generate as gen

PLOTTED_CLUSTERS = ["105", "146", "89", "102", "191", "107", "9", "94"]


def _args(base_sampler, guided, dt, tag_cache_steps, x1_temp, guide_temp, N):
    return types.SimpleNamespace(
        base_sampler=base_sampler, guided=guided, x1_temp=x1_temp, guide_temp=guide_temp,
        stochasticity=0.0, dt=dt, num_samples=N, batch_size=N, use_tag=True,
        compile_predictor=guided, tag_cache_steps=tag_cache_steps, verbose=False,
    )


def _timeit(fn, reps, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_sampler", choices=["fm", "ar"], default="fm",
                    help="Which sampler to time (unguided vs guided).")
    ap.add_argument("--clusters", nargs="+", default=PLOTTED_CLUSTERS)
    ap.add_argument("--num_samples", type=int, default=100)
    ap.add_argument("--tag_cache_steps", type=int, default=4,
                    help="AR only: reuse the TAG gradient for N decoded positions.")
    ap.add_argument("--x1_temp", type=float, default=0.1)
    ap.add_argument("--guide_temp", type=float, default=0.01)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2, help="Absorbs the one-time compile.")
    args = ap.parse_args()
    N, S = args.num_samples, args.tag_cache_steps
    is_ar = args.base_sampler == "ar"

    # Optimized deployment basis: TF32 (global) + compiled predictor + bf16 autocast.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pmpnn = gen.load_pmpnn(dev, model_name="v_48_020")

    tcs = f" tag_cache_steps={S}" if is_ar else ""
    print(f"\nOptimized timing (TF32+bf16+compiled predictor), "
          f"sampler={args.base_sampler}{tcs}, N={N}\n")
    print(f"{'cluster':<8}{'L':>4}{'unguided':>11}{'guided':>11}{'ratio':>8}")
    print("-" * 42)

    rows = []
    for c in args.clusters:
        cond = get_cond_extra_inputs(get_rocklin_single_cluster_df(c), batch_size=N, device=dev)
        L = cond["X"].shape[1]
        dt = None if is_ar else 1.0 / L
        noisy = load_stability_model(
            BASE_DIR / "pretrained_weights" / f"noisy_classifier_{c}_iter_1.pt",
            vocab_size=21, one_hot_encode_input=True, device=dev)

        def run(guided):
            a = _args(args.base_sampler, guided, dt, S, args.x1_temp, args.guide_temp, N)
            nc = noisy if guided else None
            if guided:  # optimized basis applies bf16 autocast
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return gen.run_sampling(pmpnn, a, cond, noisy_classifier=nc)
            return gen.run_sampling(pmpnn, a, cond, noisy_classifier=nc)

        t_u = _timeit(lambda: run(False), args.reps, args.warmup)
        t_g = _timeit(lambda: run(True), args.reps, args.warmup)
        torch._dynamo.reset()  # next cluster's L recompiles fresh

        rows.append((c, L, t_u, t_g))
        print(f"{c:<8}{L:>4}{t_u:>11.3f}{t_g:>11.3f}{t_g / t_u:>7.1f}x")

    ratio = mean(r[3] / r[2] for r in rows)
    print("-" * 42)
    print(f"\nMean guided/unguided ratio: {ratio:.1f}x")
    print(f"  -> {args.base_sampler.upper()} filter_budget = {round(ratio * N)} "
          f"(set in figures/make_figures.py _make_set_methods_config)")


if __name__ == "__main__":
    main()
