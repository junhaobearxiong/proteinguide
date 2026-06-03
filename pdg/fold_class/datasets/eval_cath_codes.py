import argparse
import json
import os
import random
from pathlib import Path

from pdg.fold_class.utils.globals import base_dir, data_dir


# Currently selected CATH codes from notebook (A and T levels)
A_level_cath_codes = {
    "common": [
        "2.40",
        "3.40",
        "1.20",
        "1.10",
        "3.90",
        "3.30",
        "3.10",
        "3.20",
        "2.60",
    ],
    "regular": [
        "2.30",
        "1.25",
        "2.170",
        "4.10",
        "3.60",
        "2.20",
        "3.55",
        "3.50",
        "2.130",
        "2.10",
        "2.160",
        "2.70",
        "2.102",
    ],
    "rare": [
        "2.120",
        "3.15",
        "2.50",
        "2.80",
        "2.100",
        "1.50",
        "3.80",
        "1.40",
        "3.65",
        "2.115",
        "3.75",
        "3.100",
        "3.70",
        "2.110",
        "2.150",
        "2.140",
        "2.90",
    ],
}

T_level_cath_codes = {
    "common": [
        "3.40.190",
        "2.30.110",
        "3.40.50",
        "3.30.70",
        "3.10.20",
        "1.10.287",
        "2.60.40",
        "1.25.40",
        "3.10.129",
        "2.30.30",
    ],
    "regular": [
        "1.10.1510",
        "3.30.1060",
        "3.90.1030",
        "1.20.1440",
        "2.160.10",
        "3.40.225",
        "3.30.530",
        "3.30.429",
        "3.60.15",
        "3.10.310",
    ],
    "rare": [
        "3.100.10",
        "2.40.155",
        "3.30.2430",
        "3.40.605",
        "3.30.2370",
        "1.20.91",
        "3.90.1470",
        "3.20.130",
        "3.90.290",
        "3.20.190",
    ],
}


def _flatten_selected_codes(level_dict):
    codes = []
    for group in ["common", "regular", "rare"]:
        codes.extend(level_dict.get(group, []))
    return list(dict.fromkeys(codes))


def _load_json(path: Path):
    with open(path, "r") as f:
        return json.load(f)


def _print_report_table_grouped(
    level: str, group_to_codes: dict, per_class_metrics: dict, class_dist: dict
):
    print(f"\n=== Report for level {level} (grouped, sorted by test_acc desc) ===")
    header = f"{'group':<10} {'code':<15} {'train_count':>12} {'test_count':>12} {'test_acc':>10}"
    print(header)
    print("-" * len(header))
    for group in ["common", "regular", "rare"]:
        codes = group_to_codes.get(group, [])
        # Build rows with stats
        rows = []
        for code in codes:
            train_count = class_dist.get("train", {}).get(level, {}).get(code, 0)
            test_stats = per_class_metrics.get(level, {}).get(code, None)
            test_count = test_stats.get("total", 0) if test_stats else 0
            test_acc = test_stats.get("acc", None) if test_stats else None
            rows.append((code, train_count, test_count, test_acc))
        # Sort by test_acc descending, None last
        rows.sort(key=lambda r: (r[3] is None, -r[3] if r[3] is not None else 0.0))
        for code, train_count, test_count, test_acc in rows:
            acc_str = f"{test_acc:.3f}" if isinstance(test_acc, (int, float)) else "na"
            print(
                f"{group:<10} {code:<15} {train_count:>12d} {test_count:>12d} {acc_str:>10}"
            )


def _select_codes(
    level: str,
    per_class_metrics: dict,
    class_dist: dict,
    threshold: float,
    min_test_count: int,
    seed: int,
    preferred_codes=None,
):
    rng = random.Random(seed)

    train_counts = class_dist.get("train", {}).get(level, {})
    test_counts = class_dist.get("test", {}).get(level, {})
    per_class = per_class_metrics.get(level, {})
    preferred_set = set(preferred_codes or [])

    # Eligible = codes observed in per-class metrics (have test labels) and meet MIN accuracy threshold
    eligible = []
    for code, stats in per_class.items():
        total = stats.get("total", 0)
        acc = stats.get("acc", None)
        if total >= 1 and acc is not None and acc >= threshold:
            eligible.append(code)

    # Common: top-10 by train_count among eligible (meeting min accuracy)
    eligible_sorted = sorted(
        eligible, key=lambda c: train_counts.get(c, 0), reverse=True
    )
    common = eligible_sorted[:10]
    if len(common) < 10:
        print(
            f"[WARN] Level {level}: fewer than 10 eligible codes for 'common' at threshold {threshold}. Got {len(common)}"
        )

    # Random: among remaining eligible meeting min test count
    remaining = [
        c
        for c in eligible
        if c not in common and per_class.get(c, {}).get("total", 0) >= min_test_count
    ]
    # If preferred set provided (used for T-level), pick from preferred first
    if preferred_set:
        preferred_remaining = [c for c in remaining if c in preferred_set]
        other_remaining = [c for c in remaining if c not in preferred_set]
        rng.shuffle(preferred_remaining)
        rng.shuffle(other_remaining)
        combined = preferred_remaining + other_remaining
        random_codes = combined[:10]
    else:
        rng.shuffle(remaining)
        random_codes = remaining[:10]
    if len(random_codes) < 10:
        print(
            f"[WARN] Level {level}: fewer than 10 candidates for 'random' with threshold {threshold} and min_test_count {min_test_count}. Got {len(random_codes)}"
        )

    # Assemble stats for selected codes
    selected_stats = {}
    for code in set(common + random_codes):
        pstats = per_class.get(code, {"total": 0, "acc": None})
        selected_stats[code] = {
            "train_total": int(train_counts.get(code, 0)),
            "test_total": int(pstats.get("total", 0)),
            "test_acc": (
                float(pstats.get("acc", 0.0))
                if pstats.get("acc", None) is not None
                else None
            ),
        }

    return {
        "common": common,
        "random": random_codes,
        "stats": selected_stats,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate and select CATH codes based on accuracy and frequency"
    )
    parser.add_argument(
        "--per-class-json",
        type=str,
        default=str(base_dir / "figures" / "per_class_test_metrics.json"),
        help="Path to per-class test metrics JSON (from figures)",
    )
    parser.add_argument(
        "--class-dist-json",
        type=str,
        default=str(
            base_dir / "data" / "fold_classifier" / "class_distribution_stats.json"
        ),
        help="Path to class distribution stats JSON",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.7,
        help="Minimum required test accuracy for selection",
    )
    parser.add_argument(
        "--min-test-count",
        type=int,
        default=5,
        help="Minimum test count for random_low_acc selection",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument(
        "--output-json",
        type=str,
        default=str(base_dir / "data" / "fold_classifier" / "selected_cath_codes.json"),
        help="Where to save selected code sets (codes only)",
    )
    parser.add_argument(
        "--stats-json",
        type=str,
        default=str(
            base_dir / "data" / "fold_classifier" / "selected_cath_code_stats.json"
        ),
        help="Where to save per-code statistics for selected sets",
    )
    args = parser.parse_args()

    per_class_path = (
        Path(args["per_class_json"])
        if isinstance(args, dict)
        else Path(args.per_class_json)
    )
    class_dist_path = (
        Path(args["class_dist_json"])
        if isinstance(args, dict)
        else Path(args.class_dist_json)
    )
    output_path = (
        Path(args["output_json"]) if isinstance(args, dict) else Path(args.output_json)
    )
    stats_output_path = (
        Path(args["stats_json"]) if isinstance(args, dict) else Path(args.stats_json)
    )

    per_class_metrics = _load_json(per_class_path)
    class_dist = _load_json(class_dist_path)

    # Report for currently selected codes
    # Report grouped by original frequency groups, sorted by test_acc
    _print_report_table_grouped("A", A_level_cath_codes, per_class_metrics, class_dist)
    _print_report_table_grouped("T", T_level_cath_codes, per_class_metrics, class_dist)

    # Selections per updated rules
    sel_A = _select_codes(
        level="A",
        per_class_metrics=per_class_metrics,
        class_dist=class_dist,
        threshold=args.threshold,
        min_test_count=args.min_test_count,
        seed=args.seed,
        preferred_codes=None,
    )
    sel_T = _select_codes(
        level="T",
        per_class_metrics=per_class_metrics,
        class_dist=class_dist,
        threshold=args.threshold,
        min_test_count=args.min_test_count,
        seed=args.seed,
        preferred_codes=_flatten_selected_codes(T_level_cath_codes),
    )

    print("\n=== Selected CATH codes ===")
    print(f"A.common ({len(sel_A['common'])}): {sel_A['common']}")
    print(f"A.random ({len(sel_A['random'])}): {sel_A['random']}")
    print(f"T.common ({len(sel_T['common'])}): {sel_T['common']}")
    print(f"T.random ({len(sel_T['random'])}): {sel_T['random']}")

    # Mark whether selected codes were in prior sets
    prev_A = set(_flatten_selected_codes(A_level_cath_codes))
    prev_T = set(_flatten_selected_codes(T_level_cath_codes))
    for code, st in sel_A["stats"].items():
        st["previously_selected"] = code in prev_A
    for code, st in sel_T["stats"].items():
        st["previously_selected"] = code in prev_T

    # Also print stats for selected codes
    def _print_selected(level: str, sel: dict):
        print(f"\n--- {level} selected stats ---")
        header = f"{'code':<15} {'group':<14} {'train':>8} {'test':>8} {'acc':>8} {'prev':>6}"
        print(header)
        print("-" * len(header))
        group_map = {c: "common" for c in sel["common"]}
        group_map.update({c: "random" for c in sel.get("random", [])})
        items = list(sel["stats"].items())

        def sort_key(kv):
            code, st = kv
            grp = group_map.get(code, "z")
            acc = st.get("test_acc")
            acc_key = -acc if isinstance(acc, (int, float)) else float("inf")
            return (grp, acc_key)

        for code, st in sorted(items, key=sort_key):
            grp = group_map.get(code, "other")
            acc = st.get("test_acc")
            acc_str = f"{acc:.3f}" if isinstance(acc, (int, float)) else "na"
            print(
                f"{code:<15} {grp:<14} {st['train_total']:>8d} {st['test_total']:>8d} {acc_str:>8} {str(st['previously_selected']):>6}"
            )

    _print_selected("A", sel_A)
    _print_selected("T", sel_T)

    # Save selections (codes only) and stats to data/fold_classifier
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(
            {
                "A": {"common": sel_A["common"], "random": sel_A["random"]},
                "T": {"common": sel_T["common"], "random": sel_T["random"]},
            },
            f,
            indent=2,
        )
    with open(stats_output_path, "w") as f:
        json.dump({"A": sel_A["stats"], "T": sel_T["stats"]}, f, indent=2)
    print(f"Saved selected codes to {output_path}")
    print(f"Saved selected code stats to {stats_output_path}")


if __name__ == "__main__":
    main()
