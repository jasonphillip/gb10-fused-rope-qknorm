#!/usr/bin/env python3
"""CPU-only validator and table builder for the 9-trial GB10 training case study.

Reads `results/gb10_sm121_training_trials.jsonl` (standard library only; no GPU or PyTorch required),
verifies every trial's timing/token/BPB accounting identities, recomputes both paired across-seed
changes (`median_seed(X_s - Y_s)`) and differences between marginal arm medians
(`median_seed(X_s) - median_seed(Y_s)`), cross-checks `results/gb10_sm121_training_summary.json`,
and prints the Markdown tables used in `CASE_STUDY.md` and `README.md`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRIALS_PATH = REPO_ROOT / "results" / "gb10_sm121_training_trials.jsonl"
DEFAULT_SUMMARY_PATH = REPO_ROOT / "results" / "gb10_sm121_training_summary.json"

ARMS = (
    "A_compiled_pytorch",
    "B_k1_original_disable",
    "C_k1_verified_triton_op",
)

EXPECTED_SCHEDULE = {
    1: (101, ["A_compiled_pytorch", "B_k1_original_disable", "C_k1_verified_triton_op"]),
    2: (102, ["B_k1_original_disable", "C_k1_verified_triton_op", "A_compiled_pytorch"]),
    3: (103, ["C_k1_verified_triton_op", "A_compiled_pytorch", "B_k1_original_disable"]),
}

VAL_PRED_TOKENS = 131072
VAL_UTF8_BYTES = 393465

CONTRASTS = (
    ("C_vs_A_primary", "C_k1_verified_triton_op", "A_compiled_pytorch"),
    ("B_vs_A_old_integration", "B_k1_original_disable", "A_compiled_pytorch"),
    ("C_vs_B_joint_revision", "C_k1_verified_triton_op", "B_k1_original_disable"),
)

SUMMARY_METRICS = (
    "warm_tokens_per_sec",
    "effective_total_tokens_per_sec",
    "mean_warm_step_ms",
    "p50_warm_step_ms",
    "p95_warm_step_ms",
    "steady_wall_sec",
    "setup_before_step0_sec",
    "step0_ms",
    "step1_ms",
    "cold_warmup_sec",
    "startup_compile_overhead_sec",
    "total_200step_elapsed_sec",
    "full_trial_incl_setup_sec",
    "eval_wall_sec",
    "peak_mem_total_mib",
    "init_loss",
    "final_loss",
    "tail10_mean_loss",
    "val_nll_nats",
    "val_bpb",
)


def load_trials(path: Path = DEFAULT_TRIALS_PATH) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != 9:
        raise ValueError(f"Expected 9 trial rows in {path}, found {len(rows)}")
    return rows


def validate_invariants(rows: list[dict[str, Any]]) -> dict[tuple[int, str], dict[str, Any]]:
    by_key: dict[tuple[int, str], dict[str, Any]] = {}
    slots_per_arm: dict[str, set[int]] = {a: set() for a in ARMS}

    for r in rows:
        rep = int(r["rep"])
        arm = str(r["arm"])
        seed = int(r["seed"])
        slot = int(r["order_slot"])
        if rep not in EXPECTED_SCHEDULE:
            raise ValueError(f"Unexpected rep={rep}")
        exp_seed, exp_order = EXPECTED_SCHEDULE[rep]
        if seed != exp_seed:
            raise ValueError(f"rep={rep} expected seed={exp_seed}, got {seed}")
        if exp_order[slot] != arm:
            raise ValueError(f"rep={rep} slot={slot} expected arm={exp_order[slot]}, got {arm}")
        if (rep, arm) in by_key:
            raise ValueError(f"Duplicate (rep={rep}, arm={arm}) row")
        by_key[(rep, arm)] = r
        slots_per_arm[arm].add(slot)

        # Fixed workload & budget invariants
        if r["param_count"] != 22551808:
            raise ValueError(f"Unexpected param_count={r['param_count']}")
        if (r["steps"], r["warmup_steps"], r["steady_steps"]) != (200, 10, 190):
            raise ValueError("Unexpected step counts")
        if (r["batch_size"], r["seq_len"], r["tokens_per_step"]) != (12, 512, 6144):
            raise ValueError("Unexpected batch/sequence dimensions")
        if (r["total_tokens"], r["warm_tokens"]) != (1228800, 1167360):
            raise ValueError("Unexpected token totals")
        if not r["all_finite"]:
            raise ValueError(f"Non-finite loss/validation in rep={rep}, arm={arm}")

        # Timing & accounting identities (4-decimal rounded fields -> <= 2e-4..1e-3 tolerances)
        sum_ws = r["cold_warmup_sec"] + r["steady_wall_sec"]
        if abs(r["total_200step_elapsed_sec"] - sum_ws) > 2e-4:
            raise ValueError(
                f"rep={rep} {arm}: total_200step_elapsed_sec ({r['total_200step_elapsed_sec']}) "
                f"!= cold_warmup_sec + steady_wall_sec ({sum_ws:.4f})"
            )

        sum_full = r["setup_before_step0_sec"] + r["total_200step_elapsed_sec"]
        if abs(r["full_trial_incl_setup_sec"] - sum_full) > 2e-4:
            raise ValueError(
                f"rep={rep} {arm}: full_trial_incl_setup_sec ({r['full_trial_incl_setup_sec']}) "
                f"!= setup_before_step0_sec + total_200step_elapsed_sec ({sum_full:.4f})"
            )

        est_compile_ovh = (
            r["setup_before_step0_sec"]
            + r["cold_warmup_sec"]
            - r["warmup_steps"] * (r["steady_wall_sec"] / r["steady_steps"])
        )
        if abs(r["startup_compile_overhead_sec"] - est_compile_ovh) > 3e-4:
            raise ValueError(
                f"rep={rep} {arm}: startup_compile_overhead_sec ({r['startup_compile_overhead_sec']}) "
                f"!= formula ({est_compile_ovh:.4f})"
            )

        est_warm_tps = r["warm_tokens"] / r["steady_wall_sec"]
        if abs(r["warm_tokens_per_sec"] - est_warm_tps) / est_warm_tps > 1e-4:
            raise ValueError(
                f"rep={rep} {arm}: warm_tokens_per_sec ({r['warm_tokens_per_sec']}) "
                f"inconsistent with warm_tokens / steady_wall_sec ({est_warm_tps:.2f})"
            )

        est_eff_tps = r["total_tokens"] / r["total_200step_elapsed_sec"]
        if abs(r["effective_total_tokens_per_sec"] - est_eff_tps) / est_eff_tps > 1e-4:
            raise ValueError(
                f"rep={rep} {arm}: effective_total_tokens_per_sec ({r['effective_total_tokens_per_sec']}) "
                f"inconsistent with total_tokens / total_200step_elapsed_sec ({est_eff_tps:.2f})"
            )

        sum_warm_steps_sec = (r["steady_steps"] * r["mean_warm_step_ms"]) / 1000.0
        if abs(r["steady_wall_sec"] - sum_warm_steps_sec) > 2e-3:
            raise ValueError(
                f"rep={rep} {arm}: steady_wall_sec ({r['steady_wall_sec']}) "
                f"diverges from 190 * mean_warm_step_ms ({sum_warm_steps_sec:.4f})"
            )

        if r["peak_mem_steady_mib"] != r["peak_mem_total_mib"]:
            raise ValueError(f"rep={rep} {arm}: peak_mem_steady_mib != peak_mem_total_mib")

        est_bpb = (r["val_nll_nats"] / math.log(2.0)) * (VAL_PRED_TOKENS / VAL_UTF8_BYTES)
        if abs(r["val_bpb"] - est_bpb) > 2e-6:
            raise ValueError(
                f"rep={rep} {arm}: val_bpb ({r['val_bpb']}) != nats_to_bpb ({est_bpb:.6f})"
            )

    for arm, slots in slots_per_arm.items():
        if slots != {0, 1, 2}:
            raise ValueError(f"Latin-square violation for {arm}: observed slots {sorted(slots)}")

    return by_key


def compute_statistics(by_key: dict[tuple[int, str], dict[str, Any]]) -> dict[str, Any]:
    arm_summaries: dict[str, dict[str, Any]] = {a: {} for a in ARMS}
    for arm in ARMS:
        for m in SUMMARY_METRICS:
            vals = [float(by_key[(rep, arm)][m]) for rep in (1, 2, 3)]
            arm_summaries[arm][m] = {
                "per_seed": {str(EXPECTED_SCHEDULE[rep][0]): round(vals[rep - 1], 6) for rep in (1, 2, 3)},
                "median": round(statistics.median(vals), 6),
                "min": round(min(vals), 6),
                "max": round(max(vals), 6),
                "spread": round(max(vals) - min(vals), 6),
            }

    paired_contrasts: dict[str, dict[str, Any]] = {}
    for cname, new_arm, base_arm in CONTRASTS:
        cdict: dict[str, Any] = {}
        for m in SUMMARY_METRICS:
            new_vals = [float(by_key[(rep, new_arm)][m]) for rep in (1, 2, 3)]
            base_vals = [float(by_key[(rep, base_arm)][m]) for rep in (1, 2, 3)]
            abs_diffs = [n - b for n, b in zip(new_vals, base_vals)]
            pct_diffs = [100.0 * (n - b) / b if b != 0.0 else 0.0 for n, b in zip(new_vals, base_vals)]
            med_new = statistics.median(new_vals)
            med_base = statistics.median(base_vals)
            diff_of_meds = med_new - med_base
            pct_of_meds = 100.0 * diff_of_meds / med_base if med_base != 0.0 else 0.0
            cdict[m] = {
                "paired_abs_per_seed": {
                    str(EXPECTED_SCHEDULE[rep][0]): round(abs_diffs[rep - 1], 6) for rep in (1, 2, 3)
                },
                "median_paired_abs_diff": round(statistics.median(abs_diffs), 6),
                "paired_abs_min": round(min(abs_diffs), 6),
                "paired_abs_max": round(max(abs_diffs), 6),
                "paired_abs_spread": round(max(abs_diffs) - min(abs_diffs), 6),
                "difference_of_arm_medians_abs": round(diff_of_meds, 6),
                "paired_pct_per_seed": {
                    str(EXPECTED_SCHEDULE[rep][0]): round(pct_diffs[rep - 1], 4) for rep in (1, 2, 3)
                },
                "median_paired_pct_diff": round(statistics.median(pct_diffs), 4),
                "paired_pct_min": round(min(pct_diffs), 4),
                "paired_pct_max": round(max(pct_diffs), 4),
                "paired_pct_spread": round(max(pct_diffs) - min(pct_diffs), 4),
                "difference_of_arm_medians_pct": round(pct_of_meds, 4),
            }
        paired_contrasts[cname] = cdict

    return {
        "arm_marginal_summaries": arm_summaries,
        "paired_contrasts": paired_contrasts,
    }


def verify_against_summary_json(
    computed: dict[str, Any],
    summary_path: Path = DEFAULT_SUMMARY_PATH,
) -> None:
    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    exp = saved["controlled_training_experiment"]
    saved_arms = exp["arm_marginal_summaries"]
    saved_pairs = exp["paired_contrasts"]

    for arm in ARMS:
        for m in SUMMARY_METRICS:
            got = computed["arm_marginal_summaries"][arm][m]
            want = saved_arms[arm][m]
            if got != want:
                raise ValueError(f"Summary mismatch for arm={arm}, metric={m}: got {got}, saved {want}")

    for cname, _, _ in CONTRASTS:
        for m in SUMMARY_METRICS:
            got = computed["paired_contrasts"][cname][m]
            want = saved_pairs[cname][m]
            if got != want:
                raise ValueError(f"Summary mismatch for contrast={cname}, metric={m}: got {got}, saved {want}")


def format_markdown_tables(
    by_key: dict[tuple[int, str], dict[str, Any]],
    stats: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("### Rebuilt 9-Trial Per-Seed Table")
    lines.append("")
    lines.append(
        "| Rep / Seed (Order) | Arm | Slot | Warm `tok/s` | Mean Warm Step (`p50`) | "
        "Cold Warmup `0..9` (Derived Compile Ovh) | Steady `10..199` | 200-Step Elapsed | Peak VRAM | Val NLL (nats) | Val BPB |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    short_order = {
        "A_compiled_pytorch": "A",
        "B_k1_original_disable": "B",
        "C_k1_verified_triton_op": "C",
    }
    for rep in (1, 2, 3):
        seed, order = EXPECTED_SCHEDULE[rep]
        ord_label = " -> ".join(short_order[a] for a in order)
        for idx, arm in enumerate(ARMS):
            r = by_key[(rep, arm)]
            prefix = f"Rep {rep} / `{seed}` (`{ord_label}`)" if idx == 0 else ""
            lines.append(
                f"| {prefix} | `{short_order[arm]}` (`{r['k1_mode']}`) | `{r['order_slot']}` | "
                f"`{r['warm_tokens_per_sec']:,.2f}` | `{r['mean_warm_step_ms']:.4f} ms` (`{r['p50_warm_step_ms']:.4f}`) | "
                f"`{r['cold_warmup_sec']:.4f} s` (`{r['startup_compile_overhead_sec']:.4f} s`) | "
                f"`{r['steady_wall_sec']:.4f} s` | `{r['total_200step_elapsed_sec']:.4f} s` | "
                f"`{r['peak_mem_total_mib']:,.2f} MiB` | `{r['val_nll_nats']:.6f}` | `{r['val_bpb']:.6f}` |"
            )

    lines.append("")
    lines.append("### Rebuilt Paired Across-Seed Deltas vs Difference of Marginal Arm Medians")
    lines.append("")
    lines.append(
        "| Contrast | Metric | Paired Per-Seed (`101, 102, 103`) | Median Paired Δ (Min to Max) | "
        "Diff of Arm Medians | Median Paired Δ% (Min to Max) |"
    )
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: |")
    key_display = [
        ("warm_tokens_per_sec", "Warm `tok/s`", "{:+.2f}", " tok/s"),
        ("mean_warm_step_ms", "Mean warm step", "{:+.4f}", " ms"),
        ("p50_warm_step_ms", "`p50` warm step", "{:+.4f}", " ms"),
        ("cold_warmup_sec", "Cold warmup (`steps 0..9`)", "{:+.4f}", " s"),
        ("startup_compile_overhead_sec", "Derived compile overhead", "{:+.4f}", " s"),
        ("steady_wall_sec", "Steady wall (`steps 10..199`)", "{:+.4f}", " s"),
        ("total_200step_elapsed_sec", "200-step total elapsed", "{:+.4f}", " s"),
        ("full_trial_incl_setup_sec", "Full trial incl. setup", "{:+.4f}", " s"),
        ("peak_mem_total_mib", "Peak VRAM", "{:+.2f}", " MiB"),
        ("val_nll_nats", "Held-out Val NLL", "{:+.6f}", " nats"),
        ("val_bpb", "Held-out Val BPB", "{:+.6f}", " BPB"),
    ]
    contrast_labels = {
        "C_vs_A_primary": "`C - A` (Primary)",
        "B_vs_A_old_integration": "`B - A` (Old Integration)",
        "C_vs_B_joint_revision": "`C - B` (Joint Revision)",
    }
    for cname, _, _ in CONTRASTS:
        for m, mlabel, fmt, unit in key_display:
            d = stats["paired_contrasts"][cname][m]
            per_s = ", ".join(fmt.format(d["paired_abs_per_seed"][s]) for s in ("101", "102", "103"))
            med_p = fmt.format(d["median_paired_abs_diff"]) + unit
            rng_p = f"{fmt.format(d['paired_abs_min'])} to {fmt.format(d['paired_abs_max'])}{unit}"
            diff_m = fmt.format(d["difference_of_arm_medians_abs"]) + unit
            pct_p = (
                f"`{d['median_paired_pct_diff']:+.3f}%` "
                f"(`{d['paired_pct_min']:+.3f}%` to `{d['paired_pct_max']:+.3f}%`)"
            )
            lines.append(
                f"| {contrast_labels[cname]} | {mlabel} | `{per_s}` | `{med_p}` (`{rng_p}`) | `{diff_m}` | {pct_p} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate and rebuild the 9-trial GB10 training tables on CPU.")
    ap.add_argument("--trials", type=Path, default=DEFAULT_TRIALS_PATH)
    ap.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    ap.add_argument("--no-check-summary", action="store_true", help="Skip cross-checking summary JSON.")
    ap.add_argument("--json", action="store_true", help="Print computed statistics as JSON instead of Markdown.")
    args = ap.parse_args(argv)

    rows = load_trials(args.trials)
    by_key = validate_invariants(rows)
    stats = compute_statistics(by_key)
    if not args.no_check_summary:
        verify_against_summary_json(stats, args.summary)

    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        print(format_markdown_tables(by_key, stats))
        c_vs_a_elapsed = stats["paired_contrasts"]["C_vs_A_primary"]["total_200step_elapsed_sec"]
        print(
            f"\nVerified 9/9 trial rows and paired calculations OK "
            f"(C - A 200-step elapsed: median paired = {c_vs_a_elapsed['median_paired_abs_diff']:+.4f} s "
            f"vs diff of arm medians = {c_vs_a_elapsed['difference_of_arm_medians_abs']:+.4f} s)."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
