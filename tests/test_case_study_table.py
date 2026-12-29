"""CPU-only unit tests verifying the 9-row training case-study data, accounting identities, and paired deltas."""
from __future__ import annotations

import unittest

from benchmarks.verify_case_study_table import (
    DEFAULT_SUMMARY_PATH,
    DEFAULT_TRIALS_PATH,
    compute_statistics,
    format_markdown_tables,
    load_trials,
    validate_invariants,
    verify_against_summary_json,
)


class TestCaseStudyTableVerification(unittest.TestCase):
    def test_nine_row_invariants_and_paired_recomputation(self) -> None:
        rows = load_trials(DEFAULT_TRIALS_PATH)
        self.assertEqual(len(rows), 9)
        by_key = validate_invariants(rows)
        stats = compute_statistics(by_key)
        verify_against_summary_json(stats, DEFAULT_SUMMARY_PATH)

        c_vs_a = stats["paired_contrasts"]["C_vs_A_primary"]
        # Explicitly check paired-median vs difference-of-arm-medians distinctions
        self.assertAlmostEqual(c_vs_a["total_200step_elapsed_sec"]["median_paired_abs_diff"], -2.0499, places=4)
        self.assertAlmostEqual(c_vs_a["total_200step_elapsed_sec"]["difference_of_arm_medians_abs"], -2.1062, places=4)
        self.assertAlmostEqual(c_vs_a["total_200step_elapsed_sec"]["median_paired_pct_diff"], -6.9631, places=3)

        self.assertAlmostEqual(c_vs_a["startup_compile_overhead_sec"]["median_paired_abs_diff"], -1.8327, places=4)
        self.assertAlmostEqual(c_vs_a["startup_compile_overhead_sec"]["difference_of_arm_medians_abs"], -1.8670, places=4)

        self.assertAlmostEqual(c_vs_a["cold_warmup_sec"]["median_paired_abs_diff"], -1.8435, places=4)
        self.assertAlmostEqual(c_vs_a["cold_warmup_sec"]["difference_of_arm_medians_abs"], -1.8768, places=4)

        self.assertAlmostEqual(c_vs_a["mean_warm_step_ms"]["median_paired_abs_diff"], -1.0923, places=4)
        self.assertAlmostEqual(c_vs_a["mean_warm_step_ms"]["difference_of_arm_medians_abs"], -1.1036, places=4)

        self.assertAlmostEqual(c_vs_a["warm_tokens_per_sec"]["median_paired_abs_diff"], 5476.49, places=2)
        self.assertAlmostEqual(c_vs_a["warm_tokens_per_sec"]["difference_of_arm_medians_abs"], 5525.14, places=2)
        self.assertAlmostEqual(c_vs_a["warm_tokens_per_sec"]["median_paired_pct_diff"], 3.1662, places=3)

        c_vs_b = stats["paired_contrasts"]["C_vs_B_joint_revision"]
        self.assertAlmostEqual(c_vs_b["warm_tokens_per_sec"]["median_paired_pct_diff"], 4.5220, places=3)
        self.assertAlmostEqual(c_vs_b["total_200step_elapsed_sec"]["median_paired_abs_diff"], 8.4828, places=4)
        self.assertAlmostEqual(c_vs_b["total_200step_elapsed_sec"]["difference_of_arm_medians_abs"], 8.3743, places=4)
        self.assertAlmostEqual(c_vs_b["peak_mem_total_mib"]["median_paired_abs_diff"], -68.0, places=2)

        md = format_markdown_tables(by_key, stats)
        self.assertIn("-2.0499 s", md)
        self.assertIn("-2.1062 s", md)


if __name__ == "__main__":
    unittest.main()
