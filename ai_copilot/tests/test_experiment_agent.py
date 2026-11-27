"""Offline contract tests. No API keys or network requests are required."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import experiment_agent as agent


PROJECT = Path(__file__).resolve().parents[2]


class ExperimentEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "outputs").mkdir()
        prompt_dir = self.root / "ai_copilot/prompts"
        prompt_dir.mkdir(parents=True)
        shutil.copy2(PROJECT / "ai_copilot/prompts/experiment_analyst_prompt.txt", prompt_dir)
        for filename in agent.TABLE_SPECS:
            shutil.copy2(PROJECT / "outputs" / filename, self.root / "outputs" / filename)
        self.base_patch = patch.object(agent, "BASE_DIR", self.root)
        self.base_patch.start()
        self.addCleanup(self.base_patch.stop)
        self.llm = patch.object(agent, "call_llm", return_value="mock interpretation").start()
        self.addCleanup(patch.stopall)

    def change(self, filename, column, value):
        path = self.root / "outputs" / filename
        df = pd.read_csv(path)
        # String input must be assignable even when the original column is numeric.
        df[column] = df[column].astype(object)
        df.loc[0, column] = value
        df.to_csv(path, index=False)

    def assert_blocked(self):
        with self.assertRaises(agent.ExperimentDataError):
            agent.answer_experiment_question("Which treatment performed best?")
        self.llm.assert_not_called()

    def test_real_exports_pass_without_api(self):
        context = agent.build_experiment_context()
        for filename in agent.TABLE_SPECS:
            self.assertIn(filename, context)
        self.llm.assert_not_called()

    def test_prompt_declares_units_and_preserves_small_p_values(self):
        agent.answer_experiment_question(" Explain Mens E-Mail ", user_api_key="test-placeholder")
        self.llm.assert_called_once()
        args = self.llm.call_args.kwargs
        prompt = args["user_prompt"]
        self.assertIn("1.25 means 1.25%", prompt)
        self.assertIn("0.0125 means 1.25%", prompt)
        self.assertIn("percentage points", prompt)
        self.assertIn("+118.8%", prompt)
        self.assertIn("1.523223501e-13", prompt)
        self.assertIn("unadjusted", prompt)
        self.assertIn("Mens E-Mail vs No E-Mail", prompt)
        self.assertEqual(args["user_api_key"], "test-placeholder")
        self.assertEqual(args["temperature"], 0.2)
        self.assertEqual(args["max_output_tokens"], 1000)

    def test_prompt_distinguishes_raw_and_holm_adjusted_p_values(self):
        prompt_path = (
            PROJECT
            / "ai_copilot/prompts/experiment_analyst_prompt.txt"
        )
        prompt = prompt_path.read_text(encoding="utf-8").lower()

        self.assertIn("holm", prompt)
        self.assertIn("conversion_p_value_holm", prompt)
        self.assertIn("conversion_p_value", prompt)
        self.assertIn("multiple comparisons", prompt)

    def test_preview_needs_no_tabulate(self):
        with patch.object(pd.DataFrame, "to_markdown", side_effect=AssertionError("tabulate called")):
            self.assertIn("```csv", agent.build_experiment_context())

    def test_missing_file_blocks_api(self):
        (self.root / "outputs/experiment_group_summary.csv").unlink()
        self.assert_blocked()

    def test_empty_file_blocks_api(self):
        (self.root / "outputs/experiment_group_summary.csv").write_text("")
        self.assert_blocked()

    def test_header_only_table_blocks_api(self):
        path = self.root / "outputs/experiment_group_summary.csv"
        pd.read_csv(path).iloc[:0].to_csv(path, index=False)
        self.assert_blocked()

    def test_malformed_csv_blocks_api(self):
        (self.root / "outputs/experiment_group_summary.csv").write_text('segment,users\n"unterminated')
        self.assert_blocked()

    def test_missing_column_blocks_api(self):
        path = self.root / "outputs/experiment_lift_results.csv"
        pd.read_csv(path).drop(columns=["conversion_p_value"]).to_csv(path, index=False)
        self.assert_blocked()

    def test_invalid_numeric_values_block_api(self):
        for value in ("not-a-number", float("nan"), float("inf"), -0.1, 1.1):
            with self.subTest(value=value):
                self.change("experiment_lift_results.csv", "conversion_p_value", value)
                self.assert_blocked()

    def test_swapped_rate_units_block_api(self):
        self.change("experiment_lift_results.csv", "treatment_conversion_rate", 1.2531093068)
        self.assert_blocked()

    def test_summary_rate_must_match_counts(self):
        self.change("experiment_group_summary.csv", "conversion_rate", 0.012531093068)
        self.assert_blocked()

    def test_invalid_counts_block_api(self):
        for column, value in (("treatment_users", 0), ("treatment_users", 5.5),
                              ("treatment_buyers", -1), ("treatment_buyers", 999999)):
            with self.subTest(column=column, value=value):
                original = (PROJECT / "outputs/experiment_lift_results.csv")
                shutil.copy2(original, self.root / "outputs")
                self.change("experiment_lift_results.csv", column, value)
                self.assert_blocked()

    def test_inconsistent_lifts_block_api(self):
        for column in ("absolute_conversion_lift", "revenue_per_user_lift"):
            with self.subTest(column=column):
                self.change("experiment_lift_results.csv", column, 123)
                self.assert_blocked()

    def test_reversed_ci_blocks_api(self):
        self.change("experiment_revenue_bootstrap_ci.csv", "ci_lower", 999)
        self.assert_blocked()

    def test_mismatched_ci_comparisons_block_api(self):
        self.change("experiment_revenue_bootstrap_ci.csv", "comparison", "Unknown campaign")
        self.assert_blocked()

    def test_blank_keys_block_api(self):
        self.change("experiment_segment_lift.csv", "segment_value", "   ")
        self.assert_blocked()

    def test_duplicate_keys_block_api(self):
        path = self.root / "outputs/experiment_lift_results.csv"
        df = pd.read_csv(path)
        pd.concat([df, df.iloc[:1]], ignore_index=True).to_csv(path, index=False)
        self.assert_blocked()

    def test_truncation_and_selection_bias_are_explicit(self):
        context = agent.build_experiment_context()
        rows = len(pd.read_csv(self.root / "outputs/experiment_segment_lift.csv"))
        self.assertGreater(rows, 20)
        self.assertIn(f"Showing 20 of {rows} rows", context)
        self.assertIn("selection favors high observed lifts", context)
        df = pd.DataFrame({"value": [1, 2, 3]})
        self.assertNotIn("\n3\n", agent.dataframe_preview(df, max_rows=2))

    def test_empty_question_blocks_api(self):
        with self.assertRaises(ValueError):
            agent.answer_experiment_question("   ")
        self.llm.assert_not_called()

    def test_api_errors_are_not_disguised_as_answers(self):
        self.llm.side_effect = RuntimeError("simulated API failure")
        with self.assertRaisesRegex(RuntimeError, "simulated API failure"):
            agent.answer_experiment_question("Explain the revenue lift")


    def test_relative_lift_must_match_conversion_rates(self):
        self.change(
            "experiment_lift_results.csv",
            "relative_conversion_lift",
            123,
        )
        self.assert_blocked()

    def test_missing_relative_lift_column_blocks_api(self):
        path = self.root / "outputs/experiment_lift_results.csv"
        df = pd.read_csv(path)
        df = df.drop(columns=["relative_conversion_lift"])
        df.to_csv(path, index=False)

        self.assert_blocked()

    def test_missing_holm_column_blocks_api(self):
        path = self.root / "outputs/experiment_segment_lift.csv"
        df = pd.read_csv(path)
        df = df.drop(columns=["conversion_p_value_holm"])
        df.to_csv(path, index=False)

        self.assert_blocked()

    def test_invalid_holm_p_value_blocks_api(self):
        self.change(
            "experiment_segment_lift.csv",
            "conversion_p_value_holm",
            1.1,
        )
        self.assert_blocked()

    def test_inconsistent_holm_significance_flag_blocks_api(self):
        path = self.root / "outputs/experiment_segment_lift.csv"
        df = pd.read_csv(path)

        original_p = df.loc[0, "conversion_p_value_holm"]
        df.loc[0, "is_significant_holm_05"] = not (original_p < 0.05)
        df.to_csv(path, index=False)

        self.assert_blocked()

if __name__ == "__main__":
    unittest.main()
