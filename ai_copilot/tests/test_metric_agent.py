"""Offline tests for the metric analytics agent."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import metric_agent


class MetricAgentTests(unittest.TestCase):

    def test_experiment_question_loads_experiment_results(self):
        intent, result_df, source = metric_agent.get_metric_result(
            "Which email experiment treatment performed best?"
        )

        self.assertEqual(intent, "experiment_performance")
        self.assertEqual(
            source,
            "outputs/experiment_lift_results.csv",
        )
        self.assertFalse(result_df.empty)
        self.assertIn("conversion_p_value", result_df.columns)
        self.assertIn("relative_conversion_lift", result_df.columns)

    def test_overall_kpi_question_returns_mocked_answer(self):
        with patch.object(
            metric_agent,
            "call_llm",
            return_value="Mock KPI answer",
        ) as mock_llm:
            answer, result_df, source, intent = (
                metric_agent.answer_metric_question(
                    "What are the overall KPIs?"
                )
            )

        self.assertEqual(answer, "Mock KPI answer")
        self.assertEqual(intent, "overall_kpis")
        self.assertFalse(result_df.empty)
        self.assertIn(
            "tableau_executive_scorecard.csv",
            source,
        )
        mock_llm.assert_called_once()

    def test_category_question_is_classified_correctly(self):
        intent = metric_agent.classify_metric_question(
            "Which product category generated the most revenue?"
        )
        self.assertEqual(intent, "top_categories")

    def test_segment_revenue_question_is_classified_correctly(self):
        intent = metric_agent.classify_metric_question(
            "Which customer segment has the highest revenue per user?"
        )
        self.assertEqual(intent, "segment_revenue")

    def test_segment_revenue_with_revenue_keyword(self):
        intent = metric_agent.classify_metric_question(
            "Show revenue by customer segment"
        )
        self.assertEqual(intent, "segment_revenue")

    def test_category_revenue_question(self):
        intent = metric_agent.classify_metric_question(
            "Compare revenue across product categories"
        )
        self.assertEqual(intent, "top_categories")

    def test_campaign_revenue_lift_question(self):
        intent = metric_agent.classify_metric_question(
            "What was the revenue lift from the campaign?"
        )
        self.assertEqual(intent, "experiment_performance")

    def test_category_results_are_sorted_by_revenue(self):
        import pandas as pd

        test_data = pd.DataFrame({
            "category": [f"Category {i}" for i in range(12)],
            "total_revenue": list(range(12)),
        })

        with patch.object(
            metric_agent,
            "safe_read_csv",
            return_value=test_data,
        ):
            intent, result_df, source = metric_agent.get_metric_result(
                "Which product category generated the most revenue?"
            )

        self.assertEqual(intent, "top_categories")
        self.assertEqual(len(result_df), 10)
        self.assertEqual(
            result_df["total_revenue"].tolist(),
            list(range(11, 1, -1)),
        )

    def test_segment_results_are_sorted_by_revenue_per_user(self):
        import pandas as pd

        test_data = pd.DataFrame({
            "segment": [f"Segment {i}" for i in range(12)],
            "revenue_per_user": list(range(12)),
        })

        with patch.object(
            metric_agent,
            "safe_read_csv",
            return_value=test_data,
        ):
            intent, result_df, source = metric_agent.get_metric_result(
                "Which customer segment has the highest revenue per user?"
            )

        self.assertEqual(intent, "segment_revenue")
        self.assertEqual(len(result_df), 10)
        self.assertEqual(
            result_df["revenue_per_user"].tolist(),
            list(range(11, 1, -1)),
        )

    def test_category_missing_revenue_column_is_rejected(self):
        import pandas as pd

        test_data = pd.DataFrame({
            "category": ["A", "B", "C"],
            "orders": [100, 200, 300],
        })

        with patch.object(
            metric_agent,
            "safe_read_csv",
            return_value=test_data,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "revenue",
            ):
                metric_agent.get_metric_result(
                    "Which product category generated the most revenue?"
                )

    def test_segment_missing_revenue_per_user_column_is_rejected(self):
        import pandas as pd

        test_data = pd.DataFrame({
            "segment": ["A", "B", "C"],
            "users": [100, 200, 300],
        })

        with patch.object(
            metric_agent,
            "safe_read_csv",
            return_value=test_data,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "revenue_per_user",
            ):
                metric_agent.get_metric_result(
                    "Which customer segment has the highest revenue per user?"
                )


    def test_traffic_source_question_is_classified_correctly(self):
        intent = metric_agent.classify_metric_question(
            "Which traffic source generated the most revenue?"
        )
        self.assertEqual(intent, "traffic_source_performance")

    def test_traffic_source_results_are_aggregated_correctly(self):
        import pandas as pd

        test_data = pd.DataFrame({
            "traffic_source": ["google", "google", "(direct)"],
            "sessions": [100, 200, 150],
            "transactions": [10, 20, 15],
            "revenue": [1000.0, 2000.0, 1200.0],
        })

        with patch.object(
            metric_agent,
            "safe_read_csv",
            return_value=test_data,
        ):
            intent, result_df, source = metric_agent.get_metric_result(
                "Which traffic source generated the most revenue?"
            )

        self.assertEqual(intent, "traffic_source_performance")
        self.assertEqual(
            source,
            "data/tableau_exports/tableau_kpi_daily.csv",
        )
        self.assertEqual(len(result_df), 2)

        google = result_df.loc[
            result_df["traffic_source"] == "google"
        ].iloc[0]

        self.assertEqual(google["sessions"], 300)
        self.assertEqual(google["transactions"], 30)
        self.assertAlmostEqual(google["revenue"], 3000.0)
        self.assertAlmostEqual(google["conversion_rate"], 0.1)

        self.assertEqual(
            result_df.iloc[0]["traffic_source"],
            "google",
        )

    def test_traffic_source_missing_required_column_is_rejected(self):
        import pandas as pd

        test_data = pd.DataFrame({
            "sessions": [100],
            "transactions": [10],
            "revenue": [1000.0],
        })

        with patch.object(
            metric_agent,
            "safe_read_csv",
            return_value=test_data,
        ):
            with self.assertRaisesRegex(ValueError, "traffic_source"):
                metric_agent.get_metric_result(
                    "Which traffic source generated the most revenue?"
                )

    def test_traffic_source_missing_revenue_column_is_rejected(self):
        import pandas as pd

        test_data = pd.DataFrame({
            "traffic_source": ["google"],
            "sessions": [100],
            "transactions": [10],
        })

        with patch.object(
            metric_agent,
            "safe_read_csv",
            return_value=test_data,
        ):
            with self.assertRaisesRegex(ValueError, "revenue"):
                metric_agent.get_metric_result(
                    "Which traffic source generated the most revenue?"
                )

    def test_traffic_source_zero_sessions_are_rejected(self):
        import pandas as pd

        test_data = pd.DataFrame({
            "traffic_source": ["google"],
            "sessions": [0],
            "transactions": [0],
            "revenue": [0.0],
        })

        with patch.object(
            metric_agent,
            "safe_read_csv",
            return_value=test_data,
        ):
            with self.assertRaisesRegex(ValueError, "sessions"):
                metric_agent.get_metric_result(
                    "Which traffic source generated the most revenue?"
                )

    def test_traffic_source_prompt_guidance_is_used(self):
        import pandas as pd

        test_data = pd.DataFrame({
            "traffic_source": ["google", "direct"],
            "sessions": [300, 150],
            "transactions": [30, 15],
            "revenue": [3000.0, 1200.0],
            "conversion_rate": [0.1, 0.1],
        })

        with patch.object(
            metric_agent,
            "get_metric_result",
            return_value=(
                "traffic_source_performance",
                test_data,
                "data/tableau_exports/tableau_kpi_daily.csv",
            ),
        ), patch.object(
            metric_agent,
            "call_llm",
            return_value="Mock traffic source analysis",
        ) as mock_llm:

            metric_agent.answer_metric_question(
                "Which traffic source generated the most revenue?"
            )

        system_prompt = mock_llm.call_args.kwargs["system_prompt"]
        user_prompt = mock_llm.call_args.kwargs["user_prompt"]

        self.assertIn("Traffic Source Analysis", system_prompt)
        self.assertIn("revenue", system_prompt.lower())
        self.assertIn("conversion rate", system_prompt.lower())
        self.assertIn("traffic_source_performance", user_prompt)

if __name__ == "__main__":
    unittest.main()