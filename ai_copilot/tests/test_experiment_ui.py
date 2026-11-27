"""Exercise the actual Streamlit experiment branch with offline evidence."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import experiment_agent as agent

APP = Path(__file__).resolve().parents[1] / "app.py"


class ExperimentPageTests(unittest.TestCase):
    def experiment_page(self):
        # Cold imports include sentence-transformers through the RAG module.
        page = AppTest.from_file(str(APP), default_timeout=120).run()
        self.assertEqual(len(page.exception), 0)
        page.sidebar.radio[0].set_value("Experiment Analyst").run()
        page.text_area[0].set_value("Was revenue lift significant?").run()
        return page

    def test_data_error_is_displayed_without_api_call(self):
        with patch.object(agent, "build_experiment_context",
                          side_effect=agent.ExperimentDataError("test missing export")), \
                patch.object(agent, "call_llm") as llm:
            page = self.experiment_page()
            page.button[0].click().run()
            self.assertEqual(len(page.exception), 0)
            self.assertEqual(len(page.error), 1)
            self.assertIn("test missing export", page.error[0].value)
            llm.assert_not_called()



    def test_valid_exports_render_mocked_answer(self):
        with patch.object(agent, "call_llm", return_value="Verified offline interpretation") as llm:
            page = self.experiment_page()
            page.button[0].click().run()
            self.assertEqual(len(page.exception), 0)
            self.assertEqual(len(page.error), 0)
            self.assertTrue(any("Verified offline interpretation" in item.value for item in page.markdown))
            llm.assert_called_once()

    def test_rag_api_error_is_displayed(self):
        with patch(
            "src.rag_agent.retrieve_relevant_chunks",
            return_value=[],
        ), patch(
            "src.rag_agent.call_llm",
            side_effect=RuntimeError("simulated API failure"),
        ):
            page = AppTest.from_file(
                str(APP), default_timeout=120
            ).run()

            page.sidebar.radio[0].set_value(
                "Metric & Methodology Q&A"
            ).run()
            page.text_area[0].set_value(
                "How was the email campaign experiment evaluated?"
            ).run()

            button = next(
                b for b in page.button
                if b.label == "Answer Documentation Question"
            )
            button.click().run()

            self.assertEqual(len(page.exception), 0)
            self.assertEqual(len(page.error), 1)
            self.assertIn("Unable to complete", page.error[0].value)

    def test_executive_summary_api_error_is_displayed(self):
        with patch(
            "src.summary_agent.generate_executive_summary",
            side_effect=RuntimeError("simulated API failure"),
        ):
            page = AppTest.from_file(
                str(APP), default_timeout=120
            ).run()

            page.sidebar.radio[0].set_value(
                "Executive Summary"
            ).run()

            button = next(
                b for b in page.button
                if b.label == "Generate Executive Summary"
            )
            button.click().run()

            self.assertEqual(len(page.exception), 0)
            self.assertEqual(len(page.error), 1)
            self.assertIn("Unable to complete", page.error[0].value)

    def test_metric_api_error_is_displayed(self):
        with patch(
                "src.metric_agent.answer_metric_question",
                side_effect=RuntimeError("simulated API failure"),
        ):
            page = AppTest.from_file(
                str(APP), default_timeout=120
            ).run()

            page.sidebar.radio[0].set_value(
                "Ask Your Metrics"
            ).run()
            page.text_area[0].set_value(
                "What are the overall KPIs?"
            ).run()

            button = next(
                b for b in page.button
                if b.label == "Ask Metric Question"
            )
            button.click().run()

            self.assertEqual(len(page.exception), 0)
            self.assertEqual(len(page.error), 1)
            self.assertIn("Unable to complete", page.error[0].value)

    def test_traffic_source_analysis_renders_in_ui(self):
        import pandas as pd

        result_df = pd.DataFrame({
            "traffic_source": ["google", "direct"],
            "sessions": [300, 150],
            "transactions": [30, 15],
            "revenue": [3000.0, 1200.0],
            "conversion_rate": [0.1, 0.1],
        })

        question = "Which traffic source generated the most revenue?"

        with patch(
            "src.metric_agent.answer_metric_question",
            return_value=(
                "Google generated the highest revenue.",
                result_df,
                "data/tableau_exports/tableau_kpi_daily.csv",
                "traffic_source_performance",
            ),
        ) as mock_agent:

            page = AppTest.from_file(
                str(APP), default_timeout=120
            ).run()

            page.sidebar.radio[0].set_value(
                "Ask Your Metrics"
            ).run()

            page.text_area[0].set_value(question).run()

            button = next(
                b for b in page.button
                if b.label == "Ask Metric Question"
            )
            button.click().run()

            self.assertEqual(len(page.exception), 0)
            self.assertEqual(len(page.error), 0)

            self.assertTrue(
                any(
                    "Google generated the highest revenue."
                    in item.value
                    for item in page.markdown
                )
            )

            mock_agent.assert_called_once()

if __name__ == "__main__":
    unittest.main()
