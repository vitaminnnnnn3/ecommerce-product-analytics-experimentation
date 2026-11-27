"""Offline tests for the LLM client. No real API calls are made."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import llm_client


class LLMClientTests(unittest.TestCase):
    def test_user_key_has_priority(self):
        result = llm_client.get_api_key("user-test-key")
        self.assertEqual(result, "user-test-key")

    def test_missing_key_raises_clear_error(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY not found"):
                llm_client.get_api_key()

    def test_call_llm_sends_expected_request(self):
        fake_client = MagicMock()
        fake_client.responses.create.return_value.output_text = "Mock answer"

        with patch.object(
            llm_client,
            "get_openai_client",
            return_value=fake_client,
        ):
            result = llm_client.call_llm(
                system_prompt="System instructions",
                user_prompt="Test question",
                model="gpt-4.1-mini",
                temperature=0.2,
                max_output_tokens=123,
                user_api_key="user-test-key",
            )

        self.assertEqual(result, "Mock answer")
        fake_client.responses.create.assert_called_once_with(
            model="gpt-4.1-mini",
            input=[
                {"role": "system", "content": "System instructions"},
                {"role": "user", "content": "Test question"},
            ],
            temperature=0.2,
            max_output_tokens=123,
        )

    def test_api_errors_propagate(self):
        fake_client = MagicMock()
        fake_client.responses.create.side_effect = RuntimeError(
            "simulated API failure"
        )

        with patch.object(
            llm_client,
            "get_openai_client",
            return_value=fake_client,
        ):
            with self.assertRaisesRegex(RuntimeError, "simulated API failure"):
                llm_client.call_llm(
                    system_prompt="System instructions",
                    user_prompt="Test question",
                )


if __name__ == "__main__":
    unittest.main()
