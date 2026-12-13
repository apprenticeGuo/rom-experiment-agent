"""Qwen protocol tests that require no downloaded model or ML runtime."""

import copy
import json
import subprocess
import sys
import unittest

from rom_agent.local_client import CandidateTrie, normalize_messages, parse_tool_output


class LocalClientProtocolTests(unittest.TestCase):
    def test_candidate_grammar_branches_and_rejects_unlisted_calls(self):
        grammar = CandidateTrie([[1, 2, 3], [1, 2, 4]], prompt_length=2, eos_token_id=9)
        self.assertEqual(grammar(0, [7, 8]), [1])
        self.assertEqual(set(grammar(0, [7, 8, 1, 2])), {3, 4})
        self.assertEqual(grammar(0, [7, 8, 1, 2, 3]), [9])
        with self.assertRaisesRegex(ValueError, "outside"):
            grammar(0, [7, 8, 1, 5])

    def test_valid_tool_call_preserves_prose_and_removes_end_token(self):
        output = parse_tool_output(
            'Inspecting the data.\n<tool_call>\n'
            '{"name":"describe_data","arguments":{}}\n'
            '</tool_call><|im_end|>'
        )
        self.assertEqual(output["content"], "Inspecting the data.")
        call = output["tool_calls"][0]
        self.assertEqual(call["type"], "function")
        self.assertEqual(call["function"]["name"], "describe_data")
        self.assertEqual(json.loads(call["function"]["arguments"]), {})

    def test_multiple_calls_keep_model_order_and_distinct_ids(self):
        output = parse_tool_output(
            '<tool_call>{"name":"describe_data","arguments":{}}</tool_call>\n'
            '<tool_call>{"name":"list_trials","arguments":{}}</tool_call>'
        )
        calls = output["tool_calls"]
        self.assertEqual([call["function"]["name"] for call in calls], ["describe_data", "list_trials"])
        self.assertNotEqual(calls[0]["id"], calls[1]["id"])
        self.assertIsNone(output["content"])

    def test_tag_text_inside_json_string_is_preserved(self):
        output = parse_tool_output(
            '<tool_call>{"name":"finish","arguments":'
            '{"trial_id":"literal </tool_call> text"}}</tool_call>'
        )
        arguments = json.loads(output["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(arguments["trial_id"], "literal </tool_call> text")

    def test_plain_text_produces_no_tool_calls(self):
        output = parse_tool_output('I will inspect the data.<|im_end|>\n')
        self.assertEqual(output["content"], "I will inspect the data.")
        self.assertNotIn("tool_calls", output)

    def test_malformed_blocks_are_returned_as_text_without_execution(self):
        malformed = [
            '<tool_call>{"name":"run_trial","arguments":{}}',
            '<tool_call>{not json}</tool_call>',
            '<tool_call>{"name":"run_trial","arguments":[]} </tool_call>',
            '<tool_call>{"name":"run_trial","arguments":{"alpha":NaN}}</tool_call>',
            '<tool_call>{"name":"run_trial","arguments":{"alpha":1e999}}</tool_call>',
            '<tool_call>{"name":"first","name":"second","arguments":{}}</tool_call>',
            '<tool_call>{"name":"run_trial","arguments":{}} trailing </tool_call>',
            '<tool_call>{"name":"run_trial","arguments":{}}</tool_call></tool_call>',
            '<tool_call>{"name":"describe_data","arguments":{}}</tool_call>'
            '<tool_call>{"name":"run_trial","arguments":',
        ]
        for text in malformed:
            with self.subTest(text=text):
                output = parse_tool_output(text)
                self.assertEqual(output["content"], text)
                self.assertNotIn("tool_calls", output)

    def test_normalize_assistant_arguments_without_mutating_history(self):
        messages = [
            {"role": "user", "content": "Run an experiment."},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call-1", "type": "function",
                "function": {"name": "run_trial", "arguments": '{"rank":2,"alpha":0.001,"gamma":1}'},
            }]},
            {"role": "tool", "tool_call_id": "call-1", "content": '{"ok":true}'},
        ]
        original = copy.deepcopy(messages)
        normalized = normalize_messages(messages)
        self.assertEqual(messages, original)
        self.assertEqual(
            normalized[1]["tool_calls"][0]["function"]["arguments"],
            {"rank": 2, "alpha": 0.001, "gamma": 1},
        )
        self.assertEqual(normalized[2], messages[2])

    def test_normalize_rejects_invalid_argument_objects(self):
        for arguments in ('{"alpha":NaN}', '{"alpha":1e999}', '[]', '{'):
            with self.subTest(arguments=arguments):
                messages = [{"role": "assistant", "tool_calls": [{
                    "function": {"name": "run_trial", "arguments": arguments},
                }]}]
                with self.assertRaises(ValueError):
                    normalize_messages(messages)

    def test_import_does_not_load_optional_model_dependencies(self):
        result = subprocess.run(
            [sys.executable, "-c", (
                "import sys; import rom_agent.local_client; "
                "assert 'torch' not in sys.modules; "
                "assert 'transformers' not in sys.modules"
            )],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
