"""Offline controller tests using synthetic fields and a scripted test client."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rom_agent.data import make_demo
from rom_agent.experiments import ExperimentSession
from rom_agent.runner import ToolRunner, run_llm, run_random


def tool_message(name, arguments, call_id):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }],
    }


class ScriptedClient:
    """Return deterministic protocol fixtures without contacting a model."""

    model = "scripted-test-client"

    def __init__(self, steps):
        self.steps = steps
        self.histories = []

    def complete(self, messages, tools):
        step = self.steps[len(self.histories)]
        self.histories.append(copy.deepcopy(messages))
        message = step(messages) if callable(step) else copy.deepcopy(step)
        return message, {}


class CandidateScriptedClient(ScriptedClient):
    """Expose each legal candidate set to deterministic controller tests."""

    def __init__(self, steps):
        super().__init__(steps)
        self.candidate_history = []

    def set_tool_candidates(self, candidates):
        self.candidate_history.append(copy.deepcopy(candidates))


class AgentTests(unittest.TestCase):
    def test_random_search_respects_small_dataset_rank_limit(self):
        small = copy.deepcopy(self.dataset)
        small["fields_train"] = small["fields_train"][:, :4]
        small["fields_test"] = small["fields_test"][:, :4]
        session = self.session(budget=4, dataset=small)
        runner = ToolRunner(session, self.root / "run")
        status = run_random(runner, budget=4, seed=42)
        self.assertTrue(status["completed"])
        self.assertEqual(len(session.list_trials()), 4)
        self.assertTrue(all(trial["config"]["rank"] <= 4 for trial in session.list_trials()))
        with self.assertRaisesRegex(ValueError, "1..18"):
            run_random(runner, budget=19, seed=42)

    def test_oversized_integer_hyperparameter_returns_tool_error(self):
        runner = self.runner(budget=1)
        for field in ("alpha", "gamma"):
            with self.subTest(field=field):
                arguments = {"rank": 2, "alpha": 0.001, "gamma": 1.0}
                arguments[field] = 10 ** 400
                result = runner.call("run_trial", arguments)
                self.assertFalse(result["ok"])
                self.assertIn("finite positive", result["error"])
        self.assertEqual(runner.session.list_trials(), [])

    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.dataset = make_demo(seed=42)

    def session(self, name="run", budget=3, dataset=None):
        return ExperimentSession(
            self.dataset if dataset is None else dataset,
            self.root / name,
            budget=budget,
            seed=42,
        )

    def runner(self, budget=3):
        session = self.session(budget=budget)
        return ToolRunner(session, self.root / "run")

    def test_budget_counts_unique_successful_trials(self):
        session = self.session(budget=1)
        with self.assertRaises(ValueError):
            session.run_trial(rank=0, alpha=1e-3, gamma=1.0)
        self.assertEqual(session.describe()["remaining_trials"], 1)
        first = session.run_trial(rank=2, alpha=1e-3, gamma=1.0)
        repeated = session.run_trial(rank=2, alpha=1e-3, gamma=1.0)
        self.assertEqual(first, repeated)
        self.assertEqual(len(session.list_trials()), 1)
        self.assertEqual(session.describe()["remaining_trials"], 0)
        with self.assertRaises(RuntimeError):
            session.run_trial(rank=4, alpha=1e-3, gamma=1.0)
        self.assertEqual(session.list_trials(), [first])

    def test_test_data_cannot_change_validation_measurement(self):
        changed = copy.deepcopy(self.dataset)
        changed["params_test"] = changed["params_test"] + 0.01
        changed["fields_test"] = changed["fields_test"] * 100 + 3
        original_session = self.session("original")
        changed_session = self.session("changed", dataset=changed)
        original = original_session.run_trial(rank=4, alpha=1e-3, gamma=1.0)
        altered = changed_session.run_trial(rank=4, alpha=1e-3, gamma=1.0)
        self.assertAlmostEqual(
            original["validation_relative_l2"],
            altered["validation_relative_l2"],
            places=12,
        )
        self.assertNotIn("test_relative_l2", original)
        self.assertTrue(np.array_equal(
            self.dataset["fields_train"], changed["fields_train"]
        ))

    def test_finish_uses_selected_trial_and_freezes_mutations(self):
        runner = self.runner()
        first = runner.call("run_trial", {"rank": 2, "alpha": 1e-3, "gamma": 1.0})
        second = runner.call("run_trial", {"rank": 4, "alpha": 1e-3, "gamma": 1.0})
        selected_id = first["result"]["trial_id"]
        response = runner.call("finish", {"trial_id": selected_id})
        self.assertTrue(response["ok"])
        self.assertTrue(runner.finished)
        self.assertEqual(response["result"]["selected_trial_id"], selected_id)
        self.assertEqual(
            response["result"]["selected_config"], first["result"]["config"]
        )
        rejected = runner.call("run_trial", {"rank": 8, "alpha": 1e-3, "gamma": 1.0})
        self.assertFalse(rejected["ok"])
        self.assertEqual(len(runner.session.list_trials()), 2)
        self.assertEqual(runner.session.finish(selected_id), response["result"])
        with self.assertRaises(ValueError):
            runner.session.finish(second["result"]["trial_id"])
        with self.assertRaises(RuntimeError):
            runner.session.run_trial(rank=8, alpha=1e-3, gamma=1.0)
        saved = json.loads((self.root / "run" / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["selected_trial_id"], selected_id)

    def test_scripted_client_completes_tool_loop_from_returned_trial_id(self):
        runner = self.runner(budget=1)

        def choose_trial(messages):
            description = json.loads(messages[-1]["content"])
            self.assertTrue(description["ok"])
            self.assertEqual(description["result"]["remaining_trials"], 1)
            return tool_message(
                "run_trial", {"rank": 2, "alpha": 1e-3, "gamma": 1.0}, "trial"
            )

        def select_returned_trial(messages):
            trial_response = json.loads(messages[-1]["content"])
            self.assertTrue(trial_response["ok"])
            return tool_message(
                "finish", {"trial_id": trial_response["result"]["trial_id"]}, "finish"
            )

        client = ScriptedClient([
            tool_message("describe_data", {}, "describe"),
            choose_trial,
            select_returned_trial,
        ])
        status = run_llm(runner, client, max_turns=3)
        self.assertTrue(status["completed"])
        self.assertTrue(runner.finished)
        self.assertEqual(status["model"], "scripted-test-client")
        self.assertEqual(status["model_calls"], 3)
        events = [json.loads(line) for line in runner.log.read_text(encoding="utf-8").splitlines()]
        calls = [event for event in events if event["event"] == "tool"]
        self.assertEqual([event["name"] for event in calls], ["describe_data", "run_trial", "finish"])
        self.assertTrue(all(event["response"]["ok"] for event in calls))

    def test_invalid_tools_return_errors_without_consuming_budget(self):
        runner = self.runner(budget=1)
        invalid_calls = [
            ("unknown_tool", {}),
            ("run_trial", []),
            ("run_trial", {"rank": 2, "alpha": 1e-3}),
            ("run_trial", {"rank": 0, "alpha": 1e-3, "gamma": 1.0}),
            ("describe_data", {"unexpected": True}),
            ("finish", {"trial_id": "missing-trial"}),
        ]
        for name, arguments in invalid_calls:
            with self.subTest(name=name, arguments=arguments):
                response = runner.call(name, arguments)
                self.assertFalse(response["ok"])
                self.assertIsInstance(response["error"], str)
        self.assertEqual(runner.session.describe()["remaining_trials"], 1)
        self.assertEqual(runner.session.list_trials(), [])
        self.assertFalse(runner.finished)

    def test_malformed_json_is_returned_to_scripted_client(self):
        runner = self.runner(budget=1)
        malformed = tool_message("run_trial", {}, "malformed")
        malformed["tool_calls"][0]["function"]["arguments"] = "{"

        def recover(messages):
            error_response = json.loads(messages[-1]["content"])
            self.assertFalse(error_response["ok"])
            self.assertIn("JSON", error_response["error"])
            return tool_message(
                "run_trial", {"rank": 2, "alpha": 1e-3, "gamma": 1.0}, "valid"
            )

        def finish(messages):
            trial = json.loads(messages[-1]["content"])["result"]
            return tool_message("finish", {"trial_id": trial["trial_id"]}, "finish")

        status = run_llm(runner, ScriptedClient([
            tool_message("describe_data", {}, "describe"), malformed, recover, finish,
        ]), max_turns=4)
        self.assertTrue(status["completed"])
        self.assertEqual(len(runner.session.list_trials()), 1)

    def test_no_tool_calls_exhaust_turns_without_completing(self):
        runner = self.runner()
        client = ScriptedClient([
            {"role": "assistant", "content": "I will inspect the data."},
            {"role": "assistant", "content": "The experiment is complete."},
        ])
        with self.assertRaisesRegex(RuntimeError, "turn budget exhausted"):
            run_llm(runner, client, max_turns=2)
        self.assertFalse(runner.finished)
        self.assertFalse(runner.session.describe()["finished"])
        self.assertEqual(runner.session.list_trials(), [])
        self.assertFalse((self.root / "run" / "report.json").exists())

    def test_nonfinite_json_is_rejected_before_experiment_or_logging(self):
        runner = self.runner(budget=1)
        invalid = tool_message("run_trial", {"rank": 2, "alpha": float("nan"), "gamma": 1}, "nonfinite")
        with self.assertRaisesRegex(RuntimeError, "turn budget exhausted"):
            run_llm(runner, ScriptedClient([invalid]), max_turns=1)
        self.assertEqual(runner.session.list_trials(), [])
        events = [json.loads(line) for line in runner.log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(events[-1]["event"], "protocol_error")
        self.assertFalse(events[-1]["response"]["ok"])

    def test_candidate_sets_exclude_completed_trials_and_preserve_client_selection(self):
        runner = self.runner(budget=2)
        selected_finish = []

        def choose_configuration(messages):
            candidate = client.candidate_history[-1][-1]
            return tool_message(candidate["name"], candidate["arguments"], f"trial-{len(client.histories)}")

        def choose_final_trial(messages):
            trials = runner.session.list_trials()
            # Deliberately choose the largest validation error in this fixture.
            # The controller must preserve the client's choice for evaluation.
            selected = max(trials, key=lambda trial: trial["validation_relative_l2"])
            selected_finish.append(selected["trial_id"])
            return tool_message("finish", {"trial_id": selected["trial_id"]}, "finish")

        client = CandidateScriptedClient([
            tool_message("describe_data", {}, "describe"),
            choose_configuration,
            choose_configuration,
            choose_final_trial,
        ])
        status = run_llm(runner, client, max_turns=4)
        self.assertTrue(status["completed"])
        self.assertEqual([len(candidates) for candidates in client.candidate_history], [1, 36, 35, 2])
        trials = runner.session.list_trials()
        self.assertEqual(len(trials), 2)
        second_round_configs = [candidate["arguments"] for candidate in client.candidate_history[2]]
        self.assertNotIn(trials[0]["config"], second_round_configs)
        finish_ids = {candidate["arguments"]["trial_id"] for candidate in client.candidate_history[3]}
        self.assertEqual(finish_ids, {trial["trial_id"] for trial in trials})
        report = json.loads((self.root / "run" / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["selected_trial_id"], selected_finish[0])

    def test_local_budget_exceeding_eligible_candidates_fails_before_model_call(self):
        small_dataset = copy.deepcopy(self.dataset)
        small_dataset["fields_train"] = small_dataset["fields_train"][:, :2]
        small_dataset["fields_test"] = small_dataset["fields_test"][:, :2]
        session = self.session(budget=10, dataset=small_dataset)
        runner = ToolRunner(session, self.root / "run")
        client = CandidateScriptedClient([])
        with self.assertRaisesRegex(ValueError, "9 unused configurations"):
            run_llm(runner, client, max_turns=20)
        self.assertEqual(client.histories, [])
        self.assertEqual(client.candidate_history, [])
        self.assertEqual(session.list_trials(), [])
        self.assertFalse(runner.finished)

    def test_finish_before_budget_is_exhausted_is_rejected_by_stage(self):
        runner = self.runner(budget=2)
        first = runner.session.run_trial(rank=2, alpha=1e-3, gamma=1.0)

        def recover(messages):
            response = json.loads(messages[-1]["content"])
            self.assertFalse(response["ok"])
            self.assertIn("workflow stage", response["error"])
            self.assertFalse(runner.finished)
            return tool_message("run_trial", {"rank": 4, "alpha": 1e-3, "gamma": 1.0}, "trial")

        def finish(messages):
            trial = json.loads(messages[-1]["content"])["result"]
            return tool_message("finish", {"trial_id": trial["trial_id"]}, "finish")

        client = ScriptedClient([
            tool_message("describe_data", {}, "describe"),
            tool_message("finish", {"trial_id": first["trial_id"]}, "too-early"),
            recover,
            finish,
        ])
        status = run_llm(runner, client, max_turns=4)
        self.assertTrue(status["completed"])
        self.assertEqual(len(runner.session.list_trials()), 2)

    def test_multiple_calls_are_rejected_before_any_tool_executes(self):
        runner = self.runner(budget=1)
        message = tool_message("describe_data", {}, "describe")
        message["tool_calls"].extend(tool_message(
            "run_trial", {"rank": 2, "alpha": 1e-3, "gamma": 1.0}, "trial"
        )["tool_calls"])
        with self.assertRaisesRegex(RuntimeError, "at most one tool call"):
            run_llm(runner, ScriptedClient([message]), max_turns=1)
        self.assertFalse(runner.described)
        self.assertFalse(runner.finished)
        self.assertEqual(runner.session.list_trials(), [])

    def test_numeric_overflow_is_a_recoverable_protocol_error(self):
        runner = self.runner(budget=1)
        message = tool_message("run_trial", {}, "overflow")
        message["tool_calls"][0]["function"]["arguments"] = '{"rank":2,"alpha":1e999,"gamma":1}'
        with self.assertRaisesRegex(RuntimeError, "turn budget exhausted"):
            run_llm(runner, ScriptedClient([message]), max_turns=1)
        events = [json.loads(line) for line in runner.log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(events[-1]["event"], "protocol_error")
        self.assertEqual(runner.session.list_trials(), [])


if __name__ == "__main__":
    unittest.main()
