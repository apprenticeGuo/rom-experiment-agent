"""Run offline baselines or model-selected experiments with auditable tool results."""

import argparse
import itertools
import json
import os
import random
import time
from pathlib import Path

from .client import ChatClient
from .data import load_cylinder, make_demo
from .experiments import ExperimentSession


def reject_nonfinite_json(value):
    raise ValueError(f"Nonfinite JSON number is unsupported: {value}")


def tool_definition(name, description, properties=None, required=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": required or [], "additionalProperties": False},
    }}


TOOLS = [
    tool_definition("describe_data", "Describe the fitting data, validation split, supported model and trial budget."),
    tool_definition("run_trial", "Fit a POD plus RBF kernel ridge surrogate and measure validation relative L2 error.", {
        "rank": {"type": "integer", "minimum": 1},
        "alpha": {"type": "number", "exclusiveMinimum": 0},
        "gamma": {"type": "number", "exclusiveMinimum": 0},
    }, ["rank", "alpha", "gamma"]),
    tool_definition("list_trials", "List completed trial configurations and validation measurements."),
    tool_definition("finish", "Finalize one completed trial, refit on fit plus validation data, then evaluate the held-out test data once.", {
        "trial_id": {"type": "string"},
    }, ["trial_id"]),
]


class ToolRunner:
    def __init__(self, session, output_dir):
        self.session = session
        self.output_dir = Path(output_dir)
        self.finished = False
        self.described = False
        self.log = self.output_dir / "events.jsonl"
        self.allowed = {
            "describe_data": session.describe,
            "run_trial": session.run_trial,
            "list_trials": session.list_trials,
            "finish": session.finish,
        }

    def record(self, event):
        with self.log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")

    def call(self, name, arguments):
        start = time.perf_counter()
        try:
            if name not in self.allowed:
                raise ValueError("Unknown tool")
            if not isinstance(arguments, dict):
                raise ValueError("Tool arguments must be a JSON object")
            if self.finished and name not in {"list_trials", "describe_data"}:
                raise ValueError("The session is finalized")
            result = self.allowed[name](**arguments)
            if name == "describe_data":
                self.described = True
            if name == "finish":
                self.finished = True
            response = {"ok": True, "result": result}
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            response = {"ok": False, "error": str(exc)}
        self.record({"event": "tool", "name": name, "arguments": arguments, "response": response, "elapsed_seconds": time.perf_counter() - start})
        return response


def run_random(runner, budget, seed):
    choices = list(itertools.product([2, 4, 8, 16], [1e-6, 1e-3, 1e-1], [0.1, 1.0, 10.0]))
    max_rank = runner.session.describe()["max_rank"]
    choices = [choice for choice in choices if choice[0] <= max_rank]
    if not 1 <= budget <= len(choices):
        raise ValueError(f"Random search supports 1..{len(choices)} trials at max_rank={max_rank}")
    random.Random(seed).shuffle(choices)
    runner.call("describe_data", {})
    for rank, alpha, gamma in choices[:budget]:
        response = runner.call("run_trial", {"rank": rank, "alpha": alpha, "gamma": gamma})
        if not response["ok"]:
            raise RuntimeError(response["error"])
    trials = runner.session.list_trials()
    best = min(trials, key=lambda trial: trial["validation_relative_l2"])
    result = runner.call("finish", {"trial_id": best["trial_id"]})
    if not result["ok"]:
        raise RuntimeError(result["error"])
    return {"planner": "random_baseline", "model_calls": 0, "completed": True}


def trial_candidates(max_rank, trials):
    """Return unused configurations within the finite local search space."""
    completed = [trial["config"] for trial in trials]
    candidates = []
    for rank, alpha, gamma in itertools.product(
        [2, 4, 8, 16], [1e-6, 1e-3, 0.1], [0.1, 1.0, 10.0]
    ):
        config = {"rank": rank, "alpha": alpha, "gamma": gamma}
        if rank <= max_rank and config not in completed:
            candidates.append({"name": "run_trial", "arguments": config})
    return candidates


def run_llm(runner, client, max_turns):
    constrained = hasattr(client, "set_tool_candidates")
    if constrained:
        state = runner.session.describe()
        remaining_candidates = trial_candidates(state["max_rank"], runner.session.list_trials())
        if state["remaining_trials"] > len(remaining_candidates):
            raise ValueError(
                f"Local search has {len(remaining_candidates)} unused configurations at "
                f"max_rank={state['max_rank']}, but the remaining trial budget is "
                f"{state['remaining_trials']}. Reduce the budget or use data supporting larger ranks."
            )
    messages = [{"role": "system", "content": (
        "You plan reproducible reduced-order model experiments. Use the available tools to inspect the dataset, "
        "run POD+RBF-KRR trials within budget, compare validation errors, and call finish on your chosen trial. "
        "Use only tool-returned measurements. Fit, validation and test splits are controlled by the tools. "
        "Suggested ranks are 2,4,8,16, alpha values 1e-6,1e-3,0.1, gamma values 0.1,1,10. "
        "Call exactly one tool per response, then wait for its result. First call describe_data, then run trials. "
        "Use the exact trial_id returned by a successful run_trial when calling finish. "
        "You may adapt hyperparameters based on results. A final answer requires a successful finish call."
    )}, {"role": "user", "content": "Find a compact POD+KRR surrogate with low validation relative L2 error. Inspect the available data and experiment budget first."}]
    base_instructions = messages[0]["content"]
    usage_records = []
    for turn in range(max_turns):
        state = runner.session.describe()
        trials = runner.session.list_trials()
        if not runner.described:
            allowed_names = {"describe_data"}
            next_step = "Call describe_data now."
        elif state["remaining_trials"] > 0:
            allowed_names = {"run_trial"}
            next_step = "Run a new configuration different from completed trials. Use the remaining experiment budget before finishing."
        else:
            allowed_names = {"finish"}
            next_step = "The trial budget is used. Call finish with the exact trial_id having the lowest measured validation error."
        controller_state = {"next_step": next_step, "remaining_trials": state["remaining_trials"], "max_rank": state["max_rank"], "completed_trials": trials}
        messages[0]["content"] = base_instructions + "\nCurrent experiment state\n" + json.dumps(controller_state)
        runner.record({"event": "controller_state", "turn": turn + 1, "state": controller_state})
        available_tools = [tool for tool in TOOLS if tool["function"]["name"] in allowed_names]
        if constrained:
            if allowed_names == {"describe_data"}:
                candidates = [{"name": "describe_data", "arguments": {}}]
            elif allowed_names == {"run_trial"}:
                candidates = trial_candidates(state["max_rank"], trials)
            else:
                candidates = [{"name": "finish", "arguments": {"trial_id": trial["trial_id"]}} for trial in trials]
            client.set_tool_candidates(candidates)
            runner.record({"event": "decoding_constraint", "turn": turn + 1, "legal_call_count": len(candidates), "strategy": "finite_candidate_token_trie_greedy"})
        message, usage = client.complete(messages, available_tools)
        calls = message.get("tool_calls") or []
        if not isinstance(calls, list) or len(calls) > 1:
            raise RuntimeError("Each model response must contain at most one tool call")
        assistant_message = {"role": "assistant", "content": message.get("content")}
        if calls:
            assistant_message["tool_calls"] = calls
        messages.append(assistant_message)
        usage_records.append(usage)
        runner.record({"event": "assistant", "turn": turn + 1, "message": assistant_message, "usage": usage})
        for call in calls:
            function = call["function"]
            try:
                arguments = json.loads(function["arguments"], parse_constant=reject_nonfinite_json)
                json.dumps(arguments, allow_nan=False)
            except (ValueError, TypeError):
                response = {"ok": False, "error": "Tool arguments must be valid JSON"}
                runner.record({"event": "protocol_error", "tool_call_id": call["id"], "response": response})
            else:
                if function["name"] not in allowed_names:
                    response = {"ok": False, "error": (
                        f"Tool {function['name']} is unavailable at this workflow stage. "
                        f"Allowed tools: {', '.join(sorted(allowed_names))}."
                    )}
                    runner.record({"event": "protocol_error", "tool_call_id": call["id"], "response": response})
                else:
                    response = runner.call(function["name"], arguments)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(response, ensure_ascii=False, allow_nan=False)})
            if runner.finished:
                return {"planner": "llm", "model": client.model, "model_calls": turn + 1, "usage": usage_records, "completed": True}
        if not calls:
            messages.append({"role": "user", "content": "Please use the experiment tools and call finish after selecting a completed trial."})
    raise RuntimeError("Model turn budget exhausted before a successful finish call")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner", choices=["random", "llm", "local"], default="random")
    parser.add_argument("--data-dir", type=Path, help="Cylinder VTU directory; omit to use explicitly synthetic demo fields")
    parser.add_argument("--budget", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--base-url", default=os.getenv("ROM_AGENT_BASE_URL", ""))
    parser.add_argument("--model", default=os.getenv("ROM_AGENT_MODEL", ""))
    parser.add_argument("--model-path", type=Path, help="Local model directory for --planner local")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output", type=Path, default=Path("results/demo"))
    args = parser.parse_args()
    if not 1 <= args.budget <= 36 or args.max_turns < 1:
        parser.error("Budget must be 1..36 and max-turns must be positive")
    if args.planner == "llm" and (not args.base_url or not args.model):
        parser.error("LLM mode requires --base-url and --model, or ROM_AGENT_BASE_URL and ROM_AGENT_MODEL")
    if args.planner == "local" and args.model_path is None:
        parser.error("Local mode requires --model-path")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory for this run")
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = make_demo(seed=args.seed) if args.data_dir is None else load_cylinder(args.data_dir)
    session = ExperimentSession(dataset, args.output, budget=args.budget, seed=args.seed)
    runner = ToolRunner(session, args.output)
    try:
        if args.planner == "random":
            status = run_random(runner, args.budget, args.seed)
        elif args.planner == "local":
            from .local_client import LocalClient
            client = LocalClient(args.model_path, device=args.device)
            status = run_llm(runner, client, args.max_turns)
            status["planner"] = "local_llm"
            status["tool_routing"] = "workflow_stage_fixed_tool_name_model_generated_arguments"
            status["decoding"] = "finite_candidate_token_trie_greedy"
            revision_path = args.model_path / "source_revision.json"
            if revision_path.is_file():
                status["model_source"] = json.loads(revision_path.read_text(encoding="utf-8"))
        else:
            client = ChatClient(args.base_url, args.model, os.getenv("ROM_AGENT_API_KEY", ""))
            status = run_llm(runner, client, args.max_turns)
    except Exception as exc:
        status = {"planner": args.planner, "completed": False, "error": str(exc)}
        (args.output / "run_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        raise
    (args.output / "run_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(f"Completed {args.planner} run. Report saved to {(args.output / 'report.md').resolve()}")


if __name__ == "__main__":
    main()
