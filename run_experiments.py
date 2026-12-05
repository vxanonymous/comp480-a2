"""Run the four configurations on the chosen datasets with the unmodified Spartacus harness.

For every dataset and configuration the incoming tasks are processed in `seq` order:

    baseline   the agent solves every task
    task       policy.py may answer from a verified earlier task; otherwise the agent runs
    content    the agent runs with its tool results passed through content.py
    both       the two together

Each task gets a fresh working directory holding what INSTRUCTIONS.md describes
(INSTRUCTIONS.md, history.jsonl, task.json, any reference file, the scenario files).
The answer is graded by the dataset's own verify.py, run as a subprocess, and a task
is added to the reuse index only after the verifier accepts its answer. This script
never opens hidden/.

One JSON line per task is appended to <out>/<dataset>.<config>.jsonl, so an
interrupted run resumes where it stopped.

    export GEMINI_API_KEY=...
    python run_experiments.py --assignment ../Assignment2_COMP_580 --spartacus ../Spartacus
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import content
from policy import ReusePolicy, code

MODEL = "gemini-3.5-flash-lite"
PROMPT = ("Read INSTRUCTIONS.md in this directory and complete the task in task.json. "
          "Write the final answer to answer.json.")
MAX_TURNS = 30
RETRIES = 3
SEED = 0
DATASETS = ["tickets", "bugs", "docs", "citations", "hosts", "configs", "code", "logs"]
CONFIGS = {"baseline": (False, False), "task": (True, False), "content": (False, True), "both": (True, True)}
_print_lock = threading.Lock()


def load_tasks(env):
    folder = os.path.join(env, "incoming")
    tasks = []
    for name in sorted(os.listdir(folder)):
        with open(os.path.join(folder, name), encoding="utf-8") as handle:
            tasks.append(json.load(handle))
    return sorted(tasks, key=lambda task: task["seq"])


def make_workdir(env, task, root):
    """A directory holding exactly what INSTRUCTIONS.md says the agent will find."""
    workdir = tempfile.mkdtemp(prefix=task["tid"] + "-", dir=root)
    for name in os.listdir(env):
        path = os.path.join(env, name)
        if os.path.isfile(path):                      # INSTRUCTIONS.md, history.jsonl, db.json
            shutil.copy(path, workdir)
    with open(os.path.join(workdir, "task.json"), "w", encoding="utf-8") as handle:
        json.dump(task, handle, indent=2, ensure_ascii=False)
    scenarios = os.path.join(env, "scenarios")
    if "scenario" in task and os.path.isdir(scenarios):
        match = [s for s in os.listdir(scenarios) if code(s) == code(task["scenario"])]
        if match:
            shutil.copytree(os.path.join(scenarios, match[0]), workdir, dirs_exist_ok=True)
    return workdir


def run_agent(harness_cls, core_tools, workdir, model, use_content):
    """One agent run. Returns the usage counters the report needs."""
    usage = {"requests": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0, "tools": []}

    def on_event(kind, payload):
        if kind == "assistant":
            usage["requests"] += 1
            usage["input_tokens"] += payload["usage"]["input"]
            usage["output_tokens"] += payload["usage"]["output"]
        elif kind == "tool_start":
            usage["tool_calls"] += 1
            usage["tools"].append(payload["name"])

    cache = content.ContentCache(seed=SEED) if use_content else None
    extra = content.wrap_tools(core_tools(workdir), cache) if use_content else None
    agent = harness_cls(workdir, model=model, extra_tools=extra, on_event=on_event,
                        max_turns=MAX_TURNS, enable_subagents=False, persist=False)
    agent.run(PROMPT)
    if cache:
        usage["content"] = cache.stats
    return usage


def verify(dataset_dir, tid, answer_path):
    """The dataset's own verifier, unmodified, as a subprocess. True when it prints PASS."""
    done = subprocess.run([sys.executable, os.path.join(dataset_dir, "verify.py"), "--tid", tid,
                           "--answer", answer_path], capture_output=True, text=True)
    return done.returncode == 0


def run_stream(args, harness_cls, core_tools, dataset, config):
    """All tasks of one dataset under one configuration, in order."""
    use_task, use_content = CONFIGS[config]
    dataset_dir = os.path.join(args.assignment, "assignment2", "datasets", dataset)
    env = os.path.join(dataset_dir, "env")
    tasks = load_tasks(env)[:args.limit]
    out_path = os.path.join(args.out, "%s.%s.jsonl" % (dataset, config))
    answers_dir = os.path.join(args.out, "answers", dataset, config)
    os.makedirs(answers_dir, exist_ok=True)
    done = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as handle:
            done = {row["tid"]: row for row in map(json.loads, handle) if not row.get("error")}

    started = time.perf_counter()
    policy = ReusePolicy(env, seed=SEED) if use_task else None
    index_seconds = time.perf_counter() - started

    totals = {"passed": 0, "input_tokens": 0}
    for position, task in enumerate(tasks, 1):
        tid = task["tid"]
        if tid in done:                               # resume: rebuild the index from verified rows
            if policy and done[tid]["passed"]:
                policy.add(task, done[tid]["answer"], tid)
            totals["passed"] += done[tid]["passed"]
            totals["input_tokens"] += done[tid]["input_tokens"]
            continue
        row = {"dataset": dataset, "config": config, "tid": tid, "seq": task["seq"], "reused": False,
               "requests": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0,
               "lookup_seconds": 0.0, "index_seconds": index_seconds if position == 1 else 0.0}
        answer_path = os.path.join(answers_dir, tid + ".json")
        started = time.perf_counter()
        decision = policy.lookup(task) if policy else None
        row["lookup_seconds"] = time.perf_counter() - started if policy else 0.0
        if decision:
            row.update(source=decision.source, similarity=round(decision.similarity, 4), reason=decision.reason)
        answer = None
        if decision and decision.reuse:
            row["reused"], answer = True, decision.answer
        else:
            for attempt in range(RETRIES):             # an API failure is not a wrong answer: try again
                workdir = make_workdir(env, task, args.workdirs)
                row.pop("error", None)
                started = time.perf_counter()
                try:
                    row.update(run_agent(harness_cls, core_tools, workdir, args.model, use_content))
                except Exception as error:             # recorded; the task is rerun on the next start
                    row["error"] = "%s: %s" % (type(error).__name__, str(error)[:300])
                    if attempt < RETRIES - 1:
                        time.sleep(20 * (attempt + 1))
                else:
                    try:
                        with open(os.path.join(workdir, "answer.json"), encoding="utf-8") as handle:
                            answer = json.load(handle)
                    except (OSError, ValueError):
                        answer = None                  # no answer.json, or not JSON: a failed task
                finally:
                    shutil.rmtree(workdir, ignore_errors=True)
                if "error" not in row:
                    break
        row["seconds"] = row["lookup_seconds"] + (time.perf_counter() - started if not row["reused"] else 0.0)
        with open(answer_path, "w", encoding="utf-8") as handle:
            json.dump(answer, handle)
        row["passed"] = "error" not in row and verify(dataset_dir, tid, answer_path)
        row["answer"] = answer
        if policy and row["passed"] and isinstance(answer, dict):
            policy.add(task, answer, tid)
        with open(out_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        with _print_lock:
            print("[%s/%s %d/%d] %s %s%s | %d requests, %d tool calls, %d input tokens, %.1fs" % (
                dataset, config, position, len(tasks), tid,
                "ERROR " + row["error"] if "error" in row else ("PASS" if row["passed"] else "FAIL"),
                " (reused %s)" % row["source"] if row["reused"] else "",
                row["requests"], row["tool_calls"], row["input_tokens"], row["seconds"]), flush=True)
        totals["passed"] += row["passed"]
        totals["input_tokens"] += row["input_tokens"]
    with _print_lock:
        print("== %s/%s finished: %d/%d passed, %d input tokens" % (
            dataset, config, totals["passed"], len(tasks), totals["input_tokens"]), flush=True)
    return dataset, config


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--assignment", default=os.path.join(here, "..", "Assignment2_COMP_580"),
                        help="path to the assignment repository")
    parser.add_argument("--spartacus", default=os.path.join(here, "..", "Spartacus"),
                        help="path to the Spartacus repository")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument("--limit", type=int, default=None, help="only the first N tasks of each dataset")
    parser.add_argument("--workers", type=int, default=8, help="dataset/configuration streams run in parallel")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--out", default=os.path.join(here, "results"))
    parser.add_argument("--workdirs", default=os.path.join(tempfile.gettempdir(), "comp480_a2_workdirs"),
                        help="where per-task working directories are created (outside the dataset tree)")
    args = parser.parse_args(argv)
    args.assignment, args.spartacus = os.path.abspath(args.assignment), os.path.abspath(args.spartacus)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.workdirs, exist_ok=True)

    sys.path.insert(0, args.spartacus)
    from spartacus import Harness                     # the provided harness, imported as is
    from spartacus.tools import core_tools

    streams = [(d, c) for d in args.datasets.split(",") for c in args.configs.split(",")]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_stream, args, Harness, core_tools, d, c) for d, c in streams]
        for future in futures:
            future.result()
    print("done: %d streams written to %s" % (len(streams), args.out))


if __name__ == "__main__":
    main()
