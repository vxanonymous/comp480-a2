"""Tables and figures for the report.

    python analyze.py                # everything: live results plus the offline analyses
    python analyze.py --skip-live    # only the analyses that need no model calls

Live part: reads results/<dataset>.<config>.jsonl written by run_experiments.py and
compares the four configurations on the tasks all four completed.

Offline part: needs only the datasets.
  * MinHash estimate against exact Jaccard, and the LSH retrieval curve.
  * Similarity-threshold sweep of the reuse policy. Reused answers are graded with
    the dataset's own verify.py, and tasks the policy declines are indexed with the
    verified answers of the live baseline run. This script does not open hidden/.
  * Content replay: every file of every scenario is passed through content.py in
    name order, as if an agent read them one after another.

Output: <out>/summary.md, <out>/summary.json and <out>/figures/*.png.
"""

import argparse
import importlib.util
import json
import math
import os
import random
import statistics
import sys
import time

import content
from minhash import LSHIndex, MinHasher, estimate, jaccard, shingles
from policy import ReusePolicy, schema_for
from run_experiments import CONFIGS, DATASETS, load_tasks

RECORD = ["tickets", "bugs", "docs", "citations"]
CORPUS = ["hosts", "configs", "code", "threads", "revisions", "logs"]
COLORS = {"baseline": "#8a8a8a", "task": "#257de0", "content": "#f47230", "both": "#00b894"}
LABELS = {"baseline": "Baseline", "task": "Task reuse", "content": "Content reuse", "both": "Both"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


# ---------------------------------------------------------------------------
# live results
# ---------------------------------------------------------------------------
def load_results(folder):
    """{(dataset, config): {tid: row}}, keeping the last successful row of each task."""
    runs = {}
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        parts = name.split(".")
        if len(parts) != 3 or parts[2] != "jsonl" or parts[1] not in CONFIGS:
            continue
        with open(os.path.join(folder, name), encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        runs[(parts[0], parts[1])] = {row["tid"]: row for row in rows if not row.get("error")}
    return runs


def summarize(runs):
    """One summary row per dataset and configuration, over the tasks every configuration finished."""
    out = []
    for dataset in sorted({d for d, _ in runs}, key=lambda d: (DATASETS + [d]).index(d)):
        configs = [c for c in CONFIGS if (dataset, c) in runs]
        common = set.intersection(*(set(runs[(dataset, c)]) for c in configs))
        for config in configs:
            rows = [runs[(dataset, config)][tid] for tid in sorted(common)]
            fold = [row["content"] for row in rows if row.get("content")]
            out.append({
                "dataset": dataset, "config": config, "tasks": len(rows),
                "accuracy": 100.0 * sum(r["passed"] for r in rows) / max(1, len(rows)),
                "reused": sum(r["reused"] for r in rows),
                "wrong_reuse": sum(r["reused"] and not r["passed"] for r in rows),
                "requests": sum(r["requests"] for r in rows),
                "tool_calls": sum(r["tool_calls"] for r in rows),
                "input_tokens": sum(r["input_tokens"] for r in rows),
                "seconds": sum(r["seconds"] + r.get("index_seconds", 0.0) for r in rows),
                "lookup_seconds": sum(r["lookup_seconds"] + r.get("index_seconds", 0.0) for r in rows),
                "content_seconds": sum(c["seconds"] for c in fold),
                "tool_results": sum(c["results"] for c in fold), "folded": sum(c["folded"] for c in fold),
                "chars_in": sum(c["chars_in"] for c in fold), "chars_out": sum(c["chars_out"] for c in fold)})
    return out


def versus_baseline(summary, row, field):
    base = next(r for r in summary if r["dataset"] == row["dataset"] and r["config"] == "baseline")
    return 100.0 * row[field] / base[field] if base[field] else float("nan")


def live_tables(summary):
    lines = ["## Live results (gemini-3.5-flash-lite)", "",
             "| Dataset | Configuration | Tasks | Accuracy | Reused | Wrong reuses | Model requests | Tool calls "
             "| Input tokens | Time (s) | MinHash overhead (s) |", "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for r in summary:
        lines.append("| %s | %s | %d | %.1f %% | %d | %d | %d | %d | %s | %.1f | %.2f |" % (
            r["dataset"], LABELS[r["config"]], r["tasks"], r["accuracy"], r["reused"], r["wrong_reuse"], r["requests"],
            r["tool_calls"], format(r["input_tokens"], ","), r["seconds"], r["lookup_seconds"] + r["content_seconds"]))
    lines += ["", "### All datasets together", "",
              "| Configuration | Accuracy | Model requests | Tool calls | Input tokens | Time (s) | Input tokens vs baseline "
              "| Time vs baseline |", "|---|--:|--:|--:|--:|--:|--:|--:|"]
    totals = {}
    for config in CONFIGS:
        rows = [r for r in summary if r["config"] == config]
        if rows:
            totals[config] = {k: sum(r[k] for r in rows) for k in ("tasks", "requests", "tool_calls", "input_tokens", "seconds")}
            totals[config]["accuracy"] = sum(r["accuracy"] * r["tasks"] for r in rows) / totals[config]["tasks"]
    for config, t in totals.items():
        base = totals.get("baseline", t)
        lines.append("| %s | %.1f %% | %d | %d | %s | %.1f | %.1f %% | %.1f %% |" % (
            LABELS[config], t["accuracy"], t["requests"], t["tool_calls"], format(t["input_tokens"], ","), t["seconds"],
            100.0 * t["input_tokens"] / max(1, base["input_tokens"]), 100.0 * t["seconds"] / max(1e-9, base["seconds"])))
    return lines, totals


# ---------------------------------------------------------------------------
# offline analyses
# ---------------------------------------------------------------------------
def dataset_dir(assignment, name):
    return os.path.join(assignment, "assignment2", "datasets", name)


def load_grader(folder):
    """grade(tid, answer) from the dataset's verify.py, imported unchanged."""
    spec = importlib.util.spec_from_file_location("verify_" + os.path.basename(folder), os.path.join(folder, "verify.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return lambda tid, answer: all(passed for passed, _ in module.grade(tid, answer).values())


def replay(folder, agent_answers=None, **policy_options):
    """Run the reuse policy over a task stream without a model.

    A reused answer is graded by the verifier and indexed if it passes. A task the
    policy declines is indexed with the answer the live baseline agent gave, if the
    verifier accepted that answer (`agent_answers`). Without a live run such tasks
    are left out of the index, so the replay then reuses less than a real run.
    """
    env = os.path.join(folder, "env")
    grade, agent_answers = load_grader(folder), agent_answers or {}
    policy = ReusePolicy(env, **policy_options)
    counts = {"tasks": 0, "reused": 0, "wrong": 0, "seconds": 0.0}
    for task in load_tasks(env):
        started = time.perf_counter()
        decision = policy.lookup(task)
        counts["seconds"] += time.perf_counter() - started
        counts["tasks"] += 1
        if decision.reuse:
            counts["reused"] += 1
            if grade(task["tid"], decision.answer):
                policy.add(task, decision.answer, task["tid"])
            else:
                counts["wrong"] += 1
        elif task["tid"] in agent_answers:
            policy.add(task, agent_answers[task["tid"]], task["tid"])
    return counts


def verified_answers(runs, dataset):
    """Answers of the live baseline run that passed verification, by task id."""
    rows = runs.get((dataset, "baseline"), {})
    return {tid: row["answer"] for tid, row in rows.items() if row["passed"] and isinstance(row["answer"], dict)}


def threshold_sweep(assignment, names, runs):
    """Correct and wrong reuses against the threshold, with and without field validation."""
    grid = [round(0.05 * i, 2) for i in range(1, 20)] + [1.0]
    sweep = {}
    for name in names:
        folder, answers = dataset_dir(assignment, name), verified_answers(runs, name)
        with open(os.path.join(folder, "MANIFEST.json"), encoding="utf-8") as handle:
            counts = json.load(handle)["counts"]
        entry = {"duplicates": counts["duplicates"], "hard_negatives": counts["hard_negatives"], "grid": grid,
                 "agent_answers": len(answers), "policy": replay(folder, answers)}
        for mode, options in (("similarity", {"validate": False}), ("validated", {"trust_key": False})):
            results = [replay(folder, answers, threshold=t, **options) for t in grid]
            entry[mode] = {"correct": [r["reused"] - r["wrong"] for r in results], "wrong": [r["wrong"] for r in results]}
        sweep[name] = entry
    return sweep


def estimator_study(assignment, seeds=20):
    """Exact Jaccard against the 128-hash estimate for task/history pairs of the tickets dataset."""
    env = os.path.join(dataset_dir(assignment, "tickets"), "env")
    tasks = load_tasks(env)
    with open(os.path.join(env, "history.jsonl"), encoding="utf-8") as handle:
        history = [json.loads(line) for line in handle if line.strip()]
    schema = schema_for(tasks[0])
    grams = [shingles(schema.text(r)) for r in tasks + history]
    rng = random.Random(0)
    pairs = [(a, b) for a in range(len(tasks)) for b in range(len(tasks), len(grams))]
    pairs = [p for p in pairs if jaccard(grams[p[0]], grams[p[1]]) > 0.15] + rng.sample(pairs, 400)
    exact = [jaccard(grams[a], grams[b]) for a, b in pairs]
    hasher = MinHasher(seed=0)
    signatures = [hasher.signature(g) for g in grams]
    estimated = [estimate(signatures[a], signatures[b]) for a, b in pairs]
    errors = [abs(e - x) for e, x in zip(estimated, exact)]
    # how often does estimator noise move a pair across a 0.65 threshold, over independent hash seeds?
    near = [(a, b, x) for (a, b), x in zip(pairs, exact) if 0.45 <= x <= 0.85]
    flips = trials = 0
    for seed in range(1, seeds + 1):
        other = MinHasher(seed=seed)
        cache = {}
        for a, b, x in near:
            for i in (a, b):
                if i not in cache:
                    cache[i] = other.signature(grams[i])
            flips += (estimate(cache[a], cache[b]) >= 0.65) != (x >= 0.65)
            trials += 1
    # LSH retrieval: share of pairs that become candidates, by similarity bin
    curve = {}
    for bands, rows in ((64, 2), (32, 4)):
        index = LSHIndex(bands, rows)
        for i in range(len(tasks), len(grams)):
            index.add(i, signatures[i])
        found = {a: set(index.candidates(signatures[a])) for a in range(len(tasks))}
        bins = {}
        for (a, b), x in zip(pairs, exact):
            hit = bins.setdefault(min(9, int(x * 10)), [0, 0])
            hit[0] += b in found[a]
            hit[1] += 1
        curve["%dx%d" % (bands, rows)] = {str(k): v for k, v in sorted(bins.items())}
    return {"pairs": len(pairs), "exact": exact, "estimated": estimated,
            "mean_abs_error": statistics.mean(errors), "max_abs_error": max(errors),
            "threshold_flips": flips, "threshold_trials": trials, "lsh": curve}


def content_replay(assignment, names):
    """Fold statistics when every file of a scenario is read once, in name order."""
    table = {}
    for name in names:
        root = os.path.join(dataset_dir(assignment, name), "env", "scenarios")
        total = {"results": 0, "folded": 0, "chars_in": 0, "chars_out": 0, "seconds": 0.0, "lossless": True}
        for scenario in sorted(os.listdir(root)):
            cache = content.ContentCache()
            base = os.path.join(root, scenario)
            for folder, _, files in sorted(os.walk(base)):
                for file in sorted(files):
                    path = os.path.join(folder, file)
                    with open(path, encoding="utf-8", errors="replace") as handle:
                        lines = handle.read().splitlines()
                    text = "\n".join("%d\t%s" % (n, line) for n, line in enumerate(lines, 1))
                    shown = cache.process(os.path.relpath(path, base), text)
                    if shown is not text:      # expand the fold from its base and compare with the file
                        total["lossless"] &= content.expand(shown, cache.seen[cache.last_base]) == lines
            for key in ("results", "folded", "chars_in", "chars_out", "seconds"):
                total[key] += cache.stats[key]
        table[name] = total
    return table


def offline_tables(sweep, study, replayed):
    lines = ["## Offline analyses (no model calls)", "", "### MinHash estimator", "",
             "%d task/history pairs of `tickets`: mean absolute error of the 128-hash estimate %.3f, largest %.3f. "
             "Across 20 other hash seeds, the estimate put a pair on the other side of a 0.65 threshold than its exact "
             "Jaccard in %d of %d decisions on pairs with exact Jaccard between 0.45 and 0.85."
             % (study["pairs"], study["mean_abs_error"], study["max_abs_error"], study["threshold_flips"], study["threshold_trials"]),
             "", "### Reuse policy replay", "",
             "Declined tasks enter the index with the live baseline agent's verified answer where one exists "
             "(column \"Agent answers\"); with 0 the replay indexes history and verified reuses only.", "",
             "| Dataset | Tasks | Duplicates | Hard negatives | Agent answers | Reused | Wrong reuses | Lookup (ms/task) |",
             "|---|--:|--:|--:|--:|--:|--:|--:|"]
    for name, entry in sweep.items():
        p = entry["policy"]
        lines.append("| %s | %d | %d | %d | %d | %d | %d | %.2f |" % (
            name, p["tasks"], entry["duplicates"], entry["hard_negatives"], entry["agent_answers"],
            p["reused"], p["wrong"], 1000 * p["seconds"] / p["tasks"]))
    lines += ["", "### Threshold sweep (correct reuses / wrong reuses)", "",
              "| Dataset | Mode | " + " | ".join("%.2f" % t for t in (0.3, 0.5, 0.6, 0.7, 0.9)) + " |", "|---|---|" + "--:|" * 5]
    for name, entry in sweep.items():
        for mode, title in (("similarity", "similarity only"), ("validated", "similarity + field validation")):
            cells = ["%d / %d" % (entry[mode]["correct"][entry["grid"].index(t)], entry[mode]["wrong"][entry["grid"].index(t)])
                     for t in (0.3, 0.5, 0.6, 0.7, 0.9)]
            lines.append("| %s | %s | %s |" % (name, title, " | ".join(cells)))
    lines += ["", "### Content replay (every scenario file read once, in name order)", "",
              "| Dataset | Files | Folded | Characters before | Characters after | Saved | Every fold expands to the original "
              "| Processing (ms/file) |", "|---|--:|--:|--:|--:|--:|---|--:|"]
    for name, t in replayed.items():
        lines.append("| %s | %d | %d | %s | %s | %.1f %% | %s | %.1f |" % (
            name, t["results"], t["folded"], format(t["chars_in"], ","), format(t["chars_out"], ","),
            100.0 * (1 - t["chars_out"] / t["chars_in"]), "yes" if t["lossless"] else "NO", 1000 * t["seconds"] / t["results"]))
    return lines


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def _axes(ax, title, ylabel=None):
    ax.set_title(title, loc="left", fontsize=10, color=INK, pad=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=MUTED)


def figures(out, summary, sweep, study):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = os.path.join(out, "figures")
    os.makedirs(folder, exist_ok=True)

    if summary:
        datasets = list(dict.fromkeys(r["dataset"] for r in summary))
        configs = [c for c in CONFIGS if any(r["config"] == c for r in summary)]
        cell = {(r["dataset"], r["config"]): r for r in summary}
        panels = [("accuracy", "Verified accuracy", "% of tasks", False), ("input_tokens", "Input tokens", "% of baseline", True),
                  ("tool_calls", "Tool calls", "% of baseline", True), ("seconds", "Completion time", "% of baseline", True)]
        fig, grid = plt.subplots(2, 2, figsize=(11, 6.4))
        for ax, (field, title, unit, relative) in zip(grid.flat, panels):
            width = 0.8 / len(configs)
            for k, config in enumerate(configs):
                values = [versus_baseline(summary, cell[(d, config)], field) if relative else cell[(d, config)][field]
                          for d in datasets]
                ax.bar([i + (k - (len(configs) - 1) / 2) * width for i in range(len(datasets))], values,
                       width * 0.86, color=COLORS[config], label=LABELS[config])
            ax.set_xticks(range(len(datasets)))
            ax.set_xticklabels(datasets)
            _axes(ax, title, unit)
        handles, labels = grid[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, fontsize=8, ncol=4, loc="upper left", bbox_to_anchor=(0.04, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(os.path.join(folder, "performance_by_dataset.png"), dpi=170)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        marks = {"task": "o", "content": "s", "both": "^"}
        for config in [c for c in configs if c != "baseline"]:
            xs = [100 - versus_baseline(summary, cell[(d, config)], "input_tokens") for d in datasets]
            ys = [cell[(d, config)]["accuracy"] - cell[(d, "baseline")]["accuracy"] for d in datasets]
            ax.scatter(xs, ys, s=46, marker=marks[config], color=COLORS[config], edgecolor="white", linewidth=1.2,
                       label=LABELS[config], zorder=3)
            for x, y, d in zip(xs, ys, datasets):
                ax.annotate(d, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=6.5, color=MUTED)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xlabel("Input tokens saved against baseline (%)", fontsize=8, color=MUTED)
        _axes(ax, "Efficiency against correctness, one point per dataset", "Accuracy change (percentage points)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(folder, "efficiency_vs_correctness.png"), dpi=170)
        plt.close(fig)

        both = [cell[(d, "both")] for d in datasets if (d, "both") in cell]
        overhead = [max(r["lookup_seconds"] + r["content_seconds"], 1e-3) for r in both]
        saved = [max(cell[(r["dataset"], "baseline")]["seconds"] - r["seconds"], 1e-3) for r in both]
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        rows = range(len(both))
        ax.barh([i + 0.2 for i in rows], saved, 0.36, color=COLORS["both"], label="Time saved against baseline")
        ax.barh([i - 0.2 for i in rows], overhead, 0.36, color=COLORS["baseline"], label="MinHash overhead (index, lookup, folding)")
        ax.set_yticks(list(rows))
        ax.set_yticklabels([r["dataset"] for r in both])
        ax.set_xscale("log")
        ax.set_xlabel("Seconds over the whole dataset (log scale)", fontsize=8, color=MUTED)
        _axes(ax, "Overhead against savings, both mechanisms on")
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles[::-1], labels[::-1], frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.04, 1.0), ncol=2)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(os.path.join(folder, "overhead_vs_savings.png"), dpi=170)
        plt.close(fig)

    names = list(sweep)
    columns = math.ceil(len(names) / 2)
    fig, grid = plt.subplots(2, columns, figsize=(2.7 * columns, 5.6), sharex=True, squeeze=False)
    for ax, name in zip(grid.flat, names):
        entry = sweep[name]
        for mode, color, title in (("similarity", COLORS["content"], "similarity only"),
                                   ("validated", COLORS["task"], "similarity + field validation")):
            ax.plot(entry["grid"], entry[mode]["correct"], color=color, linewidth=2, label="correct reuses, " + title)
            ax.plot(entry["grid"], entry[mode]["wrong"], color=color, linewidth=2, linestyle=(0, (2, 2)),
                    label="wrong reuses, " + title)
        ax.axhline(entry["duplicates"], color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_xticks([0, 0.5, 1])
        _axes(ax, "%s (%d duplicates)" % (name, entry["duplicates"]), "tasks")
    for ax in grid.flat[len(names):]:
        ax.set_visible(False)
    for ax in grid[-1]:
        ax.set_xlabel("Jaccard threshold", fontsize=8, color=MUTED)
    handles, labels = grid.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(0.02, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(folder, "threshold_sweep.png"), dpi=170)
    plt.close(fig)

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9))
    left.plot([0, 1], [0, 1], color=MUTED, linewidth=0.8)
    xs = [i / 100 for i in range(101)]
    band = [2 * math.sqrt(x * (1 - x) / 128) for x in xs]
    left.fill_between(xs, [x - b for x, b in zip(xs, band)], [x + b for x, b in zip(xs, band)], color=GRID, linewidth=0)
    left.scatter(study["exact"], study["estimated"], s=9, color=COLORS["task"], alpha=0.55, linewidth=0)
    left.set_xlabel("Exact Jaccard of the shingle sets", fontsize=8, color=MUTED)
    _axes(left, "128-hash estimate against exact Jaccard (band: two standard errors)", "MinHash estimate")
    for (key, color) in (("64x2", COLORS["task"]), ("32x4", COLORS["content"])):
        bands, rows = (int(v) for v in key.split("x"))
        right.plot(xs, [1 - (1 - x ** rows) ** bands for x in xs], color=color, linewidth=2,
                   label="%d bands of %d rows (%s)" % (bands, rows, "tasks" if bands == 64 else "content"))
        points = [((int(b) + 0.5) / 10, hit / n) for b, (hit, n) in study["lsh"][key].items() if n >= 5]
        right.scatter([p[0] for p in points], [p[1] for p in points], s=30, color=color, edgecolor="white", linewidth=1.2, zorder=3)
    right.set_xlabel("Jaccard similarity", fontsize=8, color=MUTED)
    _axes(right, "LSH: chance a pair is retrieved (curve: theory, dots: measured)", "share of pairs retrieved")
    right.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "minhash_estimator.png"), dpi=170)
    plt.close(fig)


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--assignment", default=os.path.join(here, "..", "Assignment2_COMP_580"))
    parser.add_argument("--results", default=os.path.join(here, "results"))
    parser.add_argument("--out", default=None, help="defaults to the results folder")
    parser.add_argument("--skip-live", action="store_true")
    args = parser.parse_args(argv)
    args.assignment, out = os.path.abspath(args.assignment), args.out or args.results
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, args.assignment)

    runs = {} if args.skip_live else load_results(args.results)
    summary = summarize(runs) if runs else []
    lines, totals = live_tables(summary) if summary else ([], {})
    available = [n for n in RECORD + CORPUS if os.path.isdir(dataset_dir(args.assignment, n))]
    sweep = threshold_sweep(args.assignment, available, runs)
    study = estimator_study(args.assignment)
    replayed = content_replay(args.assignment, [n for n in available if n in CORPUS])
    lines += [""] + offline_tables(sweep, study, replayed)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write("# Results\n\n" + "\n".join(lines) + "\n")
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump({"live": summary, "totals": totals, "sweep": sweep, "content_replay": replayed,
                   "estimator": {k: v for k, v in study.items() if k not in ("exact", "estimated")}}, handle, indent=1)
    figures(out, summary, sweep, study)
    print("\n".join(lines))
    print("\nwrote %s and %s" % (os.path.join(out, "summary.md"), os.path.join(out, "figures")))


if __name__ == "__main__":
    main()
