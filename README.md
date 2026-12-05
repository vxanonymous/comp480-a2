# COMP 480/580 Assignment 2: MinHash for Efficient Agent Trajectories

Vinh Nguyen (vtn6)

Three files implement the assignment. The harness, datasets and verifiers are used as provided.

| File | What it does |
|---|---|
| `minhash.py` | Three-word shingles, 128-function MinHash signatures, the Jaccard estimator and banded LSH. Standard library only. |
| `policy.py` | Task-level reuse. LSH search, then the validation rule each dataset publishes in `INSTRUCTIONS.md`, then a similarity threshold where the fields alone cannot decide. |
| `content.py` | Content-level reuse. A near-duplicate tool result is replaced by a reference to the earlier result plus the exact lines that differ. Every fold is expanded again and compared with the original before it is used. |
| `run_experiments.py` | Runs the four configurations with the unmodified Spartacus harness and grades each answer with the dataset's own `verify.py`. |
| `analyze.py` | Tables and figures from the run, plus the analyses that need no model calls. |
| `calibrate.py` | Sets the two similarity thresholds on regenerated variants of tickets and bugs. |
| `test_reuse.py` | Unit tests. |

## Setup

Python 3.9 or newer. The runner needs nothing beyond the standard library; the figures need `matplotlib`.

Clone the two provided repositories next to this one:

```sh
git clone https://github.com/sahiljoshi515/Assignment2_COMP_580
git clone https://github.com/sahiljoshi515/Spartacus
export GEMINI_API_KEY=...        # or put it in ~/.config/spartacus/env
```

```text
parent/
  Assignment2_COMP_580/
  Spartacus/
  comp480-a2/        <- this repository
```

## Reproduce

```sh
cd comp480-a2
python -m unittest test_reuse -v          # 13 unit tests, no API calls
python calibrate.py                       # threshold calibration on regenerated data, about 2 minutes
python run_experiments.py --workers 12    # 8 datasets x 4 configurations, gemini-3.5-flash-lite
python analyze.py                         # results/summary.md and results/figures/*.png
```

`run_experiments.py` appends one JSON line per task to `results/<dataset>.<config>.jsonl` and
skips tasks that are already there, so an interrupted run continues where it stopped. Useful flags:
`--limit N` (first N tasks of each dataset), `--datasets a,b`, `--configs baseline,task,content,both`,
`--assignment PATH`, `--spartacus PATH`.

Datasets evaluated: `tickets`, `bugs`, `docs`, `citations`, `hosts`, `configs`, `code`, `logs`.

## Fixed settings

Model `gemini-3.5-flash-lite`, the same one-sentence task prompt for every task and configuration,
at most 30 agent turns, sub-agents off, MinHash seed 0. The harness sets the sampling temperature
(0.4) and offers no seed, so two runs of the same agent can differ slightly.

## What the code may read

`policy.py`, `content.py` and `run_experiments.py` read `env/` only. Nothing in this repository
opens `hidden/`. Grading goes through `verify.py`, and a task enters the reuse index only after
its answer passes. `analyze.py` and `calibrate.py` also read each dataset's `MANIFEST.json` for
the published counts of duplicates and hard negatives.
