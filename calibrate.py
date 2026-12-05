"""Choose the similarity thresholds on regenerated data, away from the provided tasks.

tickets and bugs are the two datasets whose INSTRUCTIONS.md calls the validation
fields "necessary, not sufficient", so a Jaccard threshold has to separate a lightly
edited duplicate from a different item with the same fields. This script builds
variants of both datasets with the provided generators (other seeds and duplicate
rates), replays the policy at each threshold with field validation on, and counts
correct and wrong reuses with the dataset's own verifier.

    python calibrate.py                       # 16 variants per dataset, a few minutes

The variants are written to a temporary folder; the assignment repository is not
touched and hidden/ is read only by verify.py.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

from analyze import dataset_dir, replay

SEEDS = range(101, 109)
DUP_RATES = (0.40, 0.75)
GRID = (0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80)


def build_variants(assignment, name, root):
    """Generate the variants under root/assignment2/datasets/, beside a copy of the shared modules."""
    target = os.path.join(root, "assignment2", "datasets")
    source = os.path.join(assignment, "assignment2", "datasets")
    os.makedirs(target, exist_ok=True)
    for module in ("__init__.py", "common.py", "corpus.py"):
        shutil.copy(os.path.join(source, module), target)
    open(os.path.join(root, "assignment2", "__init__.py"), "a").close()
    folders = []
    for seed in SEEDS:
        for rate in DUP_RATES:
            out = os.path.join(target, "%s-s%d-d%02d" % (name, seed, round(rate * 100)))
            subprocess.run([sys.executable, os.path.join(dataset_dir(assignment, name), "generate.py"), "--seed", str(seed),
                            "--dup-rate", str(rate), "--out", out], check=True, capture_output=True, cwd=assignment)
            shutil.copy(os.path.join(dataset_dir(assignment, name), "verify.py"), out)
            folders.append(out)
    return folders


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--assignment", default=os.path.join(here, "..", "Assignment2_COMP_580"))
    args = parser.parse_args(argv)
    assignment = os.path.abspath(args.assignment)
    root = tempfile.mkdtemp(prefix="a2-calibrate-")
    sys.path.insert(0, root)                    # verify.py imports assignment2.datasets.common from here
    try:
        for name in ("tickets", "bugs"):
            folders = build_variants(assignment, name, root)
            print("\n%s: %d variants (seeds %d-%d, duplicate rates %s)" % (
                name, len(folders), SEEDS[0], SEEDS[-1], ", ".join("%.2f" % r for r in DUP_RATES)))
            stats = [json.load(open(os.path.join(folder, "MANIFEST.json"), encoding="utf-8"))["similarity"] for folder in folders]
            print("  generator's own statistics (MANIFEST.json): same fields but a different item, Jaccard up to %.2f; "
                  "edited duplicates from %.2f; paraphrased duplicates up to %.2f" % (
                      max(s["confusable"]["max"] for s in stats if s["confusable"]["n"]),
                      min(s["edit"]["min"] for s in stats if s["edit"]["n"]),
                      max(s["paraphrase"]["max"] for s in stats if s["paraphrase"]["n"])))
            print("  threshold   tasks   correct reuses   wrong reuses")
            for threshold in GRID:
                runs = [replay(folder, threshold=threshold, trust_key=False) for folder in folders]
                print("  %9.2f   %5d   %14d   %12d" % (threshold, sum(r["tasks"] for r in runs),
                                                       sum(r["reused"] - r["wrong"] for r in runs), sum(r["wrong"] for r in runs)))
            runs = [replay(folder) for folder in folders]
            print("  shipped policy: %d reuses, %d wrong, on %d tasks" % (
                sum(r["reused"] for r in runs), sum(r["wrong"] for r in runs), sum(r["tasks"] for r in runs)))
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
