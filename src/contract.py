"""
INTEGRATION-CONTRACT EXPORT
===========================
Member B's runs live in `outputs_member_b/runs/<algo>_<env>_seed<seed>/`.
The project's integration contract (README section 7) instead names
`results/<algo>_<env>_s<seed>/`, and Member A's analysis notebook matches run
folders with a regular expression that requires the `_s<seed>` form.

This module copies each finished run into `results/` under the contract name,
so:

  * Member B keeps the output layout the module was written around, and
  * Member A's `A3_analysis.ipynb` and `A2_robustness.ipynb` pick up PPO and A2C
    runs automatically, with no edit to either member's code.

Only the contract files are published (`config.json`, `train.csv`, `eval.csv`,
`updates.csv`, `best.pt`, `DONE.json`). The ablation run is published under its
tag, exactly as Member A publishes the learning-rate sweep.
"""

import json
import re
import shutil
from pathlib import Path

CONTRACT_FILES = ["config.json", "train.csv", "eval.csv", "updates.csv",
                  "best.pt", "DONE.json"]

RUN_RE = re.compile(
    r"^(?P<algo>ppo|a2c)_(?P<env>walker2d|hopper)(?:_(?P<tag>[a-z0-9.\-]+))?"
    r"_seed(?P<seed>\d+)$"
)


def contract_name(algo, env, seed, tag=""):
    """The contract's folder name: lower case, `_s<seed>` suffix."""
    return f"{algo}_{env}{'_' + tag if tag else ''}_s{seed}"


def publish_runs(runs_root="outputs_member_b/runs", results_root="results",
                 require_done=True, verbose=True):
    """Copy every finished Member B run into results/ under its contract name.

    Returns the list of (source, destination) pairs that were published.
    """
    runs_root, results_root = Path(runs_root), Path(results_root)
    results_root.mkdir(parents=True, exist_ok=True)
    published = []

    if not runs_root.exists():
        print(f"No runs directory at {runs_root}")
        return published

    for src in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        m = RUN_RE.match(src.name)
        if not m:
            continue
        if require_done and not (src / "DONE.json").exists():
            if verbose:
                print(f"  skip {src.name}: not finished")
            continue
        dst = results_root / contract_name(m["algo"], m["env"], m["seed"], m["tag"] or "")
        dst.mkdir(parents=True, exist_ok=True)
        for fname in CONTRACT_FILES:
            if (src / fname).exists():
                shutil.copy2(src / fname, dst / fname)
        # Record where the copy came from, so the provenance is not lost.
        cfg_path = dst / "config.json"
        if cfg_path.exists():
            cfg = json.load(open(cfg_path))
            cfg["published_from"] = str(src)
            cfg["contract_run_name"] = dst.name
            json.dump(cfg, open(cfg_path, "w"), indent=2)
        published.append((str(src), str(dst)))
        if verbose:
            print(f"  {src.name}  ->  results/{dst.name}")

    return published


def publish_robustness(robustness_dir="outputs_member_b/robustness",
                       results_root="results", verbose=True):
    """Copy the per-algorithm robustness CSVs into results/.

    The contract names them `results/robustness_{algo}_{env}.csv`, which is
    exactly the file name `src/robustness.py` already writes.
    """
    robustness_dir, results_root = Path(robustness_dir), Path(results_root)
    results_root.mkdir(parents=True, exist_ok=True)
    copied = []
    if not robustness_dir.exists():
        return copied
    for src in sorted(robustness_dir.glob("robustness_*.csv")):
        if src.name == "robustness_raw.csv":
            continue
        dst = results_root / src.name
        shutil.copy2(src, dst)
        copied.append(str(dst))
        if verbose:
            print(f"  {src.name}  ->  results/{src.name}")
    return copied


def publish_all(runs_root="outputs_member_b/runs",
                robustness_dir="outputs_member_b/robustness",
                results_root="results", verbose=True):
    print("Publishing Member B runs to the shared results/ folder:")
    runs = publish_runs(runs_root, results_root, verbose=verbose)
    rob = publish_robustness(robustness_dir, results_root, verbose=verbose)
    print(f"Published {len(runs)} run(s) and {len(rob)} robustness file(s).")
    return runs, rob


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Publish Member B runs to results/.")
    p.add_argument("--runs-root", default="outputs_member_b/runs")
    p.add_argument("--robustness-dir", default="outputs_member_b/robustness")
    p.add_argument("--results-root", default="results")
    args = p.parse_args()
    publish_all(args.runs_root, args.robustness_dir, args.results_root)
