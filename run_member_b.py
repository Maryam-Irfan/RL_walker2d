#!/usr/bin/env python3
"""
MEMBER B MASTER RUNNER
======================
One command runs the whole on-policy module end to end:

    python run_member_b.py

Stages, in order:

    1. PPO  on Walker2d-v4, seeds 1, 2, 3            300,000 steps each
    2. A2C  on Walker2d-v4, seeds 1, 2               300,000 steps each
    3. PPO  on Hopper-v4,   seeds 1, 2               200,000 steps each
    4. A2C  on Hopper-v4,   seeds 1, 2               200,000 steps each
    5. Ablation: PPO without observation normalisation, Walker2d, seed 1
    6. Random-policy baseline, 50 episodes per environment
    7. Robustness on every best.pt, 20 episodes per setting, no retraining
    8. Best-policy .mp4 videos for Walker2d and Hopper
    9. Publish runs to results/ in the integration-contract format
   10. All Member B figures and the two integrated four-algorithm figures

Every stage is resumable: a run that already wrote DONE.json is skipped, so the
script can be re-launched after a Kaggle session times out and it will carry on
where it stopped.

Useful options

    --quick                 tiny budgets, for checking the pipeline end to end
    --only train            run one stage group (train | baseline | robustness
                            | videos | publish | figures), repeatable
    --skip videos           skip a stage group, repeatable
    --steps-walker2d N      override the Walker2d budget
    --steps-hopper N        override the Hopper budget
    --device cpu|cuda       PPO and A2C are CPU-bound here; cpu is usually faster
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# MuJoCo chooses its OpenGL backend when the first rendering context is made.
# Setting a default here, before gymnasium is imported anywhere, lets the video
# stage work on a headless Kaggle or Colab machine.
os.environ.setdefault("MUJOCO_GL", "egl")

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

# Output roots. These defaults are the layout actually committed to the
# repository, so a bare `python run_member_b.py` reproduces the submitted tree
# in place. Videos sit directly in OUT, and the figures go to
# figures/member_b_figures/ next to Member A's figures, because both members'
# plots are read from figures/ for the report.
# All three can be pointed elsewhere (--out-root, --figs-root, --results-root),
# which is how a pipeline check avoids touching the committed outputs.
OUT = REPO / "outputs"
RUNS_DIR = OUT / "runs"
TB_DIR = OUT / "tensorboard"
VIDEO_DIR = OUT
ROBUST_DIR = OUT / "robustness"
FIGS_DIR = REPO / "figures" / "member_b_figures"
RESULTS_DIR = REPO / "results"


def set_roots(out_root, results_root, figs_root=None):
    """Point every output directory at a different root."""
    global OUT, RUNS_DIR, TB_DIR, VIDEO_DIR, ROBUST_DIR, FIGS_DIR, RESULTS_DIR
    OUT = Path(out_root)
    RUNS_DIR = OUT / "runs"
    TB_DIR = OUT / "tensorboard"
    VIDEO_DIR = OUT
    ROBUST_DIR = OUT / "robustness"
    FIGS_DIR = Path(figs_root) if figs_root else OUT / "figures"
    RESULTS_DIR = Path(results_root)

WALKER_STEPS = 300_000
HOPPER_STEPS = 200_000

STAGES = ["train", "baseline", "robustness", "videos", "publish", "figures"]


def build_queue(walker_steps, hopper_steps):
    """The run plan from the project's methodology section.

    Returns dicts of training arguments, in the order they should be launched.
    """
    return [
        # --- 1. PPO on Walker2d, three seeds (the main comparison) ---
        *[{"algo": "ppo", "env": "walker2d", "seed": s, "steps": walker_steps}
          for s in (1, 2, 3)],
        # --- 2. A2C on Walker2d, two seeds (PPO without clipping) ---
        *[{"algo": "a2c", "env": "walker2d", "seed": s, "steps": walker_steps}
          for s in (1, 2)],
        # --- 3. PPO on Hopper, two seeds (cross-environment check) ---
        *[{"algo": "ppo", "env": "hopper", "seed": s, "steps": hopper_steps}
          for s in (1, 2)],
        # --- 4. A2C on Hopper, two seeds ---
        *[{"algo": "a2c", "env": "hopper", "seed": s, "steps": hopper_steps}
          for s in (1, 2)],
        # --- 5. Ablation: the same PPO configuration without obs normalisation ---
        {"algo": "ppo", "env": "walker2d", "seed": 1, "steps": walker_steps,
         "tag": "noobsnorm", "obs_norm": False},
    ]


def header(text):
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78, flush=True)


# ============================================================================
# STAGES
# ============================================================================
def stage_train(queue, device, threads, platform, tensorboard=True):
    from src.onpolicy import train, build_parser, apply_algo_defaults, run_name

    header(f"STAGE 1-5  TRAINING ({len(queue)} runs)")
    done, skipped = 0, 0
    for spec in queue:
        name = run_name(spec["algo"], spec["env"], spec["seed"], spec.get("tag", ""))
        if (RUNS_DIR / name / "DONE.json").exists():
            print(f"[{name}] already DONE, skipping")
            skipped += 1
            continue

        argv = ["--algo", spec["algo"], "--env", spec["env"],
                "--seed", str(spec["seed"]), "--steps", str(spec["steps"]),
                "--out-root", str(RUNS_DIR), "--device", device,
                "--threads", str(threads), "--platform", platform,
                "--tensorboard", str(TB_DIR) if tensorboard else ""]
        if spec.get("tag"):
            argv += ["--tag", spec["tag"]]
        if spec.get("obs_norm") is False:
            argv += ["--no-obs-norm"]

        args = apply_algo_defaults(build_parser().parse_args(argv))
        t0 = time.time()
        train(args)
        print(f"  -> {name} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
        done += 1
    print(f"\nTraining: {done} run(s) completed, {skipped} already done.")


def stage_baseline(episodes=50):
    from src.evaluation import random_baseline

    header("STAGE 6  RANDOM-POLICY BASELINE")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for env_key in ("walker2d", "hopper"):
        path = RESULTS_DIR / f"random_{env_key}.json"
        if path.exists():
            stats = json.load(open(path))
            print(f"  {env_key}: already measured "
                  f"({stats['return_mean']:.1f} ± {stats['return_std']:.1f})")
            continue
        stats = random_baseline(env_key, episodes=episodes, out_path=path)
        print(f"  {env_key}: return {stats['return_mean']:.1f} ± {stats['return_std']:.1f}, "
              f"episode length {stats['length_mean']:.1f} over {episodes} episodes")


def stage_robustness(episodes=20, device="cpu"):
    from src.robustness import evaluate_checkpoints

    header("STAGE 7  ROBUSTNESS (no retraining)")
    if not RUNS_DIR.exists() or not any(RUNS_DIR.glob("*/best.pt")):
        print("  no checkpoints yet, skipping")
        return
    evaluate_checkpoints(RUNS_DIR, ROBUST_DIR, episodes=episodes, device=device)


def stage_videos(episodes=1, device="cpu"):
    from src.evaluation import record_video

    header("STAGE 8  BEST-POLICY VIDEOS")
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    # The best PPO seed per environment, chosen by the checkpoint's own
    # evaluation return, plus the best A2C seed for a visual comparison.
    import torch

    best = {}
    for ckpt_path in sorted(RUNS_DIR.glob("*/best.pt")):
        name = ckpt_path.parent.name
        if "noobsnorm" in name:
            continue
        try:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except Exception as exc:
            print(f"  could not read {name}: {exc}")
            continue
        key = (ck.get("algo"), ck.get("env_id", "").split("-")[0].lower())
        if key not in best or ck.get("eval_return", -1e9) > best[key][1]:
            best[key] = (ckpt_path, ck.get("eval_return", float("nan")))

    if not best:
        print("  no checkpoints yet, skipping")
        return
    for (algo, env), (path, ret) in sorted(best.items()):
        print(f"  {algo} on {env}: {path.parent.name} (eval return {ret:.1f})")
        record_video(path, VIDEO_DIR, episodes=episodes, device=device)


def stage_publish():
    from src.contract import publish_all

    header("STAGE 9  PUBLISH TO results/ (integration contract)")
    publish_all(RUNS_DIR, ROBUST_DIR, RESULTS_DIR)


def stage_figures():
    from src.plots import build_all

    header("STAGE 10  FIGURES AND TABLES")
    build_all(RUNS_DIR, RESULTS_DIR, ROBUST_DIR, FIGS_DIR)


# ============================================================================
# MAIN
# ============================================================================
def main():
    p = argparse.ArgumentParser(
        description="Run Member B's complete on-policy pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--quick", action="store_true",
                   help="tiny budgets, to check the pipeline end to end")
    p.add_argument("--only", action="append", choices=STAGES, default=None,
                   help="run only this stage group (repeatable)")
    p.add_argument("--skip", action="append", choices=STAGES, default=None,
                   help="skip this stage group (repeatable)")
    p.add_argument("--steps-walker2d", type=int, default=WALKER_STEPS)
    p.add_argument("--steps-hopper", type=int, default=HOPPER_STEPS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--platform", default="kaggle")
    p.add_argument("--baseline-episodes", type=int, default=50)
    p.add_argument("--robustness-episodes", type=int, default=20)
    p.add_argument("--video-episodes", type=int, default=1)
    p.add_argument("--no-tensorboard", action="store_true")
    p.add_argument("--out-root", default=str(OUT),
                   help="where runs, tensorboard logs, videos and robustness go")
    p.add_argument("--figs-root", default=None,
                   help="where figures and tables go "
                        "(default figures/member_b_figures/, or <out-root>/figures "
                        "when --out-root is given)")
    p.add_argument("--results-root", default=str(RESULTS_DIR),
                   help="shared results/ folder used by the integration contract")
    args = p.parse_args()

    set_roots(args.out_root, args.results_root, args.figs_root)

    walker_steps, hopper_steps = args.steps_walker2d, args.steps_hopper
    baseline_eps = args.baseline_episodes
    robust_eps = args.robustness_episodes
    if args.quick:
        walker_steps, hopper_steps = 15_000, 10_000
        baseline_eps, robust_eps = 5, 3
        print("QUICK MODE: tiny budgets, for a pipeline check only. "
              "These numbers must NOT go in the report.")

    stages = args.only if args.only else [s for s in STAGES
                                          if s not in (args.skip or [])]

    for d in (RUNS_DIR, TB_DIR, VIDEO_DIR, ROBUST_DIR, FIGS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    queue = build_queue(walker_steps, hopper_steps)
    print(f"Member B pipeline. Output root: {OUT}")
    print(f"Stages: {', '.join(stages)}")
    print(f"Budgets: Walker2d {walker_steps:,} steps, Hopper {hopper_steps:,} steps")

    if "train" in stages:
        stage_train(queue, args.device, args.threads, args.platform,
                    tensorboard=not args.no_tensorboard)
    if "baseline" in stages:
        stage_baseline(episodes=baseline_eps)
    if "robustness" in stages:
        stage_robustness(episodes=robust_eps, device=args.device)
    if "videos" in stages:
        stage_videos(episodes=args.video_episodes, device=args.device)
    if "publish" in stages:
        stage_publish()
    if "figures" in stages:
        stage_figures()

    header(f"PIPELINE FINISHED in {(time.time() - t0) / 60:.1f} min")
    print(f"  runs        {RUNS_DIR}")
    print(f"  tensorboard {TB_DIR}")
    print(f"  videos      {VIDEO_DIR}")
    print(f"  robustness  {ROBUST_DIR}")
    print(f"  figures     {FIGS_DIR}")
    print(f"  published   {RESULTS_DIR}")


if __name__ == "__main__":
    main()
