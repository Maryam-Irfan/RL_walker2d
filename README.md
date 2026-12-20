# Off-Policy vs On-Policy Actor-Critic Methods on MuJoCo Walker2d

**CS-368 Reinforcement Learning, Semester Project (Fall 2026)**

This project compares four actor-critic algorithms on the MuJoCo **Walker2d** locomotion task.
It then checks whether the ranking holds on the simpler **Hopper** task.

- **Off-policy:** SAC and TD3
- **On-policy:** PPO and A2C
- **Baseline:** a uniformly random policy

All algorithms are implemented from scratch in PyTorch.

---

## Table of contents

1. [Team and module ownership](#1-team-and-module-ownership)
2. [Problem description](#2-problem-description)
3. [Algorithms](#3-algorithms)
4. [Repository structure](#4-repository-structure)
5. [Setup](#5-setup)
6. [How to run](#6-how-to-run)
7. [Output format (integration contract)](#7-output-format-integration-contract)
8. [Experimental protocol](#8-experimental-protocol)
9. [Hyperparameters](#9-hyperparameters)
10. [Reproducing the report results](#10-reproducing-the-report-results)
11. [Results](#11-results)
12. [Correctness checks](#12-correctness-checks)
13. [Git workflow](#13-git-workflow)
14. [Troubleshooting](#14-troubleshooting)
15. [References](#15-references)

---

## 1. Team and module ownership

The project is split into two independent modules. Each member implements, trains, evaluates and documents
their own algorithms. The modules share no code; they only share the output format in
[Section 7](#7-output-format-integration-contract).

| Member | Name | Module | Algorithms | Notebooks |
|---|---|---|---|---|
| A | Maryam Irfan | Off-policy | SAC, TD3 | `A1`–`A4` |
| B | Alisha Siddiqui | On-policy and final comparison | PPO, A2C, random baseline | `B1`–`B5` |

A full contributions note is included in the report.

---

## 2. Problem description

The agent controls a simulated robot by applying joint torques. It must move forward as fast as
possible without falling. Both environments come from the Gymnasium MuJoCo suite.

| Property | Walker2d (main) | Hopper (comparison) |
|---|---|---|
| Robot | 2D biped: torso and two legs | 2D one-legged hopper |
| Observation space | 17-dim, continuous | 11-dim, continuous |
| Action space | 6-dim, continuous in [-1, 1] | 3-dim, continuous in [-1, 1] |
| Reward per step | healthy bonus + forward velocity − control cost | same structure |
| Termination | the robot falls (torso height or angle out of range) | same |
| Truncation | 1,000 steps | 1,000 steps |

**Why Walker2d is hard**

- It is unstable: a random policy falls within a few dozen steps.
- Agents can get stuck in local optima, such as hopping on one leg.
- Continuous actions rule out DQN and Double DQN.
- Results vary strongly across random seeds.

**Why Hopper is the second task.** It has the same reward structure and termination rules but half the
action dimensions. Running the same algorithms on it shows how each one scales with problem complexity.

---

## 3. Algorithms

| Algorithm | Family | Policy | What makes it different |
|---|---|---|---|
| **SAC** | Off-policy | Stochastic | Maximizes reward plus policy entropy; twin critics; automatic temperature α |
| **TD3** | Off-policy | Deterministic | Twin critics, delayed policy updates, target-action smoothing |
| **PPO** | On-policy | Stochastic | Clipped policy update, several epochs per rollout, GAE advantages |
| **A2C** | On-policy | Stochastic | Single update per rollout using the advantage, no clipping |
| Random | Baseline | Uniform | Lower reference for reward maximization |

The two pairs each differ by one idea:

- **SAC vs TD3** isolates the effect of the entropy term.
- **PPO vs A2C** isolates the effect of clipping.

The **best algorithm** is the one with the highest mean final evaluation return on Walker2d across seeds.
Every algorithm also runs on Hopper, so the Walker2d-vs-Hopper comparison is available whichever one wins.

---

## 4. Repository structure

```text
RL_walker2d/
├── README.md                                    # this file: setup, commands, results
├── AlishaSiddiqui_MaryamIrfan_Project_Report.pdf   # the final report
├── requirements.txt
├── .gitignore
├── run_member_b.py                  # one command runs Member B's whole pipeline
├── src/                             # Member B's on-policy module
│   ├── onpolicy.py                  # PPO and A2C, from scratch in PyTorch
│   ├── checks_onpolicy.py           # correctness checks (run these first)
│   ├── evaluation.py                # random baseline, .mp4 recording
│   ├── robustness.py                # perturbed-dynamics evaluation
│   ├── contract.py                  # publishes runs into results/
│   └── plots.py                     # figures and summary tables
├── scripts/                         # Member A's off-policy module
│   ├── offpolicy.py                 # SAC and TD3, from scratch in PyTorch (training script)
│   └── speed_test_sac.py            # throughput check for the off-policy module
├── notebooks/
│   ├── A0_setup_local.ipynb         # environment install and speed test
│   ├── A1_train_offpolicy.ipynb     # SAC and TD3: Pendulum check, training queue
│   ├── A2_robustness.ipynb          # off-policy robustness
│   ├── A3_analysis.ipynb            # off-policy figures and tables
│   ├── A4_videos.ipynb              # off-policy policy videos (SAC vs TD3)
│   ├── B1_ppo.ipynb                 # PPO: checks, speed test, training
│   ├── B2_a2c.ipynb                 # A2C: training, PPO vs A2C
│   ├── B3_ablation_and_videos.ipynb # observation-normalisation ablation, videos
│   ├── B4_robustness_onpolicy.ipynb # on-policy robustness
│   ├── B5_final_comparison.ipynb    # reads every results folder, builds combined figures
│   └── B_PPO_A2C_output.ipynb       # the executed Kaggle run, with outputs kept
├── figures/                         # Member A's PNGs and tables for the report
│   ├── fig1_walker2d_algorithms.png ... fig7_robustness.png
│   ├── table_main_results.csv, table_robustness.csv, table_lr_sweep.csv, table_per_run.csv
│   └── member_b_figures/            # Member B's PNGs and tables for the report
│       ├── figB1_ppo_vs_a2c_walker2d.png   # PPO vs A2C, Walker2d (RQ4)
│       ├── figB1_ppo_vs_a2c_hopper.png     # PPO vs A2C, Hopper
│       ├── figB2_obs_norm_ablation.png     # observation-normalisation ablation
│       ├── figB3_ppo_diagnostics.png       # policy loss, value loss, KL, clip fraction
│       ├── figB4_robustness_onpolicy.png   # retention under perturbation (RQ7)
│       ├── figB5_all_algorithms_walker2d.png  # integrated, all four algorithms (RQ1, RQ2)
│       ├── figB6_walker2d_vs_hopper.png    # integrated, both environments (RQ6, RQ7)
│       ├── figB7_random_baseline.png       # random-policy reference
│       ├── table_combined_results.csv, table_onpolicy_results.csv
│       ├── table_robustness_onpolicy.csv, table_ablation.csv, table_per_run_member_b.csv
│       └── summary_member_b.md             # all Member B tables as Markdown
├── outputs/                         # Member B's run outputs (committed for submission)
│   ├── runs/<algo>_<env>_seed<n>/   # config.json, train.csv, updates.csv, eval.csv
│   ├── tensorboard/                 # SummaryWriter logs, one folder per run
│   ├── robustness/                  # robustness_<algo>_<env>.csv + robustness_raw.csv
│   ├── ppo_walker2d_s1-episode-0.mp4   # best PPO on Walker2d
│   ├── ppo_hopper_s1-episode-0.mp4     # best PPO on Hopper
│   ├── a2c_walker2d_s2-episode-0.mp4   # best A2C on Walker2d (stands still)
│   └── a2c_hopper_s2-episode-0.mp4     # best A2C on Hopper (stands still)
├── videos/                          # Member A's policy videos (from A4_videos.ipynb)
│   ├── walker2d_sac.mp4, walker2d_td3.mp4, hopper_sac.mp4, hopper_td3.mp4
│   └── walker2d_sac_vs_td3.mp4 / .gif   # side-by-side comparison
└── results/                         # shared integration folder (see section 7)
    └── <algo>_<env>_s<n>/           # Member A's runs, plus Member B's published copies
```

**Where Member A's code lives.** SAC and TD3 are implemented in `scripts/offpolicy.py`, a
standalone command-line script (one call trains one run). The same code also appears in
`notebooks/A1_train_offpolicy.ipynb`, whose training-script cell writes it to disk with
`%%writefile` so the notebook runs unchanged on Colab, Kaggle or a local PC; the two copies
are identical. A1 launches each run as a separate process of this script, which is how
several runs trained in parallel.

### Where each deliverable is

| Deliverable | Path |
|---|---|
| Final report (PDF) | `AlishaSiddiqui_MaryamIrfan_Project_Report.pdf` (repository root) |
| Member A's figures and tables | `figures/` |
| Member B's figures and tables | `figures/member_b_figures/` |
| Member A's code (SAC, TD3) | `scripts/offpolicy.py` (also inside `notebooks/A1_train_offpolicy.ipynb`) |
| Member A's policy videos (`.mp4`, `.gif`) | `videos/` |
| Member B's rollout videos (`.mp4`) | `outputs/` |
| Member B's training logs | `outputs/runs/` and `outputs/tensorboard/` |
| Robustness CSVs | `outputs/robustness/` |
| Member A's training logs | `results/` |
| Member A's robustness CSVs and training record | `results/robustness_{sac,td3}_{env}.csv`, `results/training_record.csv` |

**What is and is not committed.** The CSV logs, TensorBoard event files, figures, tables,
videos and the random-policy baselines (`results/random_walker2d.json`,
`results/random_hopper.json`) are all committed, so every number and figure in the report
can be traced to the run that produced it without re-training. Model checkpoints
(`best.pt`) are **not** committed - `.gitignore` excludes `*.pt` because they are large.
Robustness evaluation and video recording load a checkpoint, so reproducing those two
steps from a fresh clone requires running the training stage first
(see [Section 10](#10-reproducing-the-report-results)).

**Why Member B's runs appear in two places.** The module writes its runs to
`<out-root>/runs/<algo>_<env>_seed<n>/`, which for the committed results is
`outputs/runs/`. The integration contract in
[Section 7](#7-output-format-integration-contract) instead names
`results/<algo>_<env>_s<n>/`, and Member A's analysis notebook matches run folders with a
regular expression that requires the `_s<n>` form. `src/contract.py` copies each finished
run into `results/` under the contract name, so both conventions hold at once and neither
member has to edit the other's code. The master runner does this automatically.

---

## 5. Setup

### Option A: Google Colab through VS Code (recommended)

1. Install the **Colab** extension in VS Code.
2. Open a notebook, click **Select Kernel**, choose **Colab** and pick a runtime.
3. Mount Google Drive with the command palette entry **Colab: Mount Google Drive to Server...**.
   Run the cell it adds **before** anything else.

   The Colab runtime's disk is temporary, so results not saved to Drive are lost when the runtime is recycled.
   Each notebook saves to `MyDrive/cs368_rl_project/results/` when Drive is mounted, and to a local
   `results/` folder otherwise.
4. Run the notebook's first cell, which installs `gymnasium[mujoco]` if it is missing.
   PyTorch is already on Colab.

### Option B: Local machine

```bash
git clone https://github.com/Maryam-Irfan/RL_walker2d.git
cd RL_walker2d
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then open the notebooks in VS Code or Jupyter and select the `.venv` kernel.

### Requirements

```text
torch
gymnasium[mujoco]>=1.0
numpy
pandas
matplotlib
tensorboard
moviepy
imageio
imageio-ffmpeg
nbstripout
```

`tensorboard` is needed for Member B's training logs, and `imageio-ffmpeg` encodes the
`.mp4` rollouts. Headless rendering also needs a system OpenGL library
(`libegl1` or `libosmesa6`); see [Section 14](#14-troubleshooting).

---

## 6. How to run

### Member B (on-policy): one command

Everything in the on-policy module runs from a single entry point. On Kaggle, create a
notebook with **Accelerator: None** (PPO and A2C are CPU-bound here; four MuJoCo
environments stepping in lockstep dominate the cost and the 2×64 networks are tiny, so a
GPU makes it slower) and **Internet: on**, then:

```bash
pip install -q "gymnasium[mujoco]>=1.0" tensorboard
```

```bash
git clone https://github.com/Maryam-Irfan/RL_walker2d.git
```

```bash
cd RL_walker2d && python run_member_b.py
```

That runs, in order: PPO on Walker2d (seeds 1, 2, 3), A2C on Walker2d (seeds 1, 2), PPO
and A2C on Hopper (seeds 1, 2), the observation-normalisation ablation, the random
baseline, robustness on every checkpoint, the videos, the contract export, and every
figure and table.

Check the pipeline first with tiny budgets — this takes a couple of minutes and the
numbers must not go in the report:

```bash
python run_member_b.py --quick
```

Kaggle sessions time out. Every stage is resumable: a run that already wrote `DONE.json`
is skipped, so re-running the same command carries on where it stopped. To work through
the queue in several sessions, run one stage group at a time:

```bash
python run_member_b.py --only train
```

```bash
python run_member_b.py --skip train
```

If video rendering is unavailable, pick a different backend before launching:

```bash
MUJOCO_GL=osmesa python run_member_b.py --only videos
```

TensorBoard, from the repository root:

```bash
tensorboard --logdir outputs/tensorboard
```

### Member B: the notebooks

`B1`–`B5` call the same `src/` functions, so either route produces identical results. Run
them in order; `B5_final_comparison.ipynb` is the project's only integration step and
needs both members' runs present in `results/`.

### Member A (off-policy): notebooks or script

Run the notebooks in order, top to bottom:

| Notebook | What it does | Runtime |
|---|---|---|
| `A0_setup_local.ipynb` | Installs dependencies, measures steps per second, sizes the run plan | CPU |
| `A1_train_offpolicy.ipynb` | Pendulum check for SAC and TD3, then trains the runs assigned to the current platform | GPU optional |
| `A2_robustness.ipynb` | Evaluates every `best.pt` under friction × 0.5, × 1.5 and torso mass × 1.5 | CPU |
| `A3_analysis.ipynb` | Rebuilds every Member A figure and table from `results/` | CPU |
| `A4_videos.ipynb` | Renders the best SAC and TD3 checkpoint per environment to `videos/` | CPU, needs OpenGL |

A1 detects its platform (Colab, Kaggle or local PC) and trains only the runs whose `on`
field in its run queue names that platform, so the same notebook was used on every
machine. A run that already has `DONE.json` is skipped, so the notebook can be re-run
after a disconnect. On Colab, results are written to Google Drive.

Any single run can also be trained directly from the command line, for example:

```bash
python scripts/offpolicy.py --algo sac --env walker2d --seed 1 --steps 300000 --out-root results
```

```bash
python scripts/offpolicy.py --algo td3 --env hopper --seed 2 --steps 200000 --out-root results
```

The learning-rate sweep adds `--lr` and a `--tag`, for example
`--lr 1e-3 --tag lr1e-3 --steps 200000`.

---

## 7. Output format (integration contract)

Every run, from either module, must write the same files, so the final comparison notebook can read
them all without knowing which code produced them.

**Folder name:** `results/{algo}_{env}_s{seed}/`, all lower case, for example `results/sac_walker2d_s1/`.

| File | Contents |
|---|---|
| `eval.csv` | Columns exactly: `step, return_mean, return_std, length_mean` |
| `train.csv` | At least `step, episode_return, episode_length`, plus algorithm-specific diagnostic columns |
| `config.json` | Every hyperparameter, the seed, the environment ID and the Colab runtime type |
| `best.pt` | Checkpoint with the highest evaluation return (includes observation-normalization statistics for PPO and A2C) |

**Other shared files**

| File | Columns or keys |
|---|---|
| `results/robustness_{algo}_{env}.csv` | `setting, seed, return_mean, return_std` |
| `results/random_{env}.json` | `return_mean, return_std, length_mean, episodes` |

Do not change this format once runs have started.

Both modules write the robustness CSVs with two extra trailing columns,
`length_mean` and `retention`. The four required columns come first and in the stated
order, so the contract holds and the extra columns are there for anyone who wants them.

Both modules also use the same perturbation names (`default`, `friction x0.5`,
`friction x1.5`, `torso mass x1.5`), apply them to the compiled MuJoCo model the same way
and use the same episode seeds, so the two files concatenate. Member B adds one further
setting, `action noise 0.1`: Member A's perturbations change the body, this one changes
the control channel.

A run tagged with a variant, such as the learning-rate sweep or the
observation-normalisation ablation, is published as
`results/{algo}_{env}_{tag}_s{seed}/` and is excluded from the main results tables.

---

## 8. Experimental protocol

| Setting | Walker2d | Hopper |
|---|---|---|
| Environment ID | `Walker2d-v4` | `Hopper-v4` |
| Step budget per run | 300,000 | 200,000 |
| Evaluation | Deterministic policy, 5 episodes, every 10,000 steps, separate environment | same |
| Discount γ | 0.99 | 0.99 |

The budgets were set by the compute actually available and are the ones every completed
run used; they are well below the 1–3 million steps of published benchmarks, so the
results describe early-to-mid training rather than converged performance.

**A note on step counting for the on-policy runs.** Gymnasium's vector environments
auto-reset on the step *after* an episode ends, and that step is a placeholder: the
action is ignored and the reward is exactly 0. Member B's step counter counts only real
transitions, so a 300,000-step PPO run performs 300,000 genuine environment interactions,
the same as a 300,000-step SAC run. The placeholders are excluded from the advantage
estimate and from every loss. Because a rollout boundary never lands exactly on a
multiple of 10,000, each evaluation runs at the nearest boundary and is recorded at its
grid value, so every seed shares one step axis; the true step is logged to TensorBoard as
`eval/true_step`.

If `-v4` is unavailable in your Gymnasium version, use `-v5` for **both** environments and record it in `config.json`.

**Runs**

| Algorithm | Walker2d seeds | Hopper seeds |
|---|---|---|
| SAC | 1, 2, 3 | 1, 2 |
| TD3 | 1, 2 | 1, 2 |
| PPO | 1, 2, 3 | 1, 2 |
| A2C | 1, 2 | 1, 2 |
| SAC LR sweep (1e-4, 1e-3) | 1 | — |
| Random policy | 50 episodes | 50 episodes |

**Metrics**

| Metric | Definition |
|---|---|
| Final return | Mean of the last 3 evaluations, then mean ± std across seeds |
| Improvement over random | Final return minus random-policy return |
| Steps to threshold | First evaluation step with return above 1,000 |
| Area under curve | Mean evaluation return over the whole run |
| Seed spread | Standard deviation of final return across seeds |
| Survival | Mean evaluation episode length |
| Collapse | Largest drop from a running peak in evaluation return |
| Speed | Environment steps per second |
| Robustness | Return under a perturbation ÷ return in the default environment |

**Robustness settings.** Each algorithm's best checkpoint is evaluated for 20 episodes in each setting,
with no retraining:

- default environment;
- friction × 0.5;
- friction × 1.5;
- torso mass × 1.5.

**Reporting rules**

- Results are given as mean ± std with the number of seeds.
- With only 2–3 seeds, differences are described as consistent or suggestive, not statistically significant.
- Wall-clock times are compared only between runs on the same runtime type.

---

## 9. Hyperparameters

Defaults follow the original papers. Any change is recorded in each run's `config.json`.

| Algorithm | Learning rate | Batch / rollout | Other |
|---|---|---|---|
| SAC | 3e-4 | batch 256, buffer 1M | τ = 0.005, 5k random warm-up steps, automatic α, target entropy = −(action dim) |
| TD3 | 3e-4 | batch 256, buffer 1M | τ = 0.005, policy delay 2, exploration noise 0.1, target noise 0.2 clipped at 0.5 |
| PPO | 3e-4 | rollout 2048, minibatch 64 | 10 epochs, clip 0.2, GAE λ = 0.95, observation normalization |
| A2C | 7e-4 | short rollouts across parallel envs | value coefficient 0.5, observation normalization |

Networks are MLPs with two hidden layers.

- SAC and TD3 use 256 units per layer.
- PPO and A2C use 64 units per layer.

### On-policy settings in full

PPO and A2C use the CleanRL MuJoCo reference configuration. They are deliberately
identical except for the rows marked **differs**, so a gap between their learning curves
is attributable to the clipped objective and the repeated epochs, which is what RQ4 asks.
`B2_a2c.ipynb` asserts this before training.

| Setting | PPO | A2C | |
|---|---|---|---|
| Network | 2 × 64, Tanh | 2 × 64, Tanh | same |
| Initialisation | orthogonal: √2 hidden, 0.01 actor head, 1.0 critic head | same | same |
| Optimiser | Adam, eps 1e-5 | Adam, eps 1e-5 | same |
| Learning rate | 3e-4, linear decay | 7e-4, linear decay | **differs** |
| Parallel environments | 4 | 4 | same |
| Steps per environment | 512 (batch 2,048) | 5 (batch 20) | **differs** |
| Epochs per rollout | 10 | 1 | **differs** |
| Minibatch | 64 | full batch | **differs** |
| Policy clipping | 0.2 | none | **differs** |
| Value clipping | yes | none | **differs** |
| γ, GAE λ | 0.99, 0.95 | 0.99, 0.95 | same |
| Value / entropy coefficient | 0.5 / 0.0 | 0.5 / 0.0 | same |
| Max gradient norm | 0.5 | 0.5 | same |
| Advantage normalisation | per minibatch | per batch | same |
| Observation normalisation | running mean/var, clipped to [-10, 10] | same | same |
| Reward normalisation | by the std of the discounted return, clipped to [-10, 10] | same | same |

A2C's `clip_coef` and `minibatch_size` are recorded as `null` in its `config.json`,
because the algorithm never uses them.

**Observation normalisation and the checkpoint.** The running mean and variance are
stored inside `best.pt`. Whenever a checkpoint is replayed — evaluation, robustness
testing, video recording — those statistics are loaded into the evaluation environment
and updating is switched off. A policy evaluated under different normalisation from the
one it trained with is not the same policy. `--no-obs-norm` disables normalisation and is
used for the ablation.

---

## 10. Reproducing the report results

Everything below assumes the repository root as the working directory, and the
environment from [Section 5](#5-setup).

### Quick start: Member B's entire module, one command

```bash
python run_member_b.py
```

That single command runs all ten stages in order and writes the committed layout:
PPO on Walker2d (seeds 1, 2, 3, 300k steps each), A2C on Walker2d (seeds 1, 2),
PPO and A2C on Hopper (seeds 1, 2, 200k steps each), the observation-normalisation
ablation, the random baseline, robustness on every checkpoint, the rollout videos,
the contract export into `results/`, and every figure and table.

The defaults are the committed layout, so no flags are needed: runs, TensorBoard logs,
robustness CSVs and videos go to `outputs/`, and figures and tables to
`figures/member_b_figures/`.

Expect roughly 8-10 CPU-hours in total at the ~900-1,200 steps/second these runs
recorded. Every stage is resumable: a run that already has `DONE.json` is skipped, so
re-running the same command after a Kaggle timeout carries on where it stopped.

### Stage by stage

Each stage can be run on its own. The stage names are `train`, `baseline`,
`robustness`, `videos`, `publish` and `figures`.

Correctness checks first - no run counts until these pass:

```bash
python -m src.checks_onpolicy
```

Training only (the long stage):

```bash
python run_member_b.py --only train
```

Robustness only - 20 deterministic episodes per setting, no retraining:

```bash
python run_member_b.py --only robustness
```

Videos only. EGL is tried first; if the machine has no EGL driver, force the software
renderer:

```bash
MUJOCO_GL=osmesa python run_member_b.py --only videos
```

Figures and tables only:

```bash
python run_member_b.py --only figures
```

Everything except the long training stage:

```bash
python run_member_b.py --skip train
```

A two-minute end-to-end check of the whole pipeline with tiny budgets. The numbers it
produces are meaningless and must not go in the report:

```bash
python run_member_b.py --quick --out-root /tmp/pipeline_check --figs-root /tmp/pipeline_check/figures --results-root /tmp/pipeline_check/results
```

### Important: checkpoints are not committed

`.gitignore` excludes `*.pt`, so `best.pt` files are not in the repository. The
**robustness** and **videos** stages load a checkpoint. From a fresh clone they will
find nothing and skip, which is why the training stage has to run first. The CSV logs,
TensorBoard events, figures, tables and the four `.mp4` files already in `outputs/` are
committed, so the **figures** stage alone will regenerate every plot and table from the
committed logs without any training:

```bash
python run_member_b.py --only figures
```

This was verified: regenerating `table_combined_results.csv` from the committed logs
reproduces the committed file byte for byte.

### Off-policy module (Member A)

1. Train the eleven SAC and TD3 runs listed in [Section 8](#8-experimental-protocol),
   including the learning-rate sweep, with `notebooks/A1_train_offpolicy.ipynb` or
   `scripts/offpolicy.py`.
2. Run `notebooks/A2_robustness.ipynb` on the best checkpoints.
3. Run `notebooks/A3_analysis.ipynb` to regenerate `figures/`. This step needs only the
   CSV logs in `results/`, not the checkpoints, so it works from a fresh clone.
4. Run `notebooks/A4_videos.ipynb` to regenerate `videos/` (needs the checkpoints).

### Integration

Member B's runs are published into `results/` under the contract's folder name by the
`publish` stage, so Member A's `A3_analysis.ipynb` picks up PPO and A2C automatically
with no edit to either member's code:

```bash
python run_member_b.py --only publish
```

The combined four-algorithm figures and tables come from
`notebooks/B5_final_comparison.ipynb`, or equivalently from the `figures` stage above.

### Notebooks

`B1`-`B5` call the same `src/` functions as `run_member_b.py`, so either route gives the
same results. `notebooks/B_PPO_A2C_output.ipynb` is the executed Kaggle run with its
outputs kept, for anyone who wants to read the training logs without re-running them.

### Determinism

Seeds are set for Python, NumPy, PyTorch and the environments, and evaluation episodes
use fixed seeds (`seed + 10,000 + episode` for evaluation, `50,000 + episode` for
robustness). Runs on different hardware can still differ slightly, because some PyTorch
operations are not bitwise deterministic across platforms.

---

## 11. Results

All values below are measured from the committed runs. Member B's rows are generated,
not typed: they come from `figures/member_b_figures/table_combined_results.csv`, which
`run_member_b.py` writes. Member A's rows come from `figures/table_main_results.csv`.

**Final return** is the mean of the last three evaluations, then mean ± std across seeds.
**Best return** is the highest single evaluation over all seeds. **Steps to 1,000** is the
first step at which the three-evaluation moving average passes a return of 1,000, with the
number of seeds that reached it in brackets.

### Walker2d (300,000 steps)

| Algorithm | Seeds | Final return | Best return | Steps to 1,000 |
|---|---|---|---|---|
| SAC | 3 | 2,414 ± 1,078 | 3,803 | 165k (2/3) |
| TD3 | 2 | 895 ± 112 | 1,546 | 290k (1/2) |
| PPO | 3 | 1,123 ± 189 | 1,761 | 255k (2/3) |
| A2C | 2 | 568 ± 453 | 1,025 | 150k (1/2)* |
| Random | 50 ep. | 2.2 ± 6.8 | — | — |

### Hopper (200,000 steps)

| Algorithm | Seeds | Final return | Best return | Steps to 1,000 |
|---|---|---|---|---|
| SAC | 2 | 733 ± 94 | 961 | not reached |
| TD3 | 2 | 801 ± 480 | 2,147 | 160k (1/2) |
| PPO | 2 | 1,352 ± 306 | 1,874 | 130k (2/2) |
| A2C | 2 | 659 ± 326 | 1,017 | 40k (2/2)* |
| Random | 50 ep. | 18.9 ± 18.7 | — | — |

\* A2C crosses 1,000 by standing still rather than by walking. See the third bullet below:
the threshold is reached, but not in the way the metric is meant to capture.

### What the results show

- **SAC has the higher ceiling on Walker2d; PPO is the steadier method and wins on
  Hopper.** On Walker2d SAC ends at 2,414 ± 1,078 against PPO's 1,123 ± 189 - roughly
  twice the return, but with more than five times the spread across seeds, and one SAC
  seed stalled near 950. PPO's three seeds finished within 189 of each other and two of
  three passed 1,000. On Hopper the ranking reverses outright: PPO reaches 1,352 ± 306
  and both seeds pass 1,000 by 130k steps, ahead of TD3 (801 ± 480) and SAC (733 ± 94),
  neither of which converged inside the budget. With two or three seeds these differences
  are consistent or suggestive, not statistically significant.

- **The observation-normalisation ablation did not cost final return on the one seed
  tested, but it did slow early learning.** PPO on Walker2d with `--no-obs-norm`
  (seed 1, same budget) finished at 1,402 against 1,259 for the normalised run and
  reached a higher single evaluation (2,147 against 1,761), while its area under the
  curve was lower (667 against 766) and it needed 260k steps to pass 1,000 instead of
  230k. So normalisation bought faster early progress rather than a better endpoint here.
  This is one seed per configuration and is indicative only; the curves are in
  `figures/member_b_figures/figB2_obs_norm_ablation.png` and the numbers in
  `table_ablation.csv`.

- **The videos show A2C solving the wrong problem: it stands still for the full 1,000
  steps to farm the `+1.0` healthy bonus.** `outputs/a2c_walker2d_s2-episode-0.mp4` and
  `outputs/a2c_hopper_s2-episode-0.mp4` show a motionless robot. The logs agree: A2C's
  best Walker2d seed ends at a return of 1,020 with a mean evaluation episode length of
  exactly 1,000.0 steps and a standard deviation across episodes of about 3, and its best
  Hopper seed ends at 985 with the same 1,000.0 length. A return of about 1,000 over
  exactly 1,000 steps is the survival bonus alone with almost no forward velocity. This
  is the local optimum the project plan anticipated, and it is why A2C's "steps to 1,000"
  entries are marked with an asterisk: the number is real, but it measures standing
  upright, not locomotion. PPO's Walker2d seed 1, by contrast, earns 1,259 while falling
  at step 408, which is only possible by actually moving forward.

Member B's full tables, including robustness and per-run metrics, are in
`figures/member_b_figures/` (`summary_member_b.md` collects them all as Markdown).
Member A's are in `figures/`. The complete discussion is in
`AlishaSiddiqui_MaryamIrfan_Project_Report.pdf`.

---

## 12. Correctness checks

Every implementation passed these checks before its results were used:

| Check | Expected result |
|---|---|
| Pendulum-v1 sanity run | SAC and TD3 reach better than about −250 within 20k steps; PPO and A2C show a clear rise from the random level (about −1,200) |
| Termination handling | Only `terminated` (a fall) stops bootstrapping; the 1,000-step time limit does not |
| Action bounds | Every action sent to the environment is within [-1, 1] |
| SAC log-probability | Includes the tanh change-of-variables correction |
| Target networks | Targets computed without gradients and updated slowly |
| PPO first update | Probability ratio equals 1 on the first minibatch of each rollout |
| Observation normalization | Statistics saved with the checkpoint and frozen at evaluation |
| Evaluation | Separate environment, deterministic (mean) action |
| Output format | Every `eval.csv` loads in `B5_final_comparison.ipynb` |

The on-policy checks are automated. Run them before any training:

```bash
python -m src.checks_onpolicy
```

They cover, with the reason each one matters:

| Check | What would be wrong without it |
|---|---|
| GAE zeroes the bootstrap on `terminated` only | Treating a time-limit cut as a real ending teaches every long, successful episode that its last state was worthless |
| GAE with λ = 1 equals the discounted Monte-Carlo return | The advantage recursion itself is wrong |
| Auto-reset placeholders get zero advantage and break the trace | The policy is trained on a transition that never happened |
| PPO ratio is exactly 1 on the first minibatch | The stored log-probabilities do not match the policy that produced them, so every ratio is wrong |
| Raw Gaussian samples leave [-1, 1]; `ClipAction` clips them | Either the clip is not needed, or out-of-range torques reach the simulator |
| `obs_rms` is saved, reloads and stays frozen at evaluation | The evaluated policy is not the trained policy |
| Orthogonal gains are √2 / 0.01 / 1.0 | The initialisation is not the one the hyperparameters assume |
| Evaluation is reproducible for a fixed seed | Results cannot be reproduced |
| A2C differs from PPO only in the clipping settings | RQ4 would not isolate clipping |

---

## 13. Git workflow

- Each member edits only notebooks with their own prefix (`A*` or `B*`). This avoids `.ipynb` merge conflicts.
- Strip notebook outputs automatically on every commit:

  ```bash
  pip install nbstripout
  nbstripout --install
  ```
- Save figures for the report as PNG files in `figures/` instead of relying on notebook outputs.
- Commit after every working session:

  ```bash
  git add notebooks/A1_train_offpolicy.ipynb
  git commit -m "SAC: add evaluation logging"
  git push
  ```
- Change shared files (`README.md`, `requirements.txt`) only after agreeing with your partner.

---

## 14. Troubleshooting

| Problem | Fix |
|---|---|
| `Walker2d-v4` gives a deprecation warning | This is expected in Gymnasium 1.x. The environment still runs. |
| `Walker2d-v4` is not found | Use `-v5` for both environments and record it in `config.json`. |
| `mujoco` import error | Run `pip install "gymnasium[mujoco]"` and restart the kernel. |
| Results disappeared after a disconnect | Results were saved to the runtime's disk. Mount Drive before training. |
| Video recording fails | Set `MUJOCO_GL=egl` before importing Gymnasium, and install `moviepy`. Skip videos if rendering is unavailable. |
| `mujoco.FatalError: an OpenGL platform library has not been loaded` | The machine has no EGL or OSMesa library. On Debian or Ubuntu: `apt-get install -y libegl1 libosmesa6 libgl1-mesa-dri`. `src/evaluation.py` probes EGL, then OSMesa, then GLFW, and skips the video stage rather than failing if none works. |
| `ValueError: Expected autoreset_mode to be NEXT_STEP or DISABLED` | Gymnasium's vector observation wrappers refuse `SAME_STEP`. The on-policy module uses `NEXT_STEP`, which is also why it flags and masks the placeholder steps. |
| PPO is slower on a GPU than on a CPU | Expected. The 2×64 networks are tiny and the four MuJoCo environments dominate the cost. Use `--device cpu` (the default). |
| A Kaggle session times out mid-queue | Re-run the same command. Any run with a `DONE.json` is skipped, so the queue continues from where it stopped. |
| Training does not improve | Re-run the Pendulum check. Look for a `done = terminated or truncated` bug, a missing tanh correction, or gradients flowing into target networks. |
| Run is much slower than expected | Check steps/sec in the speed test. Off-policy methods do a gradient update every step, so they are slower per step than PPO. |

---

## 15. References

1. T. Haarnoja, A. Zhou, P. Abbeel and S. Levine. "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor." *ICML*, 2018.
2. T. Haarnoja et al. "Soft Actor-Critic Algorithms and Applications." arXiv:1812.05905, 2018.
3. S. Fujimoto, H. van Hoof and D. Meger. "Addressing Function Approximation Error in Actor-Critic Methods." *ICML*, 2018.
4. J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov. "Proximal Policy Optimization Algorithms." arXiv:1707.06347, 2017.
5. J. Schulman, P. Moritz, S. Levine, M. Jordan and P. Abbeel. "High-Dimensional Continuous Control Using Generalized Advantage Estimation." *ICLR*, 2016.
6. V. Mnih et al. "Asynchronous Methods for Deep Reinforcement Learning." *ICML*, 2016.
7. E. Todorov, T. Erez and Y. Tassa. "MuJoCo: A physics engine for model-based control." *IROS*, 2012.
8. M. Towers et al. "Gymnasium: A Standard Interface for Reinforcement Learning Environments." arXiv:2407.17032, 2024.
9. S. Huang et al. "CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms." *JMLR*, 2022. Used as a reference for default hyperparameters only.
