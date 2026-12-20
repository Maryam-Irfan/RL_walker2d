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
├── README.md
├── requirements.txt
├── .gitignore                       # excludes results/, *.pt, videos/
├── run_member_b.py                  # one command runs Member B's whole pipeline
├── src/                             # Member B's on-policy module
│   ├── onpolicy.py                  # PPO and A2C, from scratch in PyTorch
│   ├── checks_onpolicy.py           # correctness checks (run these first)
│   ├── evaluation.py                # random baseline, .mp4 recording
│   ├── robustness.py                # perturbed-dynamics evaluation
│   ├── contract.py                  # publishes runs into results/
│   └── plots.py                     # figures and summary tables
├── notebooks/
│   ├── A0_setup_local.ipynb         # environment install and speed test
│   ├── A1_train_offpolicy.ipynb     # SAC and TD3: Pendulum check, training queue
│   ├── A2_robustness.ipynb          # off-policy robustness
│   ├── A3_analysis.ipynb            # off-policy figures and tables
│   ├── B1_ppo.ipynb                 # PPO: checks, speed test, training
│   ├── B2_a2c.ipynb                 # A2C: training, PPO vs A2C
│   ├── B3_ablation_and_videos.ipynb # observation-normalisation ablation, videos
│   ├── B4_robustness_onpolicy.ipynb # on-policy robustness
│   └── B5_final_comparison.ipynb    # reads every results folder, builds combined figures
├── figures/                         # Member A's PNGs for the report (committed)
├── outputs_member_b/                # Member B's outputs (not committed)
│   ├── runs/<algo>_<env>_seed<n>/   # config.json, train.csv, updates.csv, eval.csv, best.pt
│   ├── tensorboard/                 # SummaryWriter logs
│   ├── videos/                      # .mp4 rollouts of the best policies
│   ├── robustness/                  # robustness_<algo>_<env>.csv
│   └── figures/                     # Member B's PNGs and summary tables
├── results/                         # shared integration folder (see section 7)
└── report/
    └── final_report.pdf
```

Training outputs go to `results/` and `outputs_member_b/`. They are **not** committed
(see `.gitignore`), because checkpoints and logs are large and can be regenerated.

**Why Member B has two output folders.** The module writes its runs to
`outputs_member_b/runs/<algo>_<env>_seed<n>/`. The integration contract in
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
tensorboard --logdir outputs_member_b/tensorboard
```

### Member B: the notebooks

`B1`–`B5` call the same `src/` functions, so either route produces identical results. Run
them in order; `B5_final_comparison.ipynb` is the project's only integration step and
needs both members' runs present in `results/`.

### Member A (off-policy): the notebooks

Run each notebook top to bottom. Inside each algorithm notebook the order is:

1. **Sanity check on Pendulum-v1.** This confirms the implementation learns before you spend hours on Walker2d.
2. **Speed test (20k steps).** This tells you steps per second on your runtime, so you can estimate the length of a full run.
3. **Training runs.** Set `env_id` and `seed` in the config cell and run once per seed.
4. **Plots for that algorithm.**

Change the run by editing the config object, for example:

```python
cfg = SACConfig(env_id="Walker2d-v4", seed=1, total_steps=500_000)
run_dir = train_sac(cfg)
```

Colab sessions can disconnect. Run **one seed per session** and keep results on Drive.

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

**Off-policy (Member A)**

1. Run `A1_train_offpolicy.ipynb` for every SAC and TD3 run listed in
   [Section 8](#8-experimental-protocol), including the learning-rate sweep.
2. Run `A2_robustness.ipynb` on the best checkpoints.
3. Run `A3_analysis.ipynb` to regenerate `figures/`.

**On-policy (Member B)**

4. Run `python run_member_b.py` (or notebooks `B1`–`B4`). This covers the PPO and A2C
   runs, the ablation, the random baseline, robustness and the videos, and publishes
   everything into `results/`.

**Integration**

5. Put both members' `results/` folders in one place and run
   `B5_final_comparison.ipynb`. It writes the combined figures and tables to
   `outputs_member_b/figures/`.

Member A's `A3_analysis.ipynb` also picks up the PPO and A2C runs automatically once they
are in `results/`, because `src/contract.py` publishes them under the contract's folder
name.

Seeds are set for Python, NumPy, PyTorch and the environment. GPU and CPU runs can still differ slightly,
because some PyTorch operations are not deterministic.

---

## 11. Results

_To be filled in from the final runs. Only measured values belong here._

Member B's tables are generated, not typed: `run_member_b.py` (or
`B5_final_comparison.ipynb`) writes them to `outputs_member_b/figures/` as
`table_onpolicy_results.csv`, `table_combined_results.csv`,
`table_robustness_onpolicy.csv`, `table_ablation.csv` and `summary_member_b.md`. Copy the
numbers from there rather than re-deriving them.

| Algorithm | Walker2d final return | Hopper final return | Steps to 1,000 (Walker2d) | Seeds |
|---|---|---|---|---|
| SAC | | | | |
| TD3 | | | | |
| PPO | | | | |
| A2C | | | | |
| Random | | | — | 50 episodes |

Figures are in `figures/`, and the full discussion is in `report/final_report.pdf`.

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
  git add notebooks/A1_sac.ipynb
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
