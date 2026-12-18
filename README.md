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
├── notebooks/
│   ├── A1_sac.ipynb                 # SAC: implementation, Pendulum check, training
│   ├── A2_td3.ipynb                 # TD3: implementation, Pendulum check, training
│   ├── A3_sac_lr_sweep.ipynb        # SAC learning-rate sensitivity
│   ├── A4_robustness_offpolicy.ipynb
│   ├── B1_ppo.ipynb                 # PPO: implementation, Pendulum check, training
│   ├── B2_a2c.ipynb                 # A2C: implementation, check, training
│   ├── B3_random_baseline.ipynb
│   ├── B4_robustness_onpolicy.ipynb
│   └── B5_final_comparison.ipynb    # reads every results folder, builds combined figures
├── figures/                         # PNGs used in the report (committed)
└── report/
    └── final_report.pdf
```

Training outputs go to `results/`. They are **not** committed (see `.gitignore`), because
checkpoints and logs are large and can be regenerated.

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
moviepy
nbstripout
```

---

## 6. How to run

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

---

## 8. Experimental protocol

| Setting | Walker2d | Hopper |
|---|---|---|
| Environment ID | `Walker2d-v4` | `Hopper-v4` |
| Step budget per run | 500,000 | 300,000 |
| Evaluation | Deterministic policy, 5 episodes, every 10,000 steps, separate environment | same |
| Discount γ | 0.99 | 0.99 |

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
- PPO and A2C may use 64 units per layer.

---

## 10. Reproducing the report results

1. Run `B3_random_baseline.ipynb` for both environments.
2. Run every training run listed in [Section 8](#8-experimental-protocol) using the matching notebook.
3. Run `A3_sac_lr_sweep.ipynb`.
4. Run `A4_robustness_offpolicy.ipynb` and `B4_robustness_onpolicy.ipynb` on the best checkpoints.
5. Copy every `results/` folder into one location and run `B5_final_comparison.ipynb`.
   It writes all combined figures to `figures/`.

Seeds are set for Python, NumPy, PyTorch and the environment. GPU and CPU runs can still differ slightly,
because some PyTorch operations are not deterministic.

---

## 11. Results

_To be filled in from the final runs. Only measured values belong here._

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
