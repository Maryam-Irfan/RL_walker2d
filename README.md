# Walker2d with Soft Actor-Critic (CS-368 Semester Project)

SAC implemented from scratch in PyTorch and trained on Gymnasium's `Walker2d` (MuJoCo).

## Repository layout

```
walker2d-rl/
├── README.md
├── requirements.txt
├── .gitignore
└── notebooks/
    ├── 01_sac_walker2d.ipynb      # SAC implementation + training + plots
    ├── 02_baselines_ppo_td3.ipynb # (planned) PPO / TD3 comparison
    ├── 03_hyperparameter_sweeps.ipynb  # (planned)
    └── 04_robustness.ipynb        # (planned)
```

Results (CSV logs, checkpoints, plots) are written to `results/` locally, or to
`MyDrive/cs368_rl_project/results/` when Google Drive is mounted. They are not committed to git.

## Running with the Colab extension in VS Code

1. Install the **Colab** extension in VS Code and open `notebooks/01_sac_walker2d.ipynb`.
2. Click **Select Kernel** and choose **Colab**, then pick a runtime (a CPU or GPU server).
3. (Recommended) Mount Drive with the command palette entry **Colab: Mount Google Drive to Server...**
   and run the generated cell before the "PERSISTENT STORAGE" cell. The runtime's local disk is
   temporary, so results kept only there are lost when the runtime is recycled.
4. Run the cells top to bottom. Run the **SPEED TEST** cell before the full 1M-step run.

For a local run, use `pip install -r requirements.txt` and select a local Python kernel.

## Git workflow (one commit per notebook change)

First-time setup, from the repository root:

```bash
git init
git add .
git commit -m "Initial project structure and SAC notebook"
git branch -M main
git remote add origin <your-repo-url>
git push -u origin main
```

Keep notebooks small and diff-friendly by stripping outputs at commit time:

```bash
pip install nbstripout
nbstripout --install          # strips outputs automatically on every commit
```

If you want to keep outputs in a notebook (for example the final plots), commit that notebook
with `git commit --no-verify`, or run `nbstripout --uninstall` first. Save the figures you need
for the report as PNG files from the plotting cells instead.

Suggested routine after finishing work in a notebook:

```bash
git add notebooks/01_sac_walker2d.ipynb
git commit -m "SAC: <what changed>"
git push
```

Each teammate should work in a different notebook, or on a branch, since merging `.ipynb` files
with conflicts is painful.

## Reproducing the reported results

1. Run the **RANDOM-POLICY BASELINE** cell.
2. Run the **FULL TRAINING RUN** cell for seeds 1, 2 and 3.
3. Run the **MULTI-SEED SUMMARY** cell to produce the main learning-curve figure.

## Notes

- Gymnasium 1.x marks `Walker2d-v4` as out of date. The notebook falls back to `-v5` if `-v4` is
  not available. Report the version you actually used.
- Only `terminated` (a real fall) stops bootstrapping. The 1000-step time limit is a truncation.
