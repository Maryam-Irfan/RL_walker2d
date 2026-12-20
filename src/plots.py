"""
FIGURES AND TABLES FOR THE ON-POLICY MODULE AND THE FINAL COMPARISON
===================================================================
Every figure uses Member A's plot style: one fixed colour per algorithm,
environment steps on every x-axis, a three-evaluation trailing moving average,
mean +/- one standard deviation across seeds, and PNG at 300 dpi. The style
constants and the helper functions are copied from `A3_analysis.ipynb` so the
two members' figures are visually indistinguishable in the report.

Member B's own figures
    figB1  PPO vs A2C on Walker2d                      RQ4: does clipping help?
    figB2  observation-normalisation ablation          design justification
    figB3  PPO diagnostics                             convergence analysis
    figB4  robustness of on-policy policies            RQ7
    figB7  random-policy baseline                      reward maximisation

Integrated figures (Member B assembles, from both members' CSVs)
    figB5  all four algorithms on Walker2d + final-return bars   RQ1, RQ2
    figB6  Walker2d vs Hopper + robustness bars                  RQ6, RQ7

Tables
    table_onpolicy_results.csv     PPO and A2C, per environment
    table_combined_results.csv     all four algorithms
    table_robustness_onpolicy.csv  robustness summary, Member A's column layout
    table_ablation.csv             with vs without observation normalisation
    summary_member_b.md            everything above as Markdown
"""

import json
import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- Member A's style constants (identical values, so colours agree) -------
COLORS = {"sac": "#257de0", "td3": "#f47230", "ppo": "#00b894", "a2c": "#f2a600"}
LABELS = {"sac": "SAC", "td3": "TD3", "ppo": "PPO", "a2c": "A2C"}
ENV_LABELS = {"walker2d": "Walker2d", "hopper": "Hopper"}
ALGO_ORDER = ["sac", "td3", "ppo", "a2c"]
THRESHOLD = 1000

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "legend.fontsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
    "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "lines.linewidth": 2,
})

NAME_RE = re.compile(
    r"^(?P<algo>[a-z0-9]+)_(?P<env>walker2d|hopper)(?:_(?P<tag>[a-z0-9.\-]+))?"
    r"_(?:s|seed)(?P<seed>\d+)$"
)
EVAL_COLS = ["step", "return_mean", "return_std", "length_mean"]


# ============================================================================
# HELPERS (same definitions as A3_analysis.ipynb)
# ============================================================================
def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print("Saved:", path)
    plt.close(fig)


def kfmt(ax):
    """Show environment steps as 0k, 100k, 200k ..."""
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))


def smooth(y, k=3):
    """Trailing moving average over k evaluations (shorter at the start)."""
    y = np.asarray(y, float)
    return np.array([y[max(0, i - k + 1): i + 1].mean() for i in range(len(y))])


def pm(v, fmt=",.0f"):
    v = np.asarray(v, float)
    if len(v) == 0:
        return "-"
    return (f"{v.mean():{fmt}} ± {v.std(ddof=0):{fmt}}" if len(v) > 1
            else f"{v.mean():{fmt}}")


def load_runs(results_dirs, verbose=True):
    """Load every run folder from one or more directories.

    Accepts both naming conventions (`_s1` and `_seed1`) so it reads Member A's
    results/ folders and Member B's working folders alike. A run counts as
    finished when DONE.json exists or when eval.csv reached the configured
    budget, which is how Member A's notebook treats a partner's runs.
    """
    if isinstance(results_dirs, (str, Path)):
        results_dirs = [results_dirs]
    runs, problems, seen = [], [], set()
    for root in results_dirs:
        root = Path(root)
        if not root.exists():
            continue
        for d in sorted(p for p in root.iterdir()
                        if p.is_dir() and not p.name.startswith("_")):
            m = NAME_RE.match(d.name)
            if not m:
                continue
            info = m.groupdict()
            key = (info["algo"], info["env"], info["tag"] or "", int(info["seed"]))
            if key in seen:
                continue
            ev_path = d / "eval.csv"
            if not ev_path.exists():
                problems.append((d.name, "no eval.csv"))
                continue
            ev = pd.read_csv(ev_path)
            if list(ev.columns[:4]) != EVAL_COLS:
                problems.append((d.name, f"eval.csv columns are {list(ev.columns)}"))
                continue
            cfg = json.load(open(d / "config.json")) if (d / "config.json").exists() else {}
            done = (d / "DONE.json").exists()
            if not done and cfg.get("steps") and ev["step"].max() >= cfg["steps"]:
                done = True
            if not done:
                problems.append((d.name, "incomplete (no DONE.json)"))
                continue
            seen.add(key)
            runs.append({
                "run": d.name, "algo": info["algo"], "env": info["env"],
                "tag": info["tag"] or "", "seed": int(info["seed"]), "dir": d,
                "eval": ev, "config": cfg,
                "done": json.load(open(d / "DONE.json")) if (d / "DONE.json").exists() else {},
            })
    if verbose:
        print(f"{len(runs)} finished run(s) loaded.")
        if problems:
            print("Skipped:")
            for name, why in problems:
                print(f"  - {name}: {why}")
    return runs


def run_metrics(r):
    ev = r["eval"]
    y, x = ev["return_mean"].values, ev["step"].values
    ys = smooth(y)
    hit = np.where(ys >= THRESHOLD)[0]
    peak = np.maximum.accumulate(ys)
    return {"final": float(np.mean(y[-3:])), "best": float(y.max()),
            "auc": float(y.mean()),
            "steps_to_1000": float(x[hit[0]]) if len(hit) else np.nan,
            "collapse": float((peak - ys).max()),
            "final_len": float(np.mean(ev["length_mean"].values[-3:])),
            "steps_per_sec": r["done"].get("steps_per_sec", np.nan),
            "last_step": int(x.max())}


def stack(group, col="return_mean", k=3):
    """Align seeds on their common evaluation steps; return (steps, seeds x steps).

    eval.csv is written on a canonical grid, so the inner join normally keeps
    every evaluation point. If a group's step values do not line up at all
    (a partner run logged on a different grid), fall back to interpolation
    rather than returning nothing.
    """
    frames = [r["eval"].set_index("step")[col] for r in group]
    df = pd.concat(frames, axis=1, join="inner")
    if len(df) > 1:
        data = np.vstack([smooth(df.iloc[:, i].values, k) for i in range(df.shape[1])])
        return df.index.values, data
    grid, data = align_series(frames)
    if grid.size == 0:
        return np.array([]), np.zeros((0, 0))
    return grid, np.vstack([smooth(row, k) for row in data])


def plot_group(ax, group, algo, col="return_mean", label=None, seeds=True, color=None):
    x, Y = stack(group, col)
    if x.size == 0:
        return x, np.array([])
    c = color or COLORS.get(algo, "#666666")
    if seeds and len(group) > 1:
        for y in Y:
            ax.plot(x, y, color=c, lw=0.8, alpha=0.3)
    mu, sd = Y.mean(0), Y.std(0)
    ax.plot(x, mu, color=c, lw=2,
            label=label or f"{LABELS.get(algo, algo.upper())} (n={len(group)})")
    if len(group) > 1:
        ax.fill_between(x, mu - sd, mu + sd, color=c, alpha=0.15, lw=0)
    return x, mu


def align_series(frames, points=None):
    """Put several step-indexed series on one grid, by interpolation.

    `eval.csv` uses a canonical evaluation grid, so seeds there align exactly and
    a plain inner join works. Diagnostics in `updates.csv` are written once per
    rollout, and because the step counter advances by the number of REAL
    transitions, the rollout boundaries differ slightly between seeds. An inner
    join on those steps can be empty, so the series are interpolated onto a
    shared grid spanning the range all seeds cover.

    Returns (grid, array of shape (n_series, len(grid))).
    """
    frames = [f.dropna() for f in frames if f is not None and len(f.dropna()) > 1]
    if not frames:
        return np.array([]), np.zeros((0, 0))
    lo = max(float(f.index.min()) for f in frames)
    hi = min(float(f.index.max()) for f in frames)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.array([]), np.zeros((0, 0))
    if points is None:
        points = max(2, min(len(f) for f in frames))
    grid = np.linspace(lo, hi, points)
    data = np.vstack([
        np.interp(grid, f.index.values.astype(float), f.values.astype(float))
        for f in frames
    ])
    return grid, data


def load_random(results_dir, env_key):
    """Read results/random_{env}.json if it exists."""
    path = Path(results_dir) / f"random_{env_key}.json"
    if path.exists():
        return json.load(open(path))
    return None


def random_line(ax, baseline, label="Random policy"):
    if baseline:
        ax.axhline(baseline["return_mean"], color="#666666", ls="--", lw=1.2, label=label)


# ============================================================================
# MEMBER B FIGURES
# ============================================================================
def fig_ppo_vs_a2c(runs, figs_dir, baselines, env="walker2d"):
    """RQ4: does PPO's clipped update learn more stably than A2C's?"""
    main = [r for r in runs if r["tag"] == "" and r["env"] == env]
    groups = {a: [r for r in main if r["algo"] == a] for a in ("ppo", "a2c")}
    if not any(groups.values()):
        print(f"fig_ppo_vs_a2c: no PPO/A2C runs on {env}, skipping")
        return None
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for algo in ("ppo", "a2c"):
        if groups[algo]:
            plot_group(ax, groups[algo], algo)
    random_line(ax, baselines.get(env))
    ax.set(xlabel="Environment steps", ylabel="Evaluation return",
           title=f"{ENV_LABELS[env]}: PPO vs A2C (mean ± std across seeds)")
    kfmt(ax)
    ax.legend(loc="upper left", frameon=False)
    path = Path(figs_dir) / f"figB1_ppo_vs_a2c_{env}.png"
    save(fig, path)
    return path


def fig_obs_norm_ablation(runs, figs_dir, baselines, env="walker2d"):
    """With vs without observation normalisation (PPO, same seed)."""
    base = [r for r in runs if r["algo"] == "ppo" and r["env"] == env
            and r["tag"] == ""]
    abl = [r for r in runs if r["algo"] == "ppo" and r["env"] == env
           and r["tag"] == "noobsnorm"]
    if not base or not abl:
        print("fig_obs_norm_ablation: need both the normalised and ablated run, skipping")
        return None
    # Compare like with like: restrict to the seeds the ablation actually ran.
    abl_seeds = {r["seed"] for r in abl}
    base_matched = [r for r in base if r["seed"] in abl_seeds] or base

    fig, ax = plt.subplots(figsize=(8, 4.8))
    plot_group(ax, base_matched, "ppo", seeds=False,
               label=f"PPO with obs normalisation (n={len(base_matched)})")
    plot_group(ax, abl, "ppo", seeds=False, color="#8c5bd8",
               label=f"PPO without obs normalisation (n={len(abl)})")
    random_line(ax, baselines.get(env))
    ax.set(xlabel="Environment steps", ylabel="Evaluation return",
           title=f"{ENV_LABELS[env]}: effect of observation normalisation on PPO")
    kfmt(ax)
    ax.legend(loc="upper left", frameon=False)
    path = Path(figs_dir) / "figB2_obs_norm_ablation.png"
    save(fig, path)
    return path


def fig_ppo_diagnostics(runs, figs_dir, env="walker2d"):
    """Convergence diagnostics read from updates.csv (also in TensorBoard)."""
    group = [r for r in runs if r["algo"] == "ppo" and r["env"] == env
             and r["tag"] == "" and (r["dir"] / "updates.csv").exists()]
    if not group:
        print("fig_ppo_diagnostics: no updates.csv found, skipping")
        return None
    ups = [pd.read_csv(r["dir"] / "updates.csv").set_index("step") for r in group]
    panels = [("policy_loss", "Policy loss", False),
              ("value_loss", "Value loss (log scale)", True),
              ("approx_kl", "Approximate KL", False),
              ("clipfrac", "Clip fraction", False),
              ("explained_variance", "Explained variance", False)]
    panels = [p for p in panels if all(p[0] in u.columns for u in ups)]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.9 * len(panels), 3.6))
    axes = np.atleast_1d(axes)
    for ax, (col, title, logy) in zip(axes, panels):
        grid, data = align_series([u[col] for u in ups])
        if grid.size == 0:
            ax.set(title=f"{title}\n(no overlapping data)", xlabel="Environment steps")
            continue
        mu = data.mean(0)
        sd = data.std(0) if data.shape[0] > 1 else np.zeros_like(mu)
        ax.plot(grid, mu, color=COLORS["ppo"], lw=1.8)
        ax.fill_between(grid, mu - sd, mu + sd, color=COLORS["ppo"], alpha=0.15, lw=0)
        ax.set(title=title, xlabel="Environment steps")
        # Only log-scale when the whole shaded band stays strictly positive,
        # otherwise matplotlib cannot place ticks.
        if logy and np.nanmin(mu - sd) > 0:
            ax.set_yscale("log")
        if col == "explained_variance":
            ax.axhline(0.0, color="#666666", ls="--", lw=1.0)
        kfmt(ax)
    fig.suptitle(
        f"PPO on {ENV_LABELS[env]}: training diagnostics "
        f"(mean ± std over {len(group)} seed{'s' if len(group) > 1 else ''})", y=1.04)
    fig.tight_layout()
    path = Path(figs_dir) / "figB3_ppo_diagnostics.png"
    save(fig, path)
    return path


def fig_robustness(raw, figs_dir, algos=("ppo", "a2c")):
    """Retention under each perturbation; Member A's fig7 layout."""
    if raw is None or raw.empty:
        print("fig_robustness: no robustness data, skipping")
        return None
    raw = raw[raw.tag == ""] if "tag" in raw.columns else raw
    settings = [s for s in raw.setting.unique() if s != "default"]
    envs = [e for e in ["walker2d", "hopper"] if e in set(raw.env)]
    algos = [a for a in algos if a in set(raw.algo)]
    if not envs or not algos:
        return None
    fig, axes = plt.subplots(1, len(envs), figsize=(6.4 * len(envs), 4.4), squeeze=False)
    width = 0.8 / len(algos)
    for ax, env_key in zip(axes[0], envs):
        for j, algo in enumerate(algos):
            g = raw[(raw.env == env_key) & (raw.algo == algo)]
            for i, setting in enumerate(settings):
                v = g[g.setting == setting]["retention"].values
                if len(v) == 0:
                    continue
                x = i + (j - (len(algos) - 1) / 2) * width
                ax.bar(x, v.mean(), width=width * 0.92, color=COLORS[algo], alpha=0.85,
                       label=LABELS[algo] if i == 0 else None)
                ax.scatter(np.full(len(v), x), v, color="#191919", s=16, zorder=3)
        ax.axhline(1.0, color="#666666", ls="--", lw=1.2)
        ax.set_xticks(range(len(settings)))
        ax.set_xticklabels(settings, rotation=20, ha="right")
        ax.set(title=ENV_LABELS[env_key], ylabel="Return relative to default")
        ax.grid(axis="x", visible=False)
    axes[0][0].legend(frameon=False)
    # Kept short on purpose: with bbox_inches="tight" a suptitle wider than the
    # axes pads the whole figure and leaves a band of white space.
    fig.suptitle("Retention of return under changed dynamics "
                 "(bars: mean; points: seeds)", y=1.02)
    fig.tight_layout()
    path = Path(figs_dir) / "figB4_robustness_onpolicy.png"
    save(fig, path)
    return path


def fig_random_baseline(baselines, figs_dir):
    """Random-policy return and episode length on both environments."""
    envs = [e for e in ["walker2d", "hopper"] if baselines.get(e)]
    if not envs:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    rets = [baselines[e]["return_mean"] for e in envs]
    errs = [baselines[e]["return_std"] for e in envs]
    lens = [baselines[e]["length_mean"] for e in envs]
    labels = [ENV_LABELS[e] for e in envs]
    axes[0].bar(labels, rets, yerr=errs, capsize=4, color="#8a8f98", alpha=0.9)
    for i, v in enumerate(rets):
        axes[0].text(i, v, f" {v:.1f}", ha="center", va="bottom", fontsize=10)
    axes[0].set(ylabel="Return", title="Random-policy return")
    axes[1].bar(labels, lens, color="#8a8f98", alpha=0.9)
    for i, v in enumerate(lens):
        axes[1].text(i, v, f" {v:.1f}", ha="center", va="bottom", fontsize=10)
    axes[1].set(ylabel="Episode length (steps)", title="Random-policy episode length")
    for ax in axes:
        ax.grid(axis="x", visible=False)
    n = baselines[envs[0]]["episodes"]
    fig.suptitle(f"Random-policy baseline ({n} episodes per environment)", y=1.03)
    fig.tight_layout()
    path = Path(figs_dir) / "figB7_random_baseline.png"
    save(fig, path)
    return path


# ============================================================================
# INTEGRATED FIGURES (BOTH MEMBERS)
# ============================================================================
def fig_all_algorithms(runs, figs_dir, baselines, env="walker2d"):
    """RQ1 and RQ2: all four algorithms on Walker2d, plus final-return bars."""
    main = [r for r in runs if r["tag"] == "" and r["env"] == env]
    present = [a for a in ALGO_ORDER if any(r["algo"] == a for r in main)]
    if not present:
        print("fig_all_algorithms: no runs, skipping")
        return None
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8),
                             gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    for algo in present:
        plot_group(ax, [r for r in main if r["algo"] == algo], algo, seeds=False)
    random_line(ax, baselines.get(env))
    ax.set(xlabel="Environment steps", ylabel="Evaluation return",
           title=f"{ENV_LABELS[env]}: evaluation return (mean ± std across seeds)")
    kfmt(ax)
    ax.legend(loc="upper left", frameon=False)

    ax2 = axes[1]
    finals = {algo: [run_metrics(r)["final"] for r in main if r["algo"] == algo]
              for algo in present}
    # Headroom so the value labels never sit on a bar, a whisker or a seed dot.
    top = max((max(f) + (np.std(f) if len(f) > 1 else 0)
               for f in finals.values() if f), default=1.0)
    for i, algo in enumerate(present):
        f = finals[algo]
        if not f:
            continue
        ax2.bar(i, np.mean(f), width=0.6, color=COLORS.get(algo, "#666666"), alpha=0.85,
                yerr=(np.std(f) if len(f) > 1 else None), capsize=4)
        ax2.scatter(np.full(len(f), i) + np.linspace(-0.12, 0.12, len(f)), f,
                    color="#191919", s=28, zorder=3)
        label_y = max(f) + (np.std(f) if len(f) > 1 else 0) + 0.04 * top
        ax2.text(i, label_y, f"{np.mean(f):,.0f}",
                 ha="center", va="bottom", fontsize=10, color="#191919")
    ax2.set_ylim(top=top * 1.18)
    if baselines.get(env):
        ax2.axhline(baselines[env]["return_mean"], color="#666666", ls="--", lw=1.2)
    ax2.set_xticks(range(len(present)))
    ax2.set_xticklabels([LABELS.get(a, a.upper()) for a in present])
    ax2.set(ylabel="Final return (last 3 evaluations)", title="Final return by algorithm")
    ax2.grid(axis="x", visible=False)
    fig.suptitle("All algorithms, equal step budget (dashed = random policy)", y=1.02)
    fig.tight_layout()
    path = Path(figs_dir) / f"figB5_all_algorithms_{env}.png"
    save(fig, path)
    return path


def fig_walker_vs_hopper(runs, figs_dir, baselines, raw_robustness=None):
    """RQ6 and RQ7: both environments side by side, plus robustness bars."""
    main = [r for r in runs if r["tag"] == ""]
    envs = [e for e in ["walker2d", "hopper"] if any(r["env"] == e for r in main)]
    if not envs:
        return None
    ncols = len(envs) + (1 if raw_robustness is not None and not raw_robustness.empty else 0)
    fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols, 4.6), squeeze=False)
    axes = axes[0]
    for ax, env in zip(axes, envs):
        for algo in ALGO_ORDER:
            g = [r for r in main if r["algo"] == algo and r["env"] == env]
            if g:
                plot_group(ax, g, algo, seeds=False)
        random_line(ax, baselines.get(env))
        ax.set(title=ENV_LABELS[env], xlabel="Environment steps",
               ylabel="Evaluation return")
        kfmt(ax)
    axes[0].legend(loc="upper left", frameon=False)

    if ncols > len(envs):
        ax = axes[-1]
        raw = raw_robustness
        settings = [s for s in raw.setting.unique() if s != "default"]
        algos = [a for a in ALGO_ORDER if a in set(raw.algo)]
        width = 0.8 / max(len(algos), 1)
        for j, algo in enumerate(algos):
            g = raw[raw.algo == algo]
            for i, setting in enumerate(settings):
                v = g[g.setting == setting]["retention"].values
                if len(v) == 0:
                    continue
                x = i + (j - (len(algos) - 1) / 2) * width
                ax.bar(x, v.mean(), width=width * 0.92, color=COLORS[algo],
                       alpha=0.85, label=LABELS[algo] if i == 0 else None)
        ax.axhline(1.0, color="#666666", ls="--", lw=1.2)
        ax.set_xticks(range(len(settings)))
        ax.set_xticklabels(settings, rotation=20, ha="right")
        ax.set(title="Robustness (all environments pooled)",
               ylabel="Return relative to default")
        ax.grid(axis="x", visible=False)
        ax.legend(frameon=False)

    fig.suptitle("Same algorithms, two environments, and their robustness", y=1.02)
    fig.tight_layout()
    path = Path(figs_dir) / "figB6_walker2d_vs_hopper.png"
    save(fig, path)
    return path


# ============================================================================
# TABLES
# ============================================================================
def table_results(runs, baselines, algos=ALGO_ORDER):
    """Main results table in Member A's exact column layout."""
    main = [r for r in runs if r["tag"] == ""]
    for r in main:
        r.setdefault("m", run_metrics(r))
    rows = []
    for env in ["walker2d", "hopper"]:
        for algo in algos:
            g = [r for r in main if r["algo"] == algo and r["env"] == env]
            if not g:
                continue
            f = [r["m"]["final"] for r in g]
            s2t = [r["m"]["steps_to_1000"] for r in g
                   if not np.isnan(r["m"]["steps_to_1000"])]
            base = baselines.get(env)
            rows.append({
                "Environment": ENV_LABELS[env],
                "Algorithm": LABELS.get(algo, algo.upper()),
                "Seeds": len(g),
                "Steps": f"{g[0]['m']['last_step']:,}",
                "Final return": pm(f),
                "Best return": f"{max(r['m']['best'] for r in g):,.0f}",
                "AUC": pm([r["m"]["auc"] for r in g]),
                "Steps to 1,000": f"{np.mean(s2t)/1000:,.0f}k" if s2t else "not reached",
                "reached": f"{len(s2t)}/{len(g)}",
                "Max collapse": pm([r["m"]["collapse"] for r in g]),
                "× random": (f"{np.mean(f) / base['return_mean']:,.0f}×"
                             if base and base["return_mean"] > 0 else "-"),
                "Steps/s": f"{np.nanmean([r['m']['steps_per_sec'] for r in g]):,.0f}",
            })
    return pd.DataFrame(rows)


def table_robustness(raw):
    """Robustness summary with Member A's column names."""
    if raw is None or raw.empty:
        return pd.DataFrame()
    raw = raw[raw.tag == ""] if "tag" in raw.columns else raw
    rows = []
    for env_key in ["walker2d", "hopper"]:
        for algo in ALGO_ORDER:
            g = raw[(raw.algo == algo) & (raw.env == env_key)]
            if g.empty:
                continue
            for setting in g.setting.unique():
                s = g[g.setting == setting]
                rows.append({
                    "Environment": ENV_LABELS[env_key],
                    "Algorithm": LABELS[algo],
                    "Setting": setting,
                    "Seeds": len(s),
                    "Return": pm(s.return_mean.values),
                    "Episode length": f"{s.length_mean.mean():,.0f}",
                    "Retention": f"{s.retention.mean():.2f} ± {s.retention.std(ddof=0):.2f}",
                })
    return pd.DataFrame(rows)


def table_ablation(runs, env="walker2d"):
    """Observation-normalisation ablation, matched on seed."""
    base = [r for r in runs if r["algo"] == "ppo" and r["env"] == env and r["tag"] == ""]
    abl = [r for r in runs if r["algo"] == "ppo" and r["env"] == env
           and r["tag"] == "noobsnorm"]
    if not abl:
        return pd.DataFrame()
    abl_seeds = {r["seed"] for r in abl}
    rows = []
    for label, group in [("with observation normalisation",
                          [r for r in base if r["seed"] in abl_seeds] or base),
                         ("without observation normalisation", abl)]:
        if not group:
            continue
        m = [run_metrics(r) for r in group]
        rows.append({
            "Configuration": label,
            "Seeds": len(group),
            "Final return": pm([x["final"] for x in m]),
            "Best return": f"{max(x['best'] for x in m):,.0f}",
            "AUC": pm([x["auc"] for x in m]),
            "Final episode length": f"{np.mean([x['final_len'] for x in m]):,.0f}",
        })
    return pd.DataFrame(rows)


def df_to_markdown(df):
    """Render a DataFrame as a Markdown table.

    Written out by hand rather than using `DataFrame.to_markdown`, which needs
    the optional `tabulate` package; this keeps requirements.txt unchanged and
    works on a bare Kaggle image.
    """
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        cells = ["" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
                 for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_summary(figs_dir, tables, baselines, runs):
    """Write every table to CSV and a combined Markdown summary."""
    figs_dir = Path(figs_dir)
    figs_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# Member B results summary", "",
             "Generated by `src/plots.py`. All values are measured; nothing is quoted "
             "from the literature.", ""]

    for fname, title, df in tables:
        if df is None or df.empty:
            continue
        df.to_csv(figs_dir / fname, index=False)
        print("Saved:", figs_dir / fname)
        lines += [f"## {title}", "", df_to_markdown(df), ""]

    if baselines:
        lines += ["## Random-policy baseline", "",
                  "| Environment | Return | Episode length | Episodes |",
                  "|---|---|---|---|"]
        for env, b in baselines.items():
            if b:
                lines.append(f"| {ENV_LABELS.get(env, env)} | "
                             f"{b['return_mean']:.1f} ± {b['return_std']:.1f} | "
                             f"{b['length_mean']:.1f} | {b['episodes']} |")
        lines.append("")

    if runs:
        per_run = pd.DataFrame([
            {"run": r["run"], "algo": r["algo"], "env": r["env"], "tag": r["tag"],
             "seed": r["seed"]} | run_metrics(r) for r in runs])
        per_run.to_csv(figs_dir / "table_per_run_member_b.csv", index=False)
        print("Saved:", figs_dir / "table_per_run_member_b.csv")

    path = figs_dir / "summary_member_b.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print("Saved:", path)
    return path


# ============================================================================
# ENTRY POINT
# ============================================================================
def build_all(runs_root="outputs_member_b/runs", results_root="results",
              robustness_dir="outputs_member_b/robustness",
              figs_dir="outputs_member_b/figures"):
    """Build every Member B figure and the two integrated figures."""
    figs_dir = Path(figs_dir)
    figs_dir.mkdir(parents=True, exist_ok=True)

    print("Loading Member B runs...")
    b_runs = load_runs([runs_root])
    print("Loading all runs (both members)...")
    all_runs = load_runs([results_root, runs_root])

    baselines = {e: load_random(results_root, e) for e in ("walker2d", "hopper")}
    for env, b in baselines.items():
        if b:
            print(f"  random {env}: {b['return_mean']:.1f} ± {b['return_std']:.1f}")
        else:
            print(f"  random {env}: not found (run the baseline step first)")

    raw_path = Path(robustness_dir) / "robustness_raw.csv"
    raw = pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame()
    if not raw.empty and "tag" in raw.columns:
        raw["tag"] = raw["tag"].fillna("")

    print("\nMember B figures:")
    for env in ("walker2d", "hopper"):
        fig_ppo_vs_a2c(b_runs, figs_dir, baselines, env=env)
    fig_obs_norm_ablation(b_runs, figs_dir, baselines)
    fig_ppo_diagnostics(b_runs, figs_dir)
    fig_robustness(raw, figs_dir)
    fig_random_baseline(baselines, figs_dir)

    print("\nIntegrated figures:")
    fig_all_algorithms(all_runs, figs_dir, baselines, env="walker2d")
    fig_walker_vs_hopper(all_runs, figs_dir, baselines, raw_robustness=raw)

    print("\nTables:")
    tables = [
        ("table_onpolicy_results.csv", "On-policy results (PPO and A2C)",
         table_results(b_runs, baselines, algos=["ppo", "a2c"])),
        ("table_combined_results.csv", "All four algorithms",
         table_results(all_runs, baselines)),
        ("table_robustness_onpolicy.csv", "Robustness of on-policy policies",
         table_robustness(raw)),
        ("table_ablation.csv", "Observation-normalisation ablation (PPO, Walker2d)",
         table_ablation(b_runs)),
    ]
    write_summary(figs_dir, tables, baselines, b_runs)
    print(f"\nFigures and tables are in: {figs_dir}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Build Member B and combined figures.")
    p.add_argument("--runs-root", default="outputs_member_b/runs")
    p.add_argument("--results-root", default="results")
    p.add_argument("--robustness-dir", default="outputs_member_b/robustness")
    p.add_argument("--figs-dir", default="outputs_member_b/figures")
    args = p.parse_args()
    build_all(args.runs_root, args.results_root, args.robustness_dir, args.figs_dir)
