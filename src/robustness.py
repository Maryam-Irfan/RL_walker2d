"""
ZERO-SHOT ROBUSTNESS EVALUATION FOR THE ON-POLICY MODULE
========================================================
Measures how well trained PPO and A2C policies cope with physical conditions
they never saw. Each run's `best.pt` is evaluated WITHOUT retraining, for 20
deterministic episodes per setting.

The perturbations, the way they are applied to the compiled MuJoCo model, the
episode seeds and the output CSV columns are all copied from Member A's
`A2_robustness.ipynb`, so the two modules' robustness files line up exactly and
can be concatenated for the combined figure.

Settings
    default            none                                reference
    friction x0.5      sliding friction of every geom x0.5  slippery ground
    friction x1.5      sliding friction of every geom x1.5  high-grip ground
    torso mass x1.5    torso body mass x1.5                 carrying a load
    action noise 0.1   N(0, 0.1) added to every action      noisy actuators

The first four match Member A exactly. The fifth is Member B's addition: the
off-policy module perturbs the body, this adds a perturbation of the control
channel, which is the failure mode a deterministic evaluation policy is most
exposed to.
"""

import re
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import gymnasium as gym

from src.onpolicy import (
    load_agent, load_obs_rms, freeze_obs_norm, resolve_env_id, CLIP_OBS,
)

# Exactly Member A's setting names and multipliers, plus the action-noise test.
SETTINGS = {
    "default":          {"friction": 1.0, "torso_mass": 1.0, "action_noise": 0.0},
    "friction x0.5":    {"friction": 0.5, "torso_mass": 1.0, "action_noise": 0.0},
    "friction x1.5":    {"friction": 1.5, "torso_mass": 1.0, "action_noise": 0.0},
    "torso mass x1.5":  {"friction": 1.0, "torso_mass": 1.5, "action_noise": 0.0},
    "action noise 0.1": {"friction": 1.0, "torso_mass": 1.0, "action_noise": 0.1},
}

EPISODES = 20
# Member B's runs are named <algo>_<env>_seed<seed>; the ablation carries a tag.
RUN_RE = re.compile(
    r"^(?P<algo>ppo|a2c)_(?P<env>walker2d|hopper)(?:_(?P<tag>[a-z0-9.\-]+))?"
    r"_(?:s|seed)(?P<seed>\d+)$"
)


def make_perturbed_env(env_id, obs_rms=None, friction=1.0, torso_mass=1.0, **_):
    """Create the environment and scale the compiled MuJoCo model in place.

    Changes are applied after the environment is created and before the first
    reset, and a fresh environment is built for every setting, so a perturbation
    never carries over. Observation normalisation is layered on top with the
    checkpoint's frozen statistics.
    """
    env = gym.make(env_id)
    model = env.unwrapped.model
    model.geom_friction[:, 0] *= friction                   # sliding friction, every geom
    model.body_mass[model.body("torso").id] *= torso_mass   # torso body only
    env = gym.wrappers.ClipAction(env)
    normalizer = None
    if obs_rms is not None:
        normalizer = gym.wrappers.NormalizeObservation(env)
        load_obs_rms(normalizer, obs_rms)
        freeze_obs_norm(normalizer)
        env = gym.wrappers.TransformObservation(
            normalizer, lambda o: np.clip(o, -CLIP_OBS, CLIP_OBS),
            normalizer.observation_space,
        )
    return env


@torch.no_grad()
def evaluate_setting(agent, env_id, obs_rms, setting, episodes=EPISODES,
                     device="cpu", noise_seed=0):
    """Run `episodes` deterministic episodes under one perturbation.

    Episode seeds are `50_000 + ep`, Member A's convention, so every setting and
    every run sees the same initial states and differences come only from the
    perturbation and the policy.
    """
    spec = SETTINGS[setting]
    env = make_perturbed_env(env_id, obs_rms=obs_rms, **spec)
    noise_rng = np.random.default_rng(noise_seed)
    rets, lens = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=50_000 + ep)
        done, total, length = False, 0.0, 0
        while not done:
            x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            action = agent.get_action_and_value(x, deterministic=True)[0]
            action = action.squeeze(0).cpu().numpy()
            if spec["action_noise"] > 0:
                action = action + noise_rng.normal(0.0, spec["action_noise"], size=action.shape)
            obs, reward, term, trunc, _ = env.step(action)
            total += reward
            length += 1
            done = term or trunc
        rets.append(total)
        lens.append(length)
    env.close()
    return float(np.mean(rets)), float(np.std(rets)), float(np.mean(lens))


def evaluate_checkpoints(runs_root, out_dir, episodes=EPISODES, device="cpu",
                         verbose=True):
    """Evaluate every PPO/A2C checkpoint under every setting.

    Writes `robustness_{algo}_{env}.csv` per algorithm and environment, with the
    columns Member A uses (`setting, seed, return_mean, return_std,
    length_mean, retention`), and returns the full raw table.
    """
    runs_root, out_dir = Path(runs_root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, t0 = [], time.time()
    for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        m = RUN_RE.match(run_dir.name)
        if not m or not (run_dir / "best.pt").exists():
            continue
        algo, env_key, seed = m["algo"], m["env"], int(m["seed"])
        tag = m["tag"] or ""
        agent, obs_rms, ckpt = load_agent(run_dir / "best.pt", device=device)
        env_id = ckpt.get("env_id") or resolve_env_id(env_key)

        for setting in SETTINGS:
            mean, std, length = evaluate_setting(
                agent, env_id, obs_rms, setting, episodes=episodes, device=device,
                noise_seed=seed,
            )
            rows.append({"algo": algo, "env": env_key, "tag": tag, "seed": seed,
                         "setting": setting, "return_mean": mean,
                         "return_std": std, "length_mean": length})
        if verbose:
            recent = rows[-len(SETTINGS):]
            print(f"{run_dir.name:28s} " + " | ".join(
                f"{r['setting']}: {r['return_mean']:7.1f}" for r in recent), flush=True)

    if not rows:
        print("No Member B checkpoints found in", runs_root)
        return pd.DataFrame()

    raw = pd.DataFrame(rows)
    # Retention = return under a perturbation / return in the default env, per run.
    base = (raw[raw.setting == "default"]
            .set_index(["algo", "env", "tag", "seed"])["return_mean"])
    raw["retention"] = [
        r.return_mean / base.loc[(r.algo, r.env, r.tag, r.seed)]
        if base.loc[(r.algo, r.env, r.tag, r.seed)] != 0 else np.nan
        for r in raw.itertuples()
    ]

    # One file per algorithm and environment, in the contract's column order.
    # The ablation run is kept separate so it cannot distort the main numbers.
    for (algo, env_key, tag), group in raw.groupby(["algo", "env", "tag"]):
        suffix = f"_{tag}" if tag else ""
        path = out_dir / f"robustness_{algo}_{env_key}{suffix}.csv"
        group[["setting", "seed", "return_mean", "return_std",
               "length_mean", "retention"]].to_csv(path, index=False)
        print("Saved:", path)

    raw.to_csv(out_dir / "robustness_raw.csv", index=False)
    n_runs = raw[["algo", "env", "tag", "seed"]].drop_duplicates().shape[0]
    print(f"\nEvaluated {n_runs} checkpoint(s) x {len(SETTINGS)} settings "
          f"x {episodes} episodes in {(time.time() - t0) / 60:.1f} min.")
    return raw


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Robustness evaluation for PPO/A2C.")
    p.add_argument("--runs-root", default="outputs_member_b/runs")
    p.add_argument("--out-dir", default="outputs_member_b/robustness")
    p.add_argument("--episodes", type=int, default=EPISODES)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    evaluate_checkpoints(args.runs_root, args.out_dir,
                         episodes=args.episodes, device=args.device)
