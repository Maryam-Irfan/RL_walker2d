"""
EVALUATION UTILITIES FOR THE ON-POLICY MODULE
=============================================
Three jobs that all reuse a trained `best.pt` (or no policy at all):

    random_baseline()   uniform-random policy over 50 episodes, the lower
                        reference for the reward-maximisation rubric item
    record_video()      an .mp4 rollout of a trained policy, rendered headlessly
    evaluate_run()      re-evaluate a saved checkpoint in the default environment

Everything that loads a checkpoint also loads the observation statistics stored
inside it and freezes them, so the policy sees exactly the normalisation it was
trained under.
"""

import json
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch

# MuJoCo picks its OpenGL backend when the first rendering context is created,
# so the choice has to be made before any environment is rendered.
_GL_BACKEND = None


def pick_gl_backend(preferred=("egl", "osmesa", "glfw")):
    """Select a headless OpenGL backend for MuJoCo and return its name.

    Kaggle and Colab images normally provide EGL; OSMesa is the pure-software
    fallback. If the user has already set MUJOCO_GL, that choice is respected.
    Returns None when no backend can render, in which case video recording is
    skipped and the rest of the pipeline continues.
    """
    global _GL_BACKEND
    if _GL_BACKEND is not None:
        return _GL_BACKEND
    if os.environ.get("MUJOCO_GL"):
        _GL_BACKEND = os.environ["MUJOCO_GL"]
        return _GL_BACKEND

    import gymnasium as gym
    for backend in preferred:
        os.environ["MUJOCO_GL"] = backend
        try:
            env = gym.make("Hopper-v4", render_mode="rgb_array")
            env.reset(seed=0)
            frame = np.asarray(env.render())
            env.close()
            if frame.ndim == 3 and frame.size > 0:
                _GL_BACKEND = backend
                return backend
        except Exception:
            continue
    os.environ.pop("MUJOCO_GL", None)
    _GL_BACKEND = None
    return None


# ============================================================================
# RANDOM-POLICY BASELINE
# ============================================================================
def random_baseline(env_key, episodes=50, out_path=None, seed=0):
    """Uniform random actions, reported in the project's agreed JSON format.

    Keys are exactly `return_mean, return_std, length_mean, episodes`, matching
    `results/random_{env}.json` in the integration contract, so Member A's
    analysis notebook reads it without modification.
    """
    import gymnasium as gym
    from src.onpolicy import resolve_env_id

    env_id = resolve_env_id(env_key)
    env = gym.make(env_id)
    env.action_space.seed(seed)
    rets, lens = [], []
    for ep in range(episodes):
        env.reset(seed=ep)
        done, total, length = False, 0.0, 0
        while not done:
            _, reward, term, trunc, _ = env.step(env.action_space.sample())
            total += reward
            length += 1
            done = term or trunc
        rets.append(total)
        lens.append(length)
    env.close()

    stats = {
        "return_mean": float(np.mean(rets)),
        "return_std": float(np.std(rets)),
        "length_mean": float(np.mean(lens)),
        "episodes": int(episodes),
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        json.dump(stats, open(out_path, "w"), indent=2)
    return stats


# ============================================================================
# RE-EVALUATE A SAVED CHECKPOINT
# ============================================================================
def evaluate_run(checkpoint_path, episodes=10, seed=1, device="cpu"):
    """Evaluate a saved policy in the unmodified environment."""
    from src.onpolicy import load_agent, evaluate

    agent, obs_rms, ckpt = load_agent(checkpoint_path, device=device)
    mean, std, length = evaluate(
        agent, ckpt["env_id"], episodes, seed, obs_rms, torch.device(device)
    )
    return {"return_mean": mean, "return_std": std, "length_mean": length,
            "episodes": episodes, "env_id": ckpt["env_id"], "algo": ckpt["algo"],
            "seed": ckpt["seed"]}


# ============================================================================
# VIDEO RECORDING
# ============================================================================
@torch.no_grad()
def record_video(checkpoint_path, video_dir, episodes=1, name_prefix=None,
                 width=1280, height=720, device="cpu", seed=12_345):
    """Render a trained policy to .mp4 using the deterministic action.

    Returns the list of files written, or an empty list when no OpenGL backend
    is available (the pipeline treats videos as optional, as the project plan
    does).
    """
    import gymnasium as gym
    from src.onpolicy import load_agent, make_eval_env, load_obs_rms, freeze_obs_norm, CLIP_OBS

    backend = pick_gl_backend()
    if backend is None:
        print("  no OpenGL backend available; skipping video")
        return []

    agent, obs_rms, ckpt = load_agent(checkpoint_path, device=device)
    env_id = ckpt["env_id"]
    name_prefix = name_prefix or f"{ckpt['algo']}_{env_id.split('-')[0].lower()}_s{ckpt['seed']}"
    video_dir = Path(video_dir)
    video_dir.mkdir(parents=True, exist_ok=True)

    # Build the render env by hand so RecordVideo wraps the RAW environment
    # (it needs render()), with normalisation layered on top for the policy.
    env = gym.make(env_id, render_mode="rgb_array", width=width, height=height)
    env = gym.wrappers.RecordVideo(
        env, video_folder=str(video_dir), name_prefix=name_prefix,
        episode_trigger=lambda i: i < episodes, disable_logger=True,
    )
    env = gym.wrappers.RecordEpisodeStatistics(env)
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

    returns = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total = False, 0.0
        while not done:
            x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            action = agent.get_action_and_value(x, deterministic=True)[0]
            obs, reward, term, trunc, _ = env.step(action.squeeze(0).cpu().numpy())
            total += reward
            done = term or trunc
        returns.append(total)
    env.close()

    files = sorted(str(p) for p in video_dir.glob(f"{name_prefix}*.mp4"))
    print(f"  {name_prefix}: {len(files)} video(s), returns "
          f"{', '.join(f'{r:.0f}' for r in returns)} (backend {backend})")
    return files
