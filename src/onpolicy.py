"""
ON-POLICY TRAINING SCRIPT: PPO AND A2C
======================================
Member B's module for the CS-368 semester project. One call trains ONE run (one
algorithm, one environment, one seed) and writes, under `<out-root>/<run name>/`:

    config.json   every hyperparameter, the seed, the environment ID, library versions
    train.csv     step, episode_return, episode_length
    updates.csv   averaged optimisation diagnostics (policy loss, KL, clip fraction, ...)
    eval.csv      step, return_mean, return_std, length_mean
    best.pt       checkpoint with the best evaluation return, INCLUDING obs_rms
    DONE.json     written ONLY when the run finishes

The file layout and the CSV column names are fixed by the project's integration
contract (README section 7), so Member A's analysis notebook reads these runs
without knowing which code produced them.

PPO and A2C share every component here except the policy update: PPO takes many
clipped epochs over each rollout, A2C takes one unclipped gradient step. That is
the only intended difference, so the comparison isolates the effect of clipping
(research question RQ4).

Implemented from scratch in PyTorch. Hyperparameter defaults follow the original
papers and the CleanRL MuJoCo reference configuration.

References
    Schulman et al., "Proximal Policy Optimization Algorithms", arXiv:1707.06347
    Schulman et al., "High-Dimensional Continuous Control Using GAE", ICLR 2016
    Mnih et al., "Asynchronous Methods for Deep Reinforcement Learning", ICML 2016
"""

import argparse
import csv
import json
import os
import random
import shutil
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import gymnasium as gym
from gymnasium.vector import AutoresetMode
import gymnasium.wrappers.vector as vector_wrappers

warnings.filterwarnings("ignore")  # gymnasium resets warning filters on import

# Environment keys are lower case everywhere (folder names, CSV columns, figures),
# matching the convention used by Member A's off-policy module.
ENV_IDS = {"walker2d": "Walker2d-v4", "hopper": "Hopper-v4", "pendulum": "Pendulum-v1"}

# Observations and rewards are clipped to this range after normalisation. Without
# a clip, a single outlier early in training can produce a huge normalised value
# and destabilise the first few updates.
CLIP_OBS = 10.0
CLIP_REWARD = 10.0


# ============================================================================
# ENVIRONMENT CONSTRUCTION
# ============================================================================
def resolve_env_id(key):
    """Map a short key to a Gymnasium ID, falling back from -v4 to -v5.

    Member A's module uses the same fallback, so both modules agree on the
    environment version even if one machine has a different Gymnasium build.
    """
    env_id = ENV_IDS.get(key, key)
    try:
        gym.make(env_id).close()
        return env_id
    except Exception:
        if env_id.endswith("-v4"):
            alt = env_id[:-3] + "-v5"
            gym.make(alt).close()
            return alt
        raise


def _sub_env(env_id, render_mode=None):
    """One environment instance for the vector env.

    `RecordEpisodeStatistics` is applied per sub-environment so that the vector
    env reports a completed episode's true return and length in `infos`, even
    though the reward the agent learns from is normalised further up the stack.
    `ClipAction` guarantees the correctness check "every action sent to the
    environment lies in [-1, 1]": the Gaussian policy is unbounded, so an
    unclipped sample could otherwise leave the action space.
    """
    env = gym.make(env_id, render_mode=render_mode)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = gym.wrappers.ClipAction(env)
    return env


def make_train_envs(env_id, num_envs, seed, gamma, obs_norm=True, reward_norm=True):
    """Build the training vector environment and return (envs, obs_norm_wrapper).

    Layout
        SyncVectorEnv(num_envs)            4 copies stepped in lockstep on CPU
          -> NormalizeObservation          running mean/var over ALL sub-envs
          -> TransformObservation          clip to [-CLIP_OBS, CLIP_OBS]
          -> NormalizeReward               divide by the std of the discounted return
          -> TransformReward               clip to [-CLIP_REWARD, CLIP_REWARD]

    The normalisation wrappers are applied at the VECTOR level, not inside each
    sub-environment. That matters: a per-sub-env wrapper keeps four independent
    running statistics, which would make "the" observation normaliser stored in
    `best.pt` ambiguous. At the vector level there is exactly one `obs_rms`
    shared by all four environments, which is what gets checkpointed.

    Autoreset mode is NEXT_STEP (the Gymnasium 1.x default, and the only mode the
    vector observation wrappers accept). Under NEXT_STEP, the observation
    returned on the step that ends an episode is the episode's TRUE final
    observation, which is exactly the state needed to bootstrap a time-limit
    truncation. The price is one dummy transition per episode end (reward 0, no
    done flag) on the following step; `collect_rollout` flags those and
    `compute_gae` and the losses exclude them.
    """
    envs = gym.vector.SyncVectorEnv(
        [lambda: _sub_env(env_id) for _ in range(num_envs)],
        autoreset_mode=AutoresetMode.NEXT_STEP,
    )
    obs_normalizer = None
    if obs_norm:
        obs_normalizer = vector_wrappers.NormalizeObservation(envs)
        envs = vector_wrappers.TransformObservation(
            obs_normalizer,
            lambda o: np.clip(o, -CLIP_OBS, CLIP_OBS),
            observation_space=obs_normalizer.observation_space,
        )
    if reward_norm:
        envs = vector_wrappers.NormalizeReward(envs, gamma=gamma)
        envs = vector_wrappers.TransformReward(
            envs, lambda r: np.clip(r, -CLIP_REWARD, CLIP_REWARD)
        )
    envs.reset(seed=[seed + i for i in range(num_envs)])
    envs.action_space.seed(seed)
    return envs, obs_normalizer


def make_eval_env(env_id, obs_rms=None, render_mode=None):
    """Build a single evaluation environment with FROZEN observation statistics.

    Evaluation, robustness testing and video recording must all see exactly the
    normalisation the policy was trained with, and must not let evaluation data
    leak into those statistics. So the saved `obs_rms` is copied in and updating
    is switched off.

    Reward normalisation is deliberately absent: evaluation reports the
    environment's own reward, which is what the report compares against the
    random baseline and against Member A's runs.
    """
    env = _sub_env(env_id, render_mode=render_mode)
    normalizer = None
    if obs_rms is not None:
        normalizer = gym.wrappers.NormalizeObservation(env)
        load_obs_rms(normalizer, obs_rms)
        freeze_obs_norm(normalizer)
        env = gym.wrappers.TransformObservation(
            normalizer,
            lambda o: np.clip(o, -CLIP_OBS, CLIP_OBS),
            normalizer.observation_space,
        )
    return env, normalizer


# ============================================================================
# OBSERVATION-NORMALISATION STATISTICS (SAVED WITH THE CHECKPOINT)
# ============================================================================
def dump_obs_rms(normalizer):
    """Extract the running mean/var so they can be stored inside best.pt."""
    if normalizer is None:
        return None
    rms = normalizer.obs_rms
    return {
        "mean": np.asarray(rms.mean, dtype=np.float64).copy(),
        "var": np.asarray(rms.var, dtype=np.float64).copy(),
        "count": float(rms.count),
    }


def load_obs_rms(normalizer, obs_rms):
    """Copy saved statistics into a NormalizeObservation wrapper."""
    if normalizer is None or obs_rms is None:
        return
    normalizer.obs_rms.mean = np.asarray(obs_rms["mean"], dtype=np.float64).copy()
    normalizer.obs_rms.var = np.asarray(obs_rms["var"], dtype=np.float64).copy()
    normalizer.obs_rms.count = float(obs_rms["count"])


def freeze_obs_norm(normalizer):
    """Stop the wrapper updating its statistics.

    Gymnasium 1.x exposes this as the `update_running_mean` property; older
    builds used a `training` attribute. Both are handled so the checkpoint can
    be replayed on either.
    """
    if normalizer is None:
        return
    try:
        normalizer.update_running_mean = False
    except AttributeError:
        pass
    if hasattr(normalizer, "training"):
        normalizer.training = False


# ============================================================================
# NETWORKS
# ============================================================================
def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    """Orthogonal initialisation, as used by the PPO reference implementations.

    Orthogonal weights keep the norm of the forward signal and of the
    backpropagated gradient roughly constant across layers, which avoids the
    vanishing/exploding activations a deep tanh stack can otherwise show. The
    gain is chosen per layer:
        sqrt(2)  hidden layers   - compensates for tanh shrinking the signal
        0.01     actor head      - starts the policy very close to its mean, so
                                   the first actions are small and the agent does
                                   not thrash the joints before it has learned
        1.0      critic head     - value outputs should start at unit scale
    """
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    """Gaussian actor and a separate value critic, both 2x64 with Tanh.

    The policy is a diagonal Gaussian whose mean depends on the state and whose
    log standard deviation is a free parameter, shared across states. A
    state-independent log-std is the standard choice for MuJoCo control: it gives
    the agent a single global exploration scale that anneals as training reduces
    it, instead of letting the network collapse the variance in some states only.

    Actor and critic are separate networks (no shared trunk), which avoids the
    policy and value losses fighting over shared features.
    """

    def __init__(self, obs_dim, act_dim, hidden=64):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, act_dim), std=0.01),
        )
        # log-std starts at 0, i.e. a standard deviation of 1 per action dimension.
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def get_value(self, x):
        return self.critic(x).squeeze(-1)

    def get_action_and_value(self, x, action=None, deterministic=False):
        """Return (action, log-prob, entropy, value).

        Passing `action` re-evaluates a stored action under the CURRENT policy,
        which is what the PPO ratio needs. `deterministic=True` returns the
        distribution mean and is used for every evaluation episode.
        """
        mean = self.actor_mean(x)
        if deterministic:
            return mean, None, None, self.get_value(x)
        log_std = self.actor_logstd.expand_as(mean)
        dist = Normal(mean, torch.exp(log_std))
        if action is None:
            action = dist.sample()
        # Summing over action dimensions = log-prob of the joint diagonal Gaussian.
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.get_value(x)


# ============================================================================
# GENERALISED ADVANTAGE ESTIMATION
# ============================================================================
def compute_gae(rewards, values, terminated, truncated, autoreset,
                bootstrap_value, gamma, gae_lambda):
    """Generalised Advantage Estimation over one rollout.

    GAE interpolates between a one-step TD error (low variance, biased by the
    critic) and the full Monte-Carlo return (unbiased, high variance). The
    parameter lambda picks the trade-off: lambda = 0 is pure TD, lambda = 1 is
    Monte-Carlo. With a one-step temporal-difference error

        delta_t = r_t + gamma * V(s_{t+1}) * (1 - terminated_t) - V(s_t)

    the advantage is the discounted sum of future deltas

        A_t = delta_t + (gamma * lambda) * A_{t+1}

    truncated while the episode continues.

    Termination vs truncation
        Only a true termination (the robot fell) means there is no future
        return, so only `terminated` zeroes the bootstrap term. A 1,000-step
        time limit is a `truncated` flag: the episode would have continued, so
        the target MUST still bootstrap from V of the final observation,
        otherwise every long, successful episode is taught that its last state
        was worthless. The GAE trace itself stops at both, because no further
        reward from this rollout belongs to this episode.

    Autoreset steps
        Under NEXT_STEP autoreset the step after an episode end is a placeholder:
        the environment ignores the action, returns the reset observation and a
        reward of exactly 0. It is not a real transition, so it gets zero
        advantage, is excluded from the losses, and breaks the trace.

    Shapes: every argument is (num_steps, num_envs); returns two arrays of the
    same shape.
    """
    num_steps = rewards.shape[0]
    advantages = np.zeros_like(rewards)
    last_gae = np.zeros(rewards.shape[1], dtype=np.float64)

    for t in reversed(range(num_steps)):
        # V(s_{t+1}). Under NEXT_STEP autoreset the observation stored at t+1 IS
        # the next state of step t (the true final observation when the episode
        # ended there), so the critic value already computed for t+1 is reused
        # and no extra forward pass is needed. Only the final step needs the
        # separately computed bootstrap.
        next_value = bootstrap_value if t == num_steps - 1 else values[t + 1]

        # Not a real transition: no advantage, and the trace restarts.
        dummy = autoreset[t]
        continues = (1.0 - terminated[t]) * (1.0 - truncated[t])
        delta = rewards[t] + gamma * next_value * (1.0 - terminated[t]) - values[t]
        last_gae = delta + gamma * gae_lambda * continues * last_gae
        last_gae = np.where(dummy, 0.0, last_gae)
        advantages[t] = last_gae

    # The critic regresses onto advantage + value, i.e. the lambda-return.
    returns = advantages + values
    return advantages, returns


# ============================================================================
# EVALUATION
# ============================================================================
@torch.no_grad()
def evaluate(agent, env_id, episodes, seed, obs_rms, device):
    """Deterministic policy, separate environment, frozen normalisation.

    Episode seeds follow Member A's convention (`seed + 10_000 + ep`) so that a
    rerun of the same configuration reproduces the same evaluation episodes.
    """
    env, _ = make_eval_env(env_id, obs_rms=obs_rms)
    rets, lens = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + 10_000 + ep)
        done, total, length = False, 0.0, 0
        while not done:
            x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            action = agent.get_action_and_value(x, deterministic=True)[0]
            obs, reward, term, trunc, _ = env.step(action.squeeze(0).cpu().numpy())
            total += reward
            length += 1
            done = term or trunc
        rets.append(total)
        lens.append(length)
    env.close()
    return float(np.mean(rets)), float(np.std(rets)), float(np.mean(lens))


# ============================================================================
# ROLLOUT COLLECTION
# ============================================================================
def collect_rollout(envs, agent, state, num_steps, num_envs, obs_dim, act_dim, device,
                    global_step=0):
    """Run the policy for `num_steps` in each environment and store the batch.

    `state` carries (next_obs, prev_episode_end) across calls so rollouts chain
    together without resetting the environments.

    Returns the stored tensors, the updated state, the list of finished episodes
    as (step, return, length) for train.csv, and the number of real
    (non-autoreset) transitions.
    """
    obs_buf = np.zeros((num_steps, num_envs, obs_dim), dtype=np.float32)
    act_buf = np.zeros((num_steps, num_envs, act_dim), dtype=np.float32)
    logp_buf = np.zeros((num_steps, num_envs), dtype=np.float64)
    val_buf = np.zeros((num_steps, num_envs), dtype=np.float64)
    rew_buf = np.zeros((num_steps, num_envs), dtype=np.float64)
    term_buf = np.zeros((num_steps, num_envs), dtype=np.float64)
    trunc_buf = np.zeros((num_steps, num_envs), dtype=np.float64)
    auto_buf = np.zeros((num_steps, num_envs), dtype=bool)

    next_obs, prev_end = state
    episodes = []
    real_steps = 0

    for t in range(num_steps):
        # A step is a placeholder exactly when the previous step ended an episode.
        auto_buf[t] = prev_end
        obs_buf[t] = next_obs

        with torch.no_grad():
            x = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
            action, logprob, _, value = agent.get_action_and_value(x)
        act_buf[t] = action.cpu().numpy()
        logp_buf[t] = logprob.cpu().numpy()
        val_buf[t] = value.cpu().numpy()

        next_obs, reward, term, trunc, infos = envs.step(act_buf[t])
        rew_buf[t] = reward
        term_buf[t] = term.astype(np.float64)
        trunc_buf[t] = trunc.astype(np.float64)
        real_steps += int(np.sum(~prev_end))

        # Episode statistics come from the per-sub-env RecordEpisodeStatistics
        # wrapper and report the environment's OWN reward, not the normalised one.
        if "episode" in infos:
            finished = np.asarray(infos["_episode"])
            ep_returns = np.asarray(infos["episode"]["r"], dtype=np.float64)
            ep_lengths = np.asarray(infos["episode"]["l"], dtype=np.int64)
            at_step = global_step + real_steps
            for i in np.flatnonzero(finished):
                episodes.append((at_step, float(ep_returns[i]), int(ep_lengths[i])))

        prev_end = np.asarray(term) | np.asarray(trunc)

    batch = {
        "obs": obs_buf, "actions": act_buf, "logprobs": logp_buf, "values": val_buf,
        "rewards": rew_buf, "terminated": term_buf, "truncated": trunc_buf,
        "autoreset": auto_buf,
    }
    return batch, (next_obs, prev_end), episodes, real_steps


# ============================================================================
# POLICY UPDATE
# ============================================================================
def update_policy(agent, optimizer, batch, advantages, returns, args, device):
    """One optimisation phase over a rollout. Returns averaged diagnostics.

    PPO (update_epochs > 1, clip_coef set)
        The surrogate objective uses the probability ratio
        rho = pi_new(a|s) / pi_old(a|s) and maximises

            L = min(rho * A, clip(rho, 1 - eps, 1 + eps) * A)

        Taking the minimum of the clipped and unclipped term makes the objective
        a pessimistic bound: when an update would move the policy far in a
        direction the advantage likes, the clipped branch caps the gain, so a
        single rollout cannot push the policy arbitrarily far. That is what lets
        PPO reuse one batch of on-policy data for several epochs.

    A2C (update_epochs == 1, no clipping)
        The same advantage with the plain policy-gradient loss -log pi(a|s) * A,
        one gradient step per rollout.

    Value clipping (PPO only, --clip-vloss)
        The value loss is also computed in a clipped and an unclipped form and
        the larger of the two is used, so the critic cannot jump far from the
        predictions the rollout was collected under either.
    """
    # Flatten (num_steps, num_envs, ...) -> (batch, ...) and drop placeholder steps.
    real = ~batch["autoreset"].reshape(-1)
    n_real = int(real.sum())
    if n_real < 2:
        return {}

    def flat(x, dtype=torch.float32):
        arr = x.reshape(-1, *x.shape[2:])[real]
        return torch.as_tensor(arr, dtype=dtype, device=device)

    b_obs = flat(batch["obs"])
    b_actions = flat(batch["actions"])
    b_logprobs = flat(batch["logprobs"])
    b_values = flat(batch["values"])
    b_advantages = flat(advantages)
    b_returns = flat(returns)

    # A2C takes one gradient step over the whole rollout; PPO splits it up.
    minibatch_size = args.minibatch_size or n_real
    stats = {}
    clipfracs = []
    indices = np.arange(n_real)

    for epoch in range(args.update_epochs):
        np.random.shuffle(indices)
        for start in range(0, n_real, minibatch_size):
            mb = indices[start:start + minibatch_size]
            if len(mb) < 2:
                continue
            mb_idx = torch.as_tensor(mb, dtype=torch.long, device=device)

            _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                b_obs[mb_idx], b_actions[mb_idx]
            )
            logratio = newlogprob - b_logprobs[mb_idx]
            ratio = logratio.exp()

            with torch.no_grad():
                # Schulman's low-variance estimator of KL(pi_old || pi_new).
                approx_kl = ((ratio - 1) - logratio).mean().item()
                if args.clip_coef is not None:
                    # Fraction of samples the clip would actually bite on.
                    # A2C has no clip_coef at all, so there is nothing to report.
                    clipfracs.append(
                        ((ratio - 1.0).abs() > args.clip_coef).float().mean().item()
                    )

            mb_adv = b_advantages[mb_idx]
            if args.norm_adv:
                # Zero-mean/unit-std advantages keep the gradient scale steady
                # across rollouts whose returns differ in magnitude.
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

            if args.algo == "ppo":
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(
                    ratio, 1 - args.clip_coef, 1 + args.clip_coef
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
            else:
                # A2C: no ratio, no clipping. newlogprob equals b_logprobs on the
                # single epoch, so this is the plain policy gradient.
                pg_loss = -(mb_adv * newlogprob).mean()

            mb_returns = b_returns[mb_idx]
            if args.algo == "ppo" and args.clip_vloss:
                v_unclipped = (newvalue - mb_returns) ** 2
                v_clipped = b_values[mb_idx] + torch.clamp(
                    newvalue - b_values[mb_idx], -args.clip_coef, args.clip_coef
                )
                v_loss = 0.5 * torch.max(v_unclipped, (v_clipped - mb_returns) ** 2).mean()
            else:
                v_loss = 0.5 * ((newvalue - mb_returns) ** 2).mean()

            entropy_loss = entropy.mean()
            loss = pg_loss - args.ent_coef * entropy_loss + args.vf_coef * v_loss

            optimizer.zero_grad()
            loss.backward()
            # Global gradient-norm clipping: one pathological batch cannot
            # produce an arbitrarily large parameter step.
            grad_norm = nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
            optimizer.step()

            stats.setdefault("policy_loss", []).append(pg_loss.item())
            stats.setdefault("value_loss", []).append(v_loss.item())
            stats.setdefault("entropy", []).append(entropy_loss.item())
            stats.setdefault("approx_kl", []).append(approx_kl)
            stats.setdefault("grad_norm", []).append(float(grad_norm))

        if args.target_kl is not None and stats.get("approx_kl") \
                and stats["approx_kl"][-1] > args.target_kl:
            break

    # Explained variance: how much of the return's variance the critic captures.
    # 1.0 is perfect, 0.0 is no better than predicting the mean, negative is worse.
    y_true = b_returns.detach().cpu().numpy()
    y_pred = b_values.detach().cpu().numpy()
    var_y = np.var(y_true)
    explained = float("nan") if var_y == 0 else float(1 - np.var(y_true - y_pred) / var_y)

    out = {k: float(np.mean(v)) for k, v in stats.items()}
    out["clipfrac"] = float(np.mean(clipfracs)) if clipfracs else 0.0
    out["explained_variance"] = explained
    out["real_frac"] = n_real / real.size
    return out


# ============================================================================
# TRAINING LOOP
# ============================================================================
def run_name(algo, env, seed, tag=""):
    """Member B's working folder name, e.g. ppo_walker2d_seed1.

    Member A's module and the integration contract use `_s{seed}` instead;
    `src/contract.py` publishes a renamed copy of every finished run into
    `results/` so both conventions are satisfied without either member editing
    the other's code.
    """
    return f"{algo}_{env}{'_' + tag if tag else ''}_seed{seed}"


def train(a):
    name = a.name or run_name(a.algo, a.env, a.seed, a.tag)
    run_dir = os.path.join(a.out_root, name)
    if os.path.exists(os.path.join(run_dir, "DONE.json")):
        print(f"[{name}] already DONE, skipping", flush=True)
        return run_dir
    if os.path.exists(run_dir):  # incomplete earlier attempt: start fresh
        shutil.rmtree(run_dir)
    os.makedirs(run_dir)

    # ---- reproducibility and threads ---------------------------------------
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    device = torch.device(
        "cuda" if (a.device == "auto" and torch.cuda.is_available())
        else ("cpu" if a.device == "auto" else a.device)
    )

    env_id = resolve_env_id(a.env)
    envs, obs_normalizer = make_train_envs(
        env_id, a.num_envs, a.seed, a.gamma,
        obs_norm=a.obs_norm, reward_norm=a.reward_norm,
    )
    obs_dim = int(np.prod(envs.single_observation_space.shape))
    act_dim = int(np.prod(envs.single_action_space.shape))

    agent = Agent(obs_dim, act_dim, hidden=a.hidden).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=a.lr, eps=1e-5)

    batch_size = a.num_steps * a.num_envs

    cfg = {k: (str(v) if isinstance(v, torch.device) else v) for k, v in vars(a).items()}
    cfg.update(
        env_id=env_id, run_name=name, batch_size=batch_size, device=str(device),
        obs_dim=obs_dim, act_dim=act_dim,
        autoreset_mode="NEXT_STEP", clip_obs=CLIP_OBS, clip_reward=CLIP_REWARD,
        torch=torch.__version__, gymnasium=gym.__version__,
    )
    json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w"), indent=2)

    # ---- log files (columns fixed by the integration contract) -------------
    f_train = open(os.path.join(run_dir, "train.csv"), "w", newline="")
    f_eval = open(os.path.join(run_dir, "eval.csv"), "w", newline="")
    f_upd = open(os.path.join(run_dir, "updates.csv"), "w", newline="")
    w_train, w_eval, w_upd = csv.writer(f_train), csv.writer(f_eval), csv.writer(f_upd)
    w_train.writerow(["step", "episode_return", "episode_length"])
    w_eval.writerow(["step", "return_mean", "return_std", "length_mean"])
    upd_keys = None

    writer = None
    if a.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(os.path.join(a.tensorboard, name))
        writer.add_text(
            "config",
            "\n".join(f"|{k}|{v}|" for k, v in cfg.items()),
            0,
        )

    state = (envs.reset(seed=[a.seed + i for i in range(a.num_envs)])[0],
             np.zeros(a.num_envs, dtype=bool))

    global_step = 0          # real environment transitions (placeholders excluded)
    next_eval = a.eval_every
    last_grid = 0            # last grid point written to eval.csv (no duplicates)
    best, evals = -np.inf, []
    t0 = time.time()
    iteration = 0
    # Total iterations are estimated from the batch size; a few percent of steps
    # are autoreset placeholders, so the loop is driven by global_step, not by
    # this count. It is only used for the learning-rate schedule.
    est_iterations = max(1, a.steps // batch_size)

    while global_step < a.steps:
        iteration += 1

        # ---- (a) linear learning-rate decay --------------------------------
        if a.anneal_lr:
            frac = max(0.0, 1.0 - global_step / a.steps)
            optimizer.param_groups[0]["lr"] = frac * a.lr

        # ---- (b) collect a rollout -----------------------------------------
        batch, state, episodes, real_steps = collect_rollout(
            envs, agent, state, a.num_steps, a.num_envs, obs_dim, act_dim, device,
            global_step=global_step,
        )
        global_step += real_steps

        for ep_step, ep_return, ep_length in episodes:
            w_train.writerow([ep_step, round(ep_return, 3), ep_length])

        # ---- (c) bootstrap value for the final state and run GAE -----------
        with torch.no_grad():
            x = torch.as_tensor(state[0], dtype=torch.float32, device=device)
            bootstrap_value = agent.get_value(x).cpu().numpy().astype(np.float64)

        advantages, returns = compute_gae(
            batch["rewards"], batch["values"], batch["terminated"], batch["truncated"],
            batch["autoreset"], bootstrap_value, a.gamma, a.gae_lambda,
        )

        # ---- (d) optimise ---------------------------------------------------
        diag = update_policy(agent, optimizer, batch, advantages, returns, a, device)

        if diag:
            if upd_keys is None:
                upd_keys = list(diag)
                w_upd.writerow(["step"] + upd_keys)
            w_upd.writerow([global_step] + [round(float(diag[k]), 5) for k in upd_keys])
            if writer is not None:
                for k, v in diag.items():
                    writer.add_scalar(f"losses/{k}", v, global_step)
                writer.add_scalar("charts/learning_rate",
                                  optimizer.param_groups[0]["lr"], global_step)
        if episodes and writer is not None:
            writer.add_scalar("charts/episodic_return",
                              float(np.mean([e[1] for e in episodes])), global_step)
            writer.add_scalar("charts/episodic_length",
                              float(np.mean([e[2] for e in episodes])), global_step)

        # ---- (e) evaluate, checkpoint, flush -------------------------------
        # Evaluation can only happen on a rollout boundary, which never lands
        # exactly on a multiple of eval_every. The trigger fires at whichever
        # boundary is NEAREST the grid point (hence the half-rollout lookahead),
        # and eval.csv records the grid value. That keeps the recorded step
        # unbiased and, more importantly, identical for every seed and for both
        # members' runs, which is what the shared analysis code joins on.
        if global_step + batch_size // 2 >= next_eval or global_step >= a.steps:
            grid_step = min(int(round(next_eval / a.eval_every)) * a.eval_every, a.steps)
            if global_step >= a.steps:
                grid_step = a.steps
            if grid_step <= last_grid:
                # The budget's last grid point was already evaluated on an
                # earlier boundary; do not write it twice.
                break
            last_grid = grid_step
            obs_rms = dump_obs_rms(obs_normalizer)
            mean, std, length = evaluate(
                agent, env_id, a.eval_episodes, a.seed, obs_rms, device
            )
            evals.append(mean)
            w_eval.writerow([grid_step, round(mean, 3), round(std, 3), round(length, 1)])
            for f in (f_train, f_eval, f_upd):
                f.flush()
            if writer is not None:
                writer.add_scalar("eval/return_mean", mean, grid_step)
                writer.add_scalar("eval/length_mean", length, grid_step)
                # the true step the evaluation ran at, for auditing the grid
                writer.add_scalar("eval/true_step", global_step, grid_step)

            if mean > best:
                best = mean
                # The checkpoint carries the observation statistics, so the
                # policy can be replayed later with exactly the normalisation it
                # was trained under.
                torch.save(
                    {
                        "agent": agent.state_dict(),
                        "obs_rms": obs_rms,
                        "obs_dim": obs_dim,
                        "act_dim": act_dim,
                        "hidden": a.hidden,
                        "env_id": env_id,
                        "algo": a.algo,
                        "seed": a.seed,
                        "step": grid_step,
                        "eval_return": mean,
                    },
                    os.path.join(run_dir, "best.pt"),
                )

            sps = global_step / (time.time() - t0)
            eta = (a.steps - global_step) / sps / 60
            print(
                f"[{name}] step {global_step:>7,}/{a.steps:,} | eval {mean:8.1f} +/- {std:6.1f} | "
                f"len {length:6.1f} | {sps:4.0f} steps/s | ETA {eta:5.1f} min",
                flush=True,
            )
            # Advance past the grid point just written so it cannot be emitted
            # twice, then skip any further points already overtaken.
            next_eval = grid_step + a.eval_every
            while next_eval + batch_size // 2 <= global_step:
                next_eval += a.eval_every

    for f in (f_train, f_eval, f_upd):
        f.close()
    envs.close()
    if writer is not None:
        writer.close()

    done = {
        "final_return": float(np.mean(evals[-3:])) if evals else float("nan"),
        "best_return": float(best),
        "steps": a.steps,
        "minutes": round((time.time() - t0) / 60, 1),
        "steps_per_sec": round(global_step / (time.time() - t0), 1),
        "platform": a.platform,
        "device": str(device),
    }
    json.dump(done, open(os.path.join(run_dir, "DONE.json"), "w"), indent=2)
    print(f"[{name}] DONE: final return {done['final_return']:.1f} "
          f"in {done['minutes']} min", flush=True)
    return run_dir


# ============================================================================
# CHECKPOINT LOADING (used by robustness, videos and the notebooks)
# ============================================================================
def load_agent(checkpoint_path, device="cpu"):
    """Rebuild the agent and return (agent, obs_rms, checkpoint dict)."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    agent = Agent(ckpt["obs_dim"], ckpt["act_dim"], hidden=ckpt.get("hidden", 64)).to(device)
    agent.load_state_dict(ckpt["agent"])
    agent.eval()
    return agent, ckpt.get("obs_rms"), ckpt


# ============================================================================
# COMMAND-LINE ARGUMENTS (DEFAULTS: ORIGINAL PAPERS + CLEANRL MUJOCO CONFIG)
# ============================================================================
def build_parser():
    p = argparse.ArgumentParser(description="Train PPO or A2C on a MuJoCo task.")
    p.add_argument("--algo", choices=["ppo", "a2c"], required=True)
    p.add_argument("--env", required=True, help="walker2d | hopper | pendulum")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--lr", type=float, default=None,
                   help="default 3e-4 for PPO, 7e-4 for A2C")
    p.add_argument("--tag", default="")
    p.add_argument("--name", default="")
    p.add_argument("--out-root", default="outputs_member_b/runs")
    p.add_argument("--tensorboard", default="outputs_member_b/tensorboard",
                   help="empty string disables TensorBoard logging")
    p.add_argument("--platform", default="unknown")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)

    # --- shared architecture and rollout ---
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--num-steps", type=int, default=None,
                   help="per environment; default 512 for PPO, 5 for A2C")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--anneal-lr", dest="anneal_lr", action="store_true", default=True)
    p.add_argument("--no-anneal-lr", dest="anneal_lr", action="store_false")
    p.add_argument("--norm-adv", dest="norm_adv", action="store_true", default=True)
    p.add_argument("--no-norm-adv", dest="norm_adv", action="store_false")

    # --- PPO only ---
    p.add_argument("--update-epochs", type=int, default=None,
                   help="default 10 for PPO, 1 for A2C")
    p.add_argument("--minibatch-size", type=int, default=64)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--clip-vloss", dest="clip_vloss", action="store_true", default=True)
    p.add_argument("--no-clip-vloss", dest="clip_vloss", action="store_false")
    p.add_argument("--target-kl", type=float, default=None)

    # --- normalisation (ablation study) ---
    p.add_argument("--no-obs-norm", dest="obs_norm", action="store_false", default=True,
                   help="disable observation normalisation (ablation)")
    p.add_argument("--no-reward-norm", dest="reward_norm", action="store_false", default=True)

    # --- evaluation ---
    p.add_argument("--eval-every", type=int, default=10_000)
    p.add_argument("--eval-episodes", type=int, default=5)
    return p


def apply_algo_defaults(a):
    """Fill in the per-algorithm defaults the parser left as None.

    PPO: lr 3e-4, 512 steps per env (batch 2,048), 10 epochs of minibatch 64.
    A2C: lr 7e-4, 5 steps per env (batch 20), a single full-batch update.
    """
    if a.lr is None:
        a.lr = 3e-4 if a.algo == "ppo" else 7e-4
    if a.num_steps is None:
        a.num_steps = 512 if a.algo == "ppo" else 5
    if a.update_epochs is None:
        a.update_epochs = 10 if a.algo == "ppo" else 1
    if a.algo == "a2c":
        # A2C has no clipping anywhere and takes one full-batch step, so the
        # clipping and minibatch settings do not apply. They are set to None
        # rather than left at PPO's values, so each run's config.json records
        # honestly what the algorithm actually used.
        a.clip_vloss = False
        a.clip_coef = None
        a.minibatch_size = None
    return a


if __name__ == "__main__":
    train(apply_algo_defaults(build_parser().parse_args()))
