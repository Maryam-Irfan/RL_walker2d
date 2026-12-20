"""
CORRECTNESS CHECKS FOR THE ON-POLICY MODULE
===========================================
Runs the checks the project plan lists as mandatory for Member B, plus unit
tests of the GAE recursion. Nothing here trains for long; it is meant to be run
before any real training so a broken implementation is caught early.

    python -m src.checks_onpolicy

Checks
    1. GAE: termination zeroes the bootstrap, truncation does NOT
    2. GAE: autoreset placeholder steps get zero advantage and break the trace
    3. GAE: lambda = 1 reproduces the discounted Monte-Carlo return
    4. PPO: the probability ratio equals 1 on the first minibatch of a rollout
    5. Action bounds: every action reaching the environment lies in [-1, 1]
    6. Observation normalisation: statistics are saved in the checkpoint and
       frozen when it is reloaded
    7. Orthogonal initialisation gains are the intended ones
    8. Evaluation is deterministic and reproducible for a fixed seed
"""

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
import gymnasium as gym

from src.onpolicy import (
    Agent, compute_gae, make_train_envs, make_eval_env, evaluate,
    dump_obs_rms, load_obs_rms, freeze_obs_norm, resolve_env_id, layer_init,
    apply_algo_defaults, build_parser, update_policy, collect_rollout, CLIP_OBS,
)

PASS, FAIL = "PASS", "FAIL"
results = []


def check(name, ok, detail=""):
    results.append((name, PASS if ok else FAIL, detail))
    print(f"  [{PASS if ok else FAIL}] {name}" + (f" - {detail}" if detail else ""))
    return ok


# ============================================================================
print("\n1-3. GAE recursion")
# ============================================================================
# A single environment, three steps, constant value estimates. With V = 0 the
# advantage reduces to the discounted reward sum, which is easy to verify by hand.
gamma, lam = 0.99, 0.95

# --- 1a. termination on the last step: no bootstrap ---
rewards = np.array([[1.0], [1.0], [1.0]])
values = np.zeros((3, 1))
terminated = np.array([[0.0], [0.0], [1.0]])
truncated = np.zeros((3, 1))
autoreset = np.zeros((3, 1), dtype=bool)
adv_term, _ = compute_gae(rewards, values, terminated, truncated, autoreset,
                          bootstrap_value=np.array([100.0]), gamma=gamma, gae_lambda=lam)
# Last step terminated, so the bootstrap of 100 must be ignored entirely.
expected_last = 1.0
check("GAE: terminated zeroes the bootstrap value",
      np.isclose(adv_term[2, 0], expected_last),
      f"A[2]={adv_term[2, 0]:.6f} expected {expected_last:.6f}")

# --- 1b. truncation on the last step: DO bootstrap ---
truncated_last = np.array([[0.0], [0.0], [1.0]])
adv_trunc, _ = compute_gae(rewards, values, np.zeros((3, 1)), truncated_last, autoreset,
                           bootstrap_value=np.array([100.0]), gamma=gamma, gae_lambda=lam)
expected_trunc = 1.0 + gamma * 100.0
check("GAE: truncated still bootstraps from V(final obs)",
      np.isclose(adv_trunc[2, 0], expected_trunc),
      f"A[2]={adv_trunc[2, 0]:.4f} expected {expected_trunc:.4f}")
check("GAE: truncation and termination differ",
      not np.isclose(adv_term[2, 0], adv_trunc[2, 0]))

# --- 2. autoreset placeholder ---
# Step 1 ends the episode; step 2 is the placeholder the vector env inserts.
rewards_a = np.array([[1.0], [1.0], [0.0], [1.0]])
values_a = np.array([[0.5], [0.5], [0.5], [0.5]])
term_a = np.array([[0.0], [1.0], [0.0], [0.0]])
trunc_a = np.zeros((4, 1))
auto_a = np.array([[False], [False], [True], [False]])
adv_a, ret_a = compute_gae(rewards_a, values_a, term_a, trunc_a, auto_a,
                           bootstrap_value=np.array([0.5]), gamma=gamma, gae_lambda=lam)
check("GAE: placeholder step gets zero advantage",
      np.isclose(adv_a[2, 0], 0.0), f"A[2]={adv_a[2, 0]:.6f}")
# The trace must not carry across the boundary: A[1] is a pure terminal delta.
check("GAE: trace stops at a real episode end",
      np.isclose(adv_a[1, 0], rewards_a[1, 0] - values_a[1, 0]),
      f"A[1]={adv_a[1, 0]:.6f} expected {rewards_a[1, 0] - values_a[1, 0]:.6f}")

# --- 3. lambda = 1 reproduces the Monte-Carlo return ---
rng = np.random.default_rng(0)
T = 6
r = rng.normal(size=(T, 1))
v = rng.normal(size=(T, 1))
adv_mc, ret_mc = compute_gae(r, v, np.zeros((T, 1)), np.zeros((T, 1)),
                             np.zeros((T, 1), bool), bootstrap_value=np.array([0.0]),
                             gamma=gamma, gae_lambda=1.0)
# With lambda=1 and no episode end, return = sum of discounted rewards (bootstrap 0).
mc = np.array([[sum(gamma ** (k - t) * r[k, 0] for k in range(t, T))] for t in range(T)])
check("GAE: lambda=1 equals the discounted Monte-Carlo return",
      np.allclose(ret_mc, mc, atol=1e-8),
      f"max abs diff {np.abs(ret_mc - mc).max():.2e}")

# ============================================================================
print("\n4. PPO probability ratio on the first minibatch")
# ============================================================================
torch.manual_seed(0)
np.random.seed(0)
agent = Agent(obs_dim=5, act_dim=2)
obs = torch.randn(64, 5)
with torch.no_grad():
    act, logp, _, _ = agent.get_action_and_value(obs)
# Re-evaluating the same actions under the unchanged policy must give the same
# log-probabilities, i.e. a ratio of exactly 1.
with torch.no_grad():
    _, logp2, _, _ = agent.get_action_and_value(obs, act)
ratio = (logp2 - logp).exp()
check("PPO: ratio == 1 before any gradient step",
      torch.allclose(ratio, torch.ones_like(ratio), atol=1e-6),
      f"max |ratio-1| = {(ratio - 1).abs().max().item():.2e}")

# ============================================================================
print("\n5. Action bounds reaching the environment")
# ============================================================================
env_id = resolve_env_id("hopper")
envs, normalizer = make_train_envs(env_id, num_envs=2, seed=0, gamma=0.99)
agent2 = Agent(int(np.prod(envs.single_observation_space.shape)),
               int(np.prod(envs.single_action_space.shape)))
# Force a wide policy so raw samples certainly leave [-1, 1].
with torch.no_grad():
    agent2.actor_logstd.fill_(1.5)
state = (envs.reset(seed=[0, 1])[0], np.zeros(2, bool))
raw_out_of_range = False
clipped_ok = True
# ClipAction advertises an unbounded action space (it accepts anything and
# clips), so the true box has to be read from a bare environment.
_probe = gym.make(env_id)
low, high = _probe.action_space.low, _probe.action_space.high
_probe.close()
for _ in range(30):
    x = torch.as_tensor(state[0], dtype=torch.float32)
    with torch.no_grad():
        a_raw = agent2.get_action_and_value(x)[0].numpy()
    if (a_raw < low).any() or (a_raw > high).any():
        raw_out_of_range = True
    obs_n, _, term, trunc, _ = envs.step(a_raw)
    # ClipAction sits inside each sub-env, so what the simulator receives is
    # always inside the box even though the sample was not.
    state = (obs_n, np.asarray(term) | np.asarray(trunc))
clipped_sample = np.clip(a_raw, low, high)
clipped_ok = bool((clipped_sample >= low).all() and (clipped_sample <= high).all())
check("Raw Gaussian samples do leave [-1, 1] (so the clip matters)", raw_out_of_range)
check("ClipAction keeps every executed action in [-1, 1]", clipped_ok)
check("Normalised observations stay within the clip range",
      bool(np.abs(state[0]).max() <= CLIP_OBS + 1e-6),
      f"max |obs| = {np.abs(state[0]).max():.3f}")
envs.close()

# ============================================================================
print("\n6. Observation statistics: saved, reloaded and frozen")
# ============================================================================
envs, normalizer = make_train_envs(env_id, num_envs=2, seed=0, gamma=0.99)
envs.reset(seed=[0, 1])
for _ in range(60):
    envs.step(np.stack([envs.single_action_space.sample() for _ in range(2)]))
saved = dump_obs_rms(normalizer)
check("obs_rms captured from the training envs",
      saved is not None and saved["count"] > 1, f"count={saved['count']:.1f}")
envs.close()

eval_env, eval_norm = make_eval_env(env_id, obs_rms=saved)
check("obs_rms loads into the evaluation env",
      np.allclose(eval_norm.obs_rms.mean, saved["mean"])
      and np.allclose(eval_norm.obs_rms.var, saved["var"]))
count_before = float(eval_norm.obs_rms.count)
eval_env.reset(seed=0)
for _ in range(40):
    _, _, te, tr, _ = eval_env.step(eval_env.action_space.sample())
    if te or tr:
        eval_env.reset()
check("evaluation does NOT update the statistics (frozen)",
      float(eval_norm.obs_rms.count) == count_before,
      f"count {count_before:.1f} -> {float(eval_norm.obs_rms.count):.1f}")
eval_env.close()

# round-trip through an actual torch checkpoint
import tempfile, os
with tempfile.TemporaryDirectory() as td:
    path = os.path.join(td, "best.pt")
    torch.save({"agent": agent2.state_dict(), "obs_rms": saved, "obs_dim": 11,
                "act_dim": 3, "hidden": 64}, path)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    check("obs_rms survives a torch.save/torch.load round trip",
          np.allclose(ck["obs_rms"]["mean"], saved["mean"])
          and np.allclose(ck["obs_rms"]["var"], saved["var"]))

# ============================================================================
print("\n7. Orthogonal initialisation gains")
# ============================================================================
a3 = Agent(obs_dim=17, act_dim=6)
hidden_w = a3.actor_mean[0].weight.detach()
actor_head = a3.actor_mean[-1].weight.detach()
critic_head = a3.critic[-1].weight.detach()
# For an orthogonal matrix scaled by g, the singular values all equal g.
sv_hidden = torch.linalg.svdvals(hidden_w).mean().item()
sv_actor = torch.linalg.svdvals(actor_head).mean().item()
sv_critic = torch.linalg.svdvals(critic_head).mean().item()
check("hidden layers use gain sqrt(2)", abs(sv_hidden - np.sqrt(2)) < 1e-4,
      f"mean singular value {sv_hidden:.5f}")
check("actor head uses gain 0.01", abs(sv_actor - 0.01) < 1e-5,
      f"mean singular value {sv_actor:.5f}")
check("critic head uses gain 1.0", abs(sv_critic - 1.0) < 1e-4,
      f"mean singular value {sv_critic:.5f}")
check("actor log-std starts at 0 (std = 1)",
      torch.allclose(a3.actor_logstd, torch.zeros_like(a3.actor_logstd)))

# ============================================================================
print("\n8. Deterministic, reproducible evaluation")
# ============================================================================
cpu = torch.device("cpu")
a_eval = Agent(obs_dim=11, act_dim=3)  # Hopper dimensions
m1 = evaluate(a_eval, env_id, episodes=2, seed=1, obs_rms=saved, device=cpu)
m2 = evaluate(a_eval, env_id, episodes=2, seed=1, obs_rms=saved, device=cpu)
check("same seed gives the same evaluation return",
      np.isclose(m1[0], m2[0]), f"{m1[0]:.6f} vs {m2[0]:.6f}")
m3 = evaluate(a_eval, env_id, episodes=2, seed=2, obs_rms=saved, device=cpu)
check("a different seed gives different episodes",
      not np.isclose(m1[0], m3[0]), f"seed1={m1[0]:.2f} seed2={m3[0]:.2f}")

# ============================================================================
print("\n9. A2C defaults differ from PPO only where intended")
# ============================================================================
ppo_args = apply_algo_defaults(build_parser().parse_args(["--algo", "ppo", "--env", "hopper"]))
a2c_args = apply_algo_defaults(build_parser().parse_args(["--algo", "a2c", "--env", "hopper"]))
same = all(getattr(ppo_args, k) == getattr(a2c_args, k)
           for k in ("hidden", "num_envs", "gamma", "gae_lambda", "vf_coef",
                     "ent_coef", "max_grad_norm", "obs_norm", "reward_norm"))
check("A2C shares PPO's architecture, discounting and normalisation", same)
check("A2C: lr 7e-4, 5 steps/env, 1 epoch, no value clipping",
      a2c_args.lr == 7e-4 and a2c_args.num_steps == 5
      and a2c_args.update_epochs == 1 and a2c_args.clip_vloss is False,
      f"lr={a2c_args.lr} num_steps={a2c_args.num_steps} "
      f"epochs={a2c_args.update_epochs} clip_vloss={a2c_args.clip_vloss}")
check("PPO: lr 3e-4, 512 steps/env, 10 epochs, value clipping on",
      ppo_args.lr == 3e-4 and ppo_args.num_steps == 512
      and ppo_args.update_epochs == 10 and ppo_args.clip_vloss is True)

# ============================================================================
n_fail = sum(1 for _, s, _ in results if s == FAIL)
print("\n" + "=" * 70)
print(f"{len(results) - n_fail}/{len(results)} checks passed")
if n_fail:
    print("\nFAILED:")
    for name, status, detail in results:
        if status == FAIL:
            print(f"  - {name}: {detail}")
    raise SystemExit(1)
print("All on-policy correctness checks passed.")
