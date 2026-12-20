"""
OFF-POLICY TRAINING SCRIPT: SAC AND TD3
=======================================
One call trains ONE run (one algorithm, one environment, one seed) and writes:
    <out-root>/<run name>/config.json   all settings
    <out-root>/<run name>/train.csv     step, episode_return, episode_length
    <out-root>/<run name>/updates.csv   averaged losses and diagnostics
    <out-root>/<run name>/eval.csv      step, return_mean, return_std, length_mean
    <out-root>/<run name>/best.pt       checkpoint with the best evaluation return
    <out-root>/<run name>/DONE.json     written ONLY when the run finishes
"""
import argparse, copy, csv, json, os, random, shutil, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import gymnasium as gym
warnings.filterwarnings("ignore")              # gymnasium resets warning filters on import

ENV_IDS = {"walker2d": "Walker2d-v4", "hopper": "Hopper-v4", "pendulum": "Pendulum-v1"}


# ============================================================================
# ENVIRONMENT
# ============================================================================
def make_env(key):
    """Create the environment; fall back from -v4 to -v5 if -v4 is not installed."""
    env_id = ENV_IDS.get(key, key)
    try:
        return gym.make(env_id), env_id
    except Exception:
        if env_id.endswith("-v4"):
            alt = env_id[:-3] + "-v5"
            return gym.make(alt), alt
        raise


# ============================================================================
# REPLAY BUFFER
# ============================================================================
class ReplayBuffer:
    """Circular buffer. Stores `terminated` (a real fall), NOT `truncated` (the 1000-step
    time limit), so the learning target still bootstraps after a time-limit cut."""

    def __init__(self, obs_dim, act_dim, capacity, device):
        self.capacity, self.device, self.ptr, self.size = capacity, device, 0, 0
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.act = np.zeros((capacity, act_dim), np.float32)
        self.rew = np.zeros((capacity, 1), np.float32)
        self.term = np.zeros((capacity, 1), np.float32)

    def add(self, o, a, r, o2, term):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.next_obs[i], self.term[i] = o, a, r, o2, term
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n):
        idx = np.random.randint(0, self.size, n)
        t = lambda x: torch.as_tensor(x[idx], device=self.device)
        return t(self.obs), t(self.act), t(self.rew), t(self.next_obs), t(self.term)


# ============================================================================
# NEURAL NETWORKS
# ============================================================================
def mlp(i, o, h=256):
    """Two hidden layers of 256 units with ReLU (the standard SAC/TD3 size)."""
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class TwinCritic(nn.Module):
    """Two independent Q-networks. Using the smaller of the two counters overestimation."""

    def __init__(self, od, ad):
        super().__init__()
        self.q1, self.q2 = mlp(od + ad, 1), mlp(od + ad, 1)

    def forward(self, o, a):
        x = torch.cat([o, a], -1)
        return self.q1(x), self.q2(x)


class GaussianActor(nn.Module):
    """SAC policy: tanh-squashed Gaussian. Outputs a mean and log-std per action dimension."""

    def __init__(self, od, ad, scale, bias):
        super().__init__()
        self.net = mlp(od, 2 * ad)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)

    def sample(self, o):
        mean, log_std = self.net(o).chunk(2, -1)
        log_std = -5 + 0.5 * (2 - (-5)) * (torch.tanh(log_std) + 1)   # smooth squash into [-5, 2]
        dist = Normal(mean, log_std.exp())
        u = dist.rsample()                                            # reparameterisation trick
        a = torch.tanh(u) * self.scale + self.bias
        # log-prob with the tanh change-of-variables correction (numerically stable form)
        logp = dist.log_prob(u).sum(-1, keepdim=True)
        logp -= (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1, keepdim=True)
        logp -= torch.log(self.scale).sum()
        return a, logp, torch.tanh(mean) * self.scale + self.bias


class DeterministicActor(nn.Module):
    """TD3 policy: one action per state, a = tanh(net(s)) rescaled to the action bounds."""

    def __init__(self, od, ad, scale, bias):
        super().__init__()
        self.net = mlp(od, ad)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)

    def forward(self, o):
        return torch.tanh(self.net(o)) * self.scale + self.bias


def polyak(net, target, tau):
    """Soft target update: theta_target <- tau * theta + (1 - tau) * theta_target."""
    with torch.no_grad():
        for p, pt in zip(net.parameters(), target.parameters()):
            pt.lerp_(p, tau)


# ============================================================================
# SAC AGENT
# ============================================================================
class SAC:
    """Soft Actor-Critic (Haarnoja et al., 2018): twin critics + automatic temperature alpha."""

    def __init__(self, od, ad, low, high, a):
        self.a, self.dev = a, a.device
        scale = torch.as_tensor((high - low) / 2, dtype=torch.float32)
        bias = torch.as_tensor((high + low) / 2, dtype=torch.float32)
        self.actor = GaussianActor(od, ad, scale, bias).to(self.dev)
        self.critic = TwinCritic(od, ad).to(self.dev)
        self.critic_t = copy.deepcopy(self.critic).requires_grad_(False)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), a.lr)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), a.lr)
        self.log_alpha = torch.zeros(1, device=self.dev, requires_grad=True)   # alpha starts at 1
        self.opt_alpha = torch.optim.Adam([self.log_alpha], a.lr)
        self.target_entropy = -float(ad)

    @torch.no_grad()
    def act(self, o, deterministic=False):
        a, _, mean = self.actor.sample(torch.as_tensor(o, dtype=torch.float32, device=self.dev)[None])
        return (mean if deterministic else a)[0].cpu().numpy()

    def update(self, batch):
        o, act, r, o2, term = batch
        alpha = self.log_alpha.exp().detach()
        # ---- 1. CRITIC: soft Bellman target, only real terminations stop bootstrapping
        with torch.no_grad():
            a2, logp2, _ = self.actor.sample(o2)
            y = r + self.a.gamma * (1 - term) * (torch.min(*self.critic_t(o2, a2)) - alpha * logp2)
        q1, q2 = self.critic(o, act)
        lc = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_c.zero_grad(set_to_none=True); lc.backward(); self.opt_c.step()
        # ---- 2. ACTOR: maximise min-Q minus alpha * log-prob
        an, logp, _ = self.actor.sample(o)
        la = (alpha * logp - torch.min(*self.critic(o, an))).mean()
        self.opt_a.zero_grad(set_to_none=True); la.backward(); self.opt_a.step()
        # ---- 3. TEMPERATURE: push policy entropy towards the target (-action_dim)
        lt = -(self.log_alpha.exp() * (logp.detach() + self.target_entropy)).mean()
        self.opt_alpha.zero_grad(set_to_none=True); lt.backward(); self.opt_alpha.step()
        # ---- 4. TARGET NETWORK
        polyak(self.critic, self.critic_t, self.a.tau)
        return {"critic_loss": lc.item(), "actor_loss": la.item(), "q_mean": q1.mean().item(),
                "alpha": self.log_alpha.exp().item(), "entropy": -logp.mean().item()}

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu()}


# ============================================================================
# TD3 AGENT
# ============================================================================
class TD3:
    """Twin Delayed DDPG (Fujimoto et al., 2018): twin critics, delayed actor updates,
    target-policy smoothing, Gaussian exploration noise."""

    def __init__(self, od, ad, low, high, a):
        self.a, self.dev = a, a.device
        scale = torch.as_tensor((high - low) / 2, dtype=torch.float32)
        bias = torch.as_tensor((high + low) / 2, dtype=torch.float32)
        self.low = torch.as_tensor(low, dtype=torch.float32, device=self.dev)
        self.high = torch.as_tensor(high, dtype=torch.float32, device=self.dev)
        self.scale = scale.to(self.dev)
        self.actor = DeterministicActor(od, ad, scale, bias).to(self.dev)
        self.actor_t = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic = TwinCritic(od, ad).to(self.dev)
        self.critic_t = copy.deepcopy(self.critic).requires_grad_(False)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), a.lr)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), a.lr)
        self.it, self.last_actor_loss = 0, 0.0

    @torch.no_grad()
    def act(self, o, deterministic=False):
        a = self.actor(torch.as_tensor(o, dtype=torch.float32, device=self.dev)[None])[0]
        if not deterministic:                                          # exploration noise N(0, 0.1)
            a = a + torch.randn_like(a) * self.a.expl_noise * self.scale
        return torch.max(torch.min(a, self.high), self.low).cpu().numpy()

    def update(self, batch):
        o, act, r, o2, term = batch
        self.it += 1
        # ---- 1. CRITIC: target action smoothed with clipped noise (target policy smoothing)
        with torch.no_grad():
            noise = (torch.randn_like(act) * self.a.policy_noise).clamp(-self.a.noise_clip, self.a.noise_clip)
            a2 = self.actor_t(o2) + noise * self.scale
            a2 = torch.max(torch.min(a2, self.high), self.low)
            y = r + self.a.gamma * (1 - term) * torch.min(*self.critic_t(o2, a2))
        q1, q2 = self.critic(o, act)
        lc = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_c.zero_grad(set_to_none=True); lc.backward(); self.opt_c.step()
        # ---- 2. DELAYED ACTOR + TARGET UPDATES (every policy_delay critic updates)
        if self.it % self.a.policy_delay == 0:
            la = -self.critic(o, self.actor(o))[0].mean()                # uses Q1 only (as in the paper)
            self.opt_a.zero_grad(set_to_none=True); la.backward(); self.opt_a.step()
            polyak(self.critic, self.critic_t, self.a.tau)
            polyak(self.actor, self.actor_t, self.a.tau)
            self.last_actor_loss = la.item()
        return {"critic_loss": lc.item(), "actor_loss": self.last_actor_loss, "q_mean": q1.mean().item()}

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}


# ============================================================================
# EVALUATION
# ============================================================================
def evaluate(agent, env_key, episodes, seed):
    """Deterministic policy, separate environment."""
    env, _ = make_env(env_key)
    rets, lens = [], []
    for ep in range(episodes):
        o, _ = env.reset(seed=seed + 10_000 + ep)
        done, R, L = False, 0.0, 0
        while not done:
            o, r, term, trunc, _ = env.step(agent.act(o, deterministic=True))
            R, L, done = R + r, L + 1, term or trunc
        rets.append(R); lens.append(L)
    env.close()
    return float(np.mean(rets)), float(np.std(rets)), float(np.mean(lens))


# ============================================================================
# TRAINING LOOP
# ============================================================================
def train(a):
    name = a.name or f"{a.algo}_{a.env}{'_' + a.tag if a.tag else ''}_s{a.seed}"
    run_dir = os.path.join(a.out_root, name)
    if os.path.exists(os.path.join(run_dir, "DONE.json")):
        print(f"[{name}] already DONE, skipping", flush=True)
        return
    if os.path.exists(run_dir):                       # incomplete earlier attempt: start fresh
        shutil.rmtree(run_dir)
    os.makedirs(run_dir)

    # ---- reproducibility and threads -------------------------------------------
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    a.device = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else
                            ("cpu" if a.device == "auto" else a.device))

    env, env_id = make_env(a.env)
    env.action_space.seed(a.seed)
    od, ad = env.observation_space.shape[0], env.action_space.shape[0]
    low, high = env.action_space.low, env.action_space.high
    agent = (SAC if a.algo == "sac" else TD3)(od, ad, low, high, a)
    buf = ReplayBuffer(od, ad, min(a.buffer, a.steps), a.device)

    cfg = {k: (str(v) if isinstance(v, torch.device) else v) for k, v in vars(a).items()}
    cfg.update(env_id=env_id, run_name=name, torch=torch.__version__, gymnasium=gym.__version__)
    json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w"), indent=2)

    f_train = open(os.path.join(run_dir, "train.csv"), "w", newline="")
    f_eval = open(os.path.join(run_dir, "eval.csv"), "w", newline="")
    f_upd = open(os.path.join(run_dir, "updates.csv"), "w", newline="")
    w_train, w_eval, w_upd = csv.writer(f_train), csv.writer(f_eval), csv.writer(f_upd)
    w_train.writerow(["step", "episode_return", "episode_length"])
    w_eval.writerow(["step", "return_mean", "return_std", "length_mean"])
    upd_keys = None

    o, _ = env.reset(seed=a.seed)
    ep_ret, ep_len, acc, best, evals = 0.0, 0, {}, -np.inf, []
    t0 = time.time()
    for step in range(1, a.steps + 1):
        # ---- (a) act: uniform random during warm-up, then the policy
        act = env.action_space.sample() if step <= a.warmup else agent.act(o)
        o2, r, term, trunc, _ = env.step(act)
        buf.add(o, act, r, o2, term)                 # only `term` cuts the bootstrap
        o, ep_ret, ep_len = o2, ep_ret + r, ep_len + 1
        if term or trunc:
            w_train.writerow([step, round(ep_ret, 3), ep_len])
            o, _ = env.reset()
            ep_ret, ep_len = 0.0, 0

        # ---- (b) learn: one gradient update per environment step
        if step > a.warmup:
            for k, v in agent.update(buf.sample(a.batch)).items():
                acc.setdefault(k, []).append(v)

        # ---- (c) log averaged diagnostics
        if step % a.log_every == 0 and acc:
            if upd_keys is None:
                upd_keys = list(acc); w_upd.writerow(["step"] + upd_keys)
            w_upd.writerow([step] + [round(float(np.mean(acc[k])), 5) for k in upd_keys])
            acc = {}

        # ---- (d) evaluate, checkpoint, flush to disk
        if step % a.eval_every == 0 or step == a.steps:
            m, s, L = evaluate(agent, a.env, a.eval_episodes, a.seed)
            evals.append(m)
            w_eval.writerow([step, round(m, 3), round(s, 3), round(L, 1)])
            for f in (f_train, f_eval, f_upd):
                f.flush()
            if m > best:
                best = m
                torch.save(agent.state_dict(), os.path.join(run_dir, "best.pt"))
            sps = step / (time.time() - t0)
            eta = (a.steps - step) / sps / 60
            print(f"[{name}] step {step:>7,}/{a.steps:,} | eval {m:8.1f} +/- {s:6.1f} | "
                  f"len {L:6.1f} | {sps:4.0f} steps/s | ETA {eta:5.1f} min", flush=True)

    for f in (f_train, f_eval, f_upd):
        f.close()
    env.close()
    done = {"final_return": float(np.mean(evals[-3:])), "best_return": float(best), "steps": a.steps,
            "minutes": round((time.time() - t0) / 60, 1), "steps_per_sec": round(a.steps / (time.time() - t0), 1),
            "platform": a.platform, "device": str(a.device)}
    json.dump(done, open(os.path.join(run_dir, "DONE.json"), "w"), indent=2)
    print(f"[{name}] DONE: final return {done['final_return']:.1f} in {done['minutes']} min", flush=True)


# ============================================================================
# COMMAND-LINE ARGUMENTS (DEFAULTS FROM THE ORIGINAL PAPERS)
# ============================================================================
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["sac", "td3"], required=True)
    p.add_argument("--env", required=True, help="walker2d | hopper | pendulum")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--tag", default="")
    p.add_argument("--name", default="")
    p.add_argument("--out-root", default="results")
    p.add_argument("--platform", default="unknown")
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--buffer", type=int, default=1_000_000)
    p.add_argument("--warmup", type=int, default=5_000)
    p.add_argument("--eval-every", type=int, default=10_000)
    p.add_argument("--eval-episodes", type=int, default=5)
    p.add_argument("--log-every", type=int, default=1_000)
    p.add_argument("--expl-noise", type=float, default=0.1)     # TD3 only
    p.add_argument("--policy-noise", type=float, default=0.2)   # TD3 only
    p.add_argument("--noise-clip", type=float, default=0.5)     # TD3 only
    p.add_argument("--policy-delay", type=int, default=2)       # TD3 only
    train(p.parse_args())
