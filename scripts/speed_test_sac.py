import sys, time, copy, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import gymnasium as gym

torch.set_num_threads(1)
env_id, timed, warmup, batch = sys.argv[1], int(sys.argv[2]), 1000, 256
env = gym.make(env_id)
od, ad = env.observation_space.shape[0], env.action_space.shape[0]

def mlp(i, o, h=256):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))

actor, q1, q2 = mlp(od, 2 * ad), mlp(od + ad, 1), mlp(od + ad, 1)
q1_t, q2_t = copy.deepcopy(q1), copy.deepcopy(q2)
opt_a = torch.optim.Adam(actor.parameters(), 3e-4)
opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), 3e-4)

def sample(o):
    mean, log_std = actor(o).chunk(2, -1)
    log_std = log_std.clamp(-5, 2); std = log_std.exp()
    u = mean + std * torch.randn_like(mean); a = torch.tanh(u)
    logp = (-0.5 * ((u - mean) / std) ** 2 - log_std).sum(-1, keepdim=True)
    return a, logp - torch.log(1 - a.pow(2) + 1e-6).sum(-1, keepdim=True)

n = warmup + timed
S, A = np.zeros((n, od), np.float32), np.zeros((n, ad), np.float32)
R, S2, D = np.zeros((n, 1), np.float32), np.zeros((n, od), np.float32), np.zeros((n, 1), np.float32)
obs, _ = env.reset(seed=0)
for t in range(n):
    if t == warmup:
        start = time.perf_counter()
    if t < warmup:
        act = env.action_space.sample()
    else:
        with torch.no_grad():
            act = sample(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0][0].numpy()
    nxt, r, term, trunc, _ = env.step(act)
    S[t], A[t], R[t], S2[t], D[t] = obs, act, r, nxt, term
    obs = nxt if not (term or trunc) else env.reset()[0]
    if t >= warmup:
        idx = np.random.randint(0, t + 1, batch)
        s, a, r_, s2, d = (torch.as_tensor(x[idx]) for x in (S, A, R, S2, D))
        with torch.no_grad():
            a2, lp2 = sample(s2); sa2 = torch.cat([s2, a2], -1)
            y = r_ + 0.99 * (1 - d) * (torch.min(q1_t(sa2), q2_t(sa2)) - 0.2 * lp2)
        sa = torch.cat([s, a], -1)
        lq = F.mse_loss(q1(sa), y) + F.mse_loss(q2(sa), y)
        opt_q.zero_grad(); lq.backward(); opt_q.step()
        an, lp = sample(s); san = torch.cat([s, an], -1)
        la = (0.2 * lp - torch.min(q1(san), q2(san))).mean()
        opt_a.zero_grad(); la.backward(); opt_a.step()
        with torch.no_grad():
            for p, pt in zip(list(q1.parameters()) + list(q2.parameters()), list(q1_t.parameters()) + list(q2_t.parameters())):
                pt.lerp_(p, 0.005)
print(json.dumps({"env": env_id, "steps_per_sec": timed / (time.perf_counter() - start)}))
