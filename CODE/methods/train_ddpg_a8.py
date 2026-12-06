"""Train M7 (DDPG after A8) – PyTorch, CPU, resumable in chunks (STUDY_PLAN Day 6; decided 3 Dec: stop budget 2 h).

  python3 CODE/methods/train_ddpg_a8.py --out RESULTS/M7_training/main --minutes 9      # repeat until done
  python3 CODE/methods/train_ddpg_a8.py --hand --omega 0.0 --out RESULTS/M7_training/hand_w0 --episodes 400

A8 settings (§V, p.60638): actor/critic 400–300 ReLU; Adam lr 1e-3 (actor), 2e-3 (critic); τ = 0.001; γ = 0.9;
batch 64; exploration noise σ = 0.05; 2000 episodes; ω = 0.7 (Table 2).
Our assumptions (FIDELITY_M7.md): replay buffer 1e5 transitions (A8 does not state it); Gaussian noise with
std 0.05 (A8: "variance σ = 0.05"); one episode = one scenario of our default config (20 slots of 15 s) with a fresh
TRAINING seed 100000 + episode (never the validation seeds 0–9 or the evaluation seeds 1000+); convergence = mean
episode reward of the last 100 episodes within 1 % of the 100 before (checked from episode 200).
Stop: 2000 episodes, or 7200 s of cumulative training wall-clock time -> reported as "not converged" if the
convergence test never passed. Every chunk saves a checkpoint, the training curve (CSV) and the actor (NPZ).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import sim  # noqa: E402
from methods.ddpg_a8 import assignments_from_action, slot_reward, state_vector  # noqa: E402
from sim import Method  # noqa: E402

HP = dict(h1=400, h2=300, lr_actor=1e-3, lr_critic=2e-3, tau=1e-3, gamma=0.9, batch=64, sigma=0.05,
          buffer=100_000, max_episodes=2000, budget_s=7200.0, conv_window=100, conv_tol=0.01)


class Actor(nn.Module):
    def __init__(self, s, a, h1, h2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(s, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, a),
                                 nn.Sigmoid())

    def forward(self, x):
        return self.net(x)


class Critic(nn.Module):
    def __init__(self, s, a, h1, h2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(s + a, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 1))

    def forward(self, x, a):
        return self.net(torch.cat([x, a], dim=-1))


class Buffer:
    def __init__(self, n, s, a):
        self.S, self.A = np.zeros((n, s), np.float32), np.zeros((n, a), np.float32)
        self.R, self.S2, self.D = np.zeros(n, np.float32), np.zeros((n, s), np.float32), np.zeros(n, np.float32)
        self.n, self.i, self.full = n, 0, False

    def add(self, s, a, r, s2, d):
        self.S[self.i], self.A[self.i], self.R[self.i], self.S2[self.i], self.D[self.i] = s, a, r, s2, d
        self.i = (self.i + 1) % self.n
        self.full = self.full or self.i == 0

    def __len__(self):
        return self.n if self.full else self.i

    def sample(self, k, rng):
        idx = rng.integers(0, len(self), k)
        return [torch.from_numpy(x[idx]) for x in (self.S, self.A, self.R, self.S2, self.D)]


class Trainer(Method):
    """The DDPG agent as a simulator Method: acts, stores transitions and learns once per slot."""
    name = "M7 DDPG (A8) – training"

    def __init__(self, s_dim, a_dim, omega, seed, with_cycles=False, with_backlog=False, deadline_penalty=0.0):
        torch.manual_seed(seed)
        self.deadline_penalty = float(deadline_penalty)
        self.with_cycles, self.with_backlog = with_cycles, with_backlog
        self.rng = np.random.default_rng(seed)
        self.omega = omega
        self.actor, self.critic = Actor(s_dim, a_dim, HP["h1"], HP["h2"]), Critic(s_dim, a_dim, HP["h1"], HP["h2"])
        self.actor_t, self.critic_t = Actor(s_dim, a_dim, HP["h1"], HP["h2"]), Critic(s_dim, a_dim, HP["h1"], HP["h2"])
        self.actor_t.load_state_dict(self.actor.state_dict())
        self.critic_t.load_state_dict(self.critic.state_dict())
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=HP["lr_actor"])
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=HP["lr_critic"])
        self.buf = Buffer(HP["buffer"], s_dim, a_dim)
        self.a_dim = a_dim

    def reset(self, scenario, cfg):
        self.sc, self.prev, self.ep_reward, self.alpha_sum, self.alpha_n = scenario, None, 0.0, 0.0, 0

    def learn(self):
        if len(self.buf) < HP["batch"]:
            return
        S, A, R, S2, D = self.buf.sample(HP["batch"], self.rng)
        with torch.no_grad():
            y = R.unsqueeze(1) + HP["gamma"] * (1 - D.unsqueeze(1)) * self.critic_t(S2, self.actor_t(S2))
        lc = nn.functional.mse_loss(self.critic(S, A), y)
        self.opt_c.zero_grad(); lc.backward(); self.opt_c.step()
        la = -self.critic(S, self.actor(S)).mean()
        self.opt_a.zero_grad(); la.backward(); self.opt_a.step()
        with torch.no_grad():
            for net, tgt in ((self.actor, self.actor_t), (self.critic, self.critic_t)):
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(1 - HP["tau"]).add_(HP["tau"] * p)

    def decide(self, state):
        s = state_vector(state, self.sc, self.with_cycles, self.with_backlog)
        if self.prev is not None:
            self.buf.add(*self.prev, s, 0.0)
        with torch.no_grad():
            a = self.actor(torch.from_numpy(s)).numpy()
        a = np.clip(a + self.rng.normal(0.0, HP["sigma"], self.a_dim), 0.0, 1.0).astype(np.float32)
        asg = assignments_from_action(state, a)
        r = slot_reward(state, asg, self.omega, self.deadline_penalty) if state.new_tasks else 0.0
        self.prev = (s, a, np.float32(r))
        self.ep_reward += r
        for t in state.new_tasks:
            self.alpha_sum += float(a[t.node]); self.alpha_n += 1
        self.learn()
        return asg

    def end_episode(self):
        if self.prev is not None:
            s, a, r = self.prev
            self.buf.add(s, a, r, np.zeros_like(s), 1.0)

    def export_actor(self, path):
        layers = [m for m in self.actor.net if isinstance(m, nn.Linear)]
        np.savez(path, **{f"W{i}": l.weight.detach().numpy() for i, l in enumerate(layers)},
                 **{f"b{i}": l.bias.detach().numpy() for i, l in enumerate(layers)})


def make_env(args):
    """Returns (cfg, scenario factory(episode) -> Scenario)."""
    if args.hand:
        # 1 node, 1 AUV, 1 buoy; one 2e5-bit task in slot 0 (3-node hand geometry, node 0 only)
        cfg = sim.load_config(None, {"nodes": 1, "auvs": 1, "cycles_per_bit": 1e4})
        return cfg, lambda ep: sim.explicit(cfg, [(0, 0, 180)], [(990, 0, 190)], (990, 0, 0), [(0, 0, 2e5)])
    cfg = sim.load_config(args.config)
    return cfg, lambda ep: sim.generate(cfg, 100_000 + ep)


def save(out, tr, log, meta):
    os.makedirs(out, exist_ok=True)
    torch.save({"actor": tr.actor.state_dict(), "critic": tr.critic.state_dict(), "actor_t": tr.actor_t.state_dict(),
                "critic_t": tr.critic_t.state_dict(), "opt_a": tr.opt_a.state_dict(), "opt_c": tr.opt_c.state_dict(),
                "buf": tr.buf.__dict__, "rng": tr.rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                "log": log, "meta": meta}, os.path.join(out, "checkpoint.pt"))
    tr.export_actor(os.path.join(out, "actor.npz"))
    with open(os.path.join(out, "training_curve.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()) if log else ["episode"])
        w.writeheader(); w.writerows(log)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def converged(log):
    W = HP["conv_window"]
    if len(log) < 2 * W or len(log) < 200:
        return False
    a = np.mean([r["episode_reward"] for r in log[-W:]])
    b = np.mean([r["episode_reward"] for r in log[-2 * W:-W]])
    return abs(a - b) <= HP["conv_tol"] * abs(b)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=os.path.join(HERE, "..", "experiments", "default_M.json"))
    p.add_argument("--out", required=True)
    p.add_argument("--omega", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--minutes", type=float, default=9.0, help="wall-clock length of this chunk")
    p.add_argument("--episodes", type=int, default=None, help="override max episodes (hand runs)")
    p.add_argument("--hand", action="store_true")
    p.add_argument("--batch", type=int, default=None, help="override batch size (home-setting check, A8 Fig. 5)")
    p.add_argument("--backlog", action="store_true",
                   help="queue backlog in the state (D6.4 review #1; needs per-task c_b, i.e. the cycles layout)")
    p.add_argument("--deadline-penalty", type=float, default=0.0,
                   help="review_1 #3 probe: extra delay [s] charged per task estimated to miss its deadline (0 = A8)")
    args = p.parse_args()
    if args.batch:
        HP["batch"] = args.batch
    torch.set_num_threads(1)
    cfg, scen = make_env(args)
    sc0 = scen(0)
    with_cycles = bool(cfg.get("cycles_per_bit_range"))   # c_b varies per task -> cycles enter the state
    with_backlog = bool(args.backlog)
    if with_backlog and not with_cycles:
        raise SystemExit("--backlog is defined for the cycles layout only (3N + 5A inputs)")
    N0, A0 = sc0.n_nodes, sc0.n_auvs
    s_dim = 3 * N0 + 5 * A0 if with_backlog else (2 if with_cycles else 1) * N0 + 3 * A0
    a_dim = N0
    tr = Trainer(s_dim, a_dim, args.omega, args.seed, with_cycles, with_backlog, args.deadline_penalty)
    ck = os.path.join(args.out, "checkpoint.pt")
    log, meta = [], dict(hp=HP, omega=args.omega, seed=args.seed, hand=args.hand, config_hash=cfg["_config_hash"], with_cycles=with_cycles, with_backlog=with_backlog, deadline_penalty=args.deadline_penalty,
                         s_dim=s_dim, a_dim=a_dim, train_s=0.0, converged_at=None, stopped=None)
    if os.path.exists(ck):
        c = torch.load(ck, weights_only=False)
        for k in ("actor", "critic", "actor_t", "critic_t"):
            getattr(tr, k).load_state_dict(c[k])
        tr.opt_a.load_state_dict(c["opt_a"]); tr.opt_c.load_state_dict(c["opt_c"])
        tr.buf.__dict__.update(c["buf"]); tr.rng.bit_generator.state = c["rng"]; torch.set_rng_state(c["torch_rng"])
        log, meta = c["log"], c["meta"]
    max_ep = args.episodes or HP["max_episodes"]
    t_chunk = time.time()
    while len(log) < max_ep and meta["train_s"] < HP["budget_s"] and time.time() - t_chunk < args.minutes * 60:
        t0 = time.time()
        ep = len(log)
        res = sim.run(cfg, scen(ep), tr)
        tr.end_episode()
        meta["train_s"] += time.time() - t0
        sm = res.summary()
        log.append(dict(episode=ep, episode_reward=round(tr.ep_reward, 4), success_rate=round(sm["success_rate"], 4),
                        mean_alpha=round(tr.alpha_sum / max(tr.alpha_n, 1), 4), train_s=round(meta["train_s"], 1)))
        if meta["converged_at"] is None and converged(log):
            meta["converged_at"] = ep
        if ep % 50 == 0:
            print(f"ep {ep:5d} reward {tr.ep_reward:10.2f} success {sm['success_rate']:.3f} "
                  f"mean α {log[-1]['mean_alpha']:.3f} train {meta['train_s']:.0f} s", flush=True)
    if len(log) >= max_ep:
        meta["stopped"] = "episodes"
    elif meta["train_s"] >= HP["budget_s"]:
        meta["stopped"] = "budget (2 h) – " + ("converged" if meta["converged_at"] is not None else "NOT converged")
    save(args.out, tr, log, meta)
    print(f"chunk done: {len(log)} episodes, train {meta['train_s']:.0f} s, converged_at {meta['converged_at']}, "
          f"stopped {meta['stopped']}")


if __name__ == "__main__":
    main()
