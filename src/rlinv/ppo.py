"""Proximal Policy Optimization (clipped objective, GAE) for the vectorized inventory env.

Written from scratch in PyTorch so every piece is visible: actor-critic MLP over a
discrete order-quantity grid, generalized advantage estimation, minibatch updates with
value-function and entropy terms, advantage normalization, learning-rate annealing and
gradient clipping.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .env import InventoryConfig, InventoryEnv, rollout


@dataclass
class PPOConfig:
    total_steps: int = 8_000_000
    n_envs: int = 256
    rollout_len: int = 104  # one full episode per rollout
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 8
    minibatch: int = 4096
    lr: float = 2e-4
    ent_coef: float = 0.002
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    reward_scale: float = 0.001
    # Action parameterizations:
    #   "forecast_offset": target position = demand forecast over lead time + review period
    #                      + offset, with the offset chosen by the agent (default)
    #   "order_up_to":     target inventory position chosen directly
    #   "order_qty":       raw order quantity
    # Ordering happens only when the target exceeds the current inventory position, so
    # "do not order this period" is always an option and fixed-cost batching can be learned.
    action_mode: str = "forecast_offset"
    level_step: int = 5
    max_level: int = 200
    min_offset: int = -60
    hidden: int = 256
    seed: int = 0
    device: str = "cpu"
    log: list = field(default_factory=list)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()

        def mlp(out, gain):
            layers = nn.Sequential(
                nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out)
            )
            for m in layers:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, np.sqrt(2))
                    nn.init.zeros_(m.bias)
            nn.init.orthogonal_(layers[-1].weight, gain)
            return layers

        self.actor = mlp(n_actions, 0.01)
        self.critic = mlp(1, 1.0)

    def dist(self, obs):
        return Categorical(logits=self.actor(obs))

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


def train_ppo(env_cfg: InventoryConfig, cfg: PPOConfig, eval_every: int = 10, verbose: bool = True) -> ActorCritic:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.set_num_threads(4)  # tiny networks: more threads only add overhead
    dev = torch.device(cfg.device)
    env = InventoryEnv(env_cfg, batch=cfg.n_envs, seed=cfg.seed)
    net = ActorCritic(env.obs_dim, n_actions(env_cfg, cfg), cfg.hidden).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)

    T, N = cfg.rollout_len, cfg.n_envs
    n_updates = max(1, cfg.total_steps // (T * N))
    obs = torch.as_tensor(env.reset(), device=dev)

    for update in range(n_updates):
        for g in opt.param_groups:
            g["lr"] = cfg.lr * (1 - update / n_updates)

        buf_obs = torch.zeros((T, N, env.obs_dim), device=dev)
        buf_act = torch.zeros((T, N), dtype=torch.long, device=dev)
        buf_logp = torch.zeros((T, N), device=dev)
        buf_rew = torch.zeros((T, N), device=dev)
        buf_done = torch.zeros((T, N), device=dev)
        buf_val = torch.zeros((T + 1, N), device=dev)

        with torch.no_grad():
            for t in range(T):
                d = net.dist(obs)
                a = d.sample()
                buf_obs[t], buf_act[t], buf_logp[t], buf_val[t] = obs, a, d.log_prob(a), net.value(obs)
                nxt, r, done, info = env.step(to_order(a.cpu().numpy(), env, env_cfg, cfg))
                buf_rew[t] = torch.as_tensor(r * cfg.reward_scale, device=dev, dtype=torch.float32)
                buf_done[t] = torch.as_tensor(done, device=dev, dtype=torch.float32)
                obs = torch.as_tensor(nxt, device=dev)
            # Episodes have a fixed horizon equal to the rollout length, so the final step is terminal.
            buf_val[T] = 0.0

            adv = torch.zeros((T, N), device=dev)
            last = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nonterminal = 1.0 - buf_done[t]
                delta = buf_rew[t] + cfg.gamma * buf_val[t + 1] * nonterminal - buf_val[t]
                last = delta + cfg.gamma * cfg.gae_lambda * nonterminal * last
                adv[t] = last
            ret = adv + buf_val[:T]

        b_obs, b_act, b_logp = buf_obs.reshape(-1, env.obs_dim), buf_act.reshape(-1), buf_logp.reshape(-1)
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
        idx = np.arange(T * N)
        for _ in range(cfg.epochs):
            np.random.shuffle(idx)
            for s in range(0, len(idx), cfg.minibatch):
                mb = torch.as_tensor(idx[s : s + cfg.minibatch], device=dev)
                d = net.dist(b_obs[mb])
                logp = d.log_prob(b_act[mb])
                ratio = torch.exp(logp - b_logp[mb])
                a = b_adv[mb]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pg = -torch.min(ratio * a, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a).mean()
                vloss = 0.5 * (net.value(b_obs[mb]) - b_ret[mb]).pow(2).mean()
                loss = pg + cfg.vf_coef * vloss - cfg.ent_coef * d.entropy().mean()
                opt.zero_grad()
                loss.backward()
                # Clip actor and critic separately so large value gradients cannot starve the policy.
                nn.utils.clip_grad_norm_(net.actor.parameters(), cfg.max_grad_norm)
                nn.utils.clip_grad_norm_(net.critic.parameters(), cfg.max_grad_norm)
                opt.step()

        if (update + 1) % eval_every == 0 or update == n_updates - 1:
            r = rollout(greedy(net, env_cfg, cfg, dev), env_cfg, episodes=128, seed=99)
            cfg.log.append({"update": update + 1, "steps": (update + 1) * T * N, **r})
            if verbose:
                print(f"  update {update + 1:4d}/{n_updates}  steps {(update + 1) * T * N:>9,}  "
                      f"cost/period {r['cost_per_period']:.2f}  fill {r['fill_rate']:.3f}")
    return net


def n_actions(env_cfg: InventoryConfig, cfg: PPOConfig) -> int:
    if cfg.action_mode in ("order_up_to", "forecast_offset"):
        return cfg.max_level // cfg.level_step + 2  # +1: explicit "skip ordering" action 0
    return env_cfg.n_actions


def to_order(a: np.ndarray, env: InventoryEnv, env_cfg: InventoryConfig, cfg: PPOConfig) -> np.ndarray:
    if cfg.action_mode in ("order_up_to", "forecast_offset"):
        skip = a == 0
        target = (a - 1) * cfg.level_step
        if cfg.action_mode == "forecast_offset":
            t = env.t + env.phase
            target = target + cfg.min_offset + sum(env.demand_mean(t + j) for j in range(env_cfg.lead_time + 1))
        q = np.where(skip, 0, np.maximum(target - env.inventory_position(), 0))
        return np.clip(np.round(q / env_cfg.order_step) * env_cfg.order_step, 0, env_cfg.max_order)
    return a * env_cfg.order_step


def greedy(net: ActorCritic, env_cfg: InventoryConfig, cfg: PPOConfig, device="cpu"):
    """Deterministic policy: argmax action."""
    def policy(env: InventoryEnv):
        with torch.no_grad():
            logits = net.actor(torch.as_tensor(env.observe(), device=device))
        return to_order(logits.argmax(-1).cpu().numpy(), env, env_cfg, cfg)

    return policy
