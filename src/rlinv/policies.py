"""Classical inventory policies and simulation-based parameter tuning."""
from __future__ import annotations

import itertools

import numpy as np

from .env import InventoryConfig, InventoryEnv, rollout


def _round(q: np.ndarray, cfg: InventoryConfig) -> np.ndarray:
    return np.clip(np.round(q / cfg.order_step) * cfg.order_step, 0, cfg.max_order)


def base_stock(S: float, cfg: InventoryConfig):
    """Order up to S every period (no fixed-cost awareness)."""
    return lambda env: _round(np.maximum(S - env.inventory_position(), 0), cfg)


def s_S(s: float, S: float, cfg: InventoryConfig):
    """Reorder up to S only when inventory position falls to s or below."""
    def policy(env: InventoryEnv):
        ip = env.inventory_position()
        return _round(np.where(ip <= s, S - ip, 0), cfg)

    return policy


def seasonal_s_S(k_safety: float, review_extra: float, cfg: InventoryConfig):
    """(s, S) whose levels follow the demand forecast over the protection interval."""
    L = cfg.lead_time

    def policy(env: InventoryEnv):
        t = env.t + env.phase
        mu = sum(env.demand_mean(t + j) for j in range(L + 1))
        s = mu + k_safety * np.sqrt(mu)
        S = s + review_extra * env.demand_mean(t)
        ip = env.inventory_position()
        return _round(np.where(ip <= s, S - ip, 0), cfg)

    return policy


def random_policy(cfg: InventoryConfig, seed: int = 0):
    rng = np.random.default_rng(seed)
    return lambda env: _round(rng.uniform(0, cfg.max_order, env.B), cfg)


def tune(make_policy, grid: dict, cfg: InventoryConfig, episodes: int = 128, seed: int = 7):
    """Grid search on a TUNING seed; the caller evaluates the winner on a different seed."""
    best, best_cost = None, np.inf
    keys = list(grid)
    for vals in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, vals))
        if "s" in params and "S" in params and params["S"] <= params["s"]:
            continue
        r = rollout(make_policy(**params, cfg=cfg), cfg, episodes=episodes, seed=seed)
        if r["cost_per_period"] < best_cost:
            best, best_cost = params, r["cost_per_period"]
    return best, best_cost


def tuned_baselines(cfg: InventoryConfig, episodes: int = 128) -> dict:
    m = cfg.mean_demand
    out = {}
    out["base_stock"] = tune(base_stock, {"S": np.arange(m, 6 * m, 5)}, cfg, episodes)
    out["s_S"] = tune(
        s_S, {"s": np.arange(m, 5 * m, 5), "S": np.arange(2 * m, 7 * m, 10)}, cfg, episodes
    )
    out["seasonal_s_S"] = tune(
        seasonal_s_S,
        {"k_safety": np.arange(-1.0, 3.01, 0.25), "review_extra": np.arange(0.5, 4.01, 0.5)},
        cfg,
        episodes,
    )
    return out
