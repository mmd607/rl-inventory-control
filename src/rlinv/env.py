"""Vectorized periodic-review inventory environment (lost sales, lead time, fixed order cost).

Each period, for every one of B parallel environments:
  1. the order placed L periods ago arrives,
  2. the agent orders q units (cost K * [q > 0] + c * q), arriving after L periods,
  3. seasonal Poisson demand is served from on-hand stock; unmet demand is lost (penalty p per unit),
  4. leftover stock pays holding cost h per unit.

With lost sales and a positive lead time, the optimal policy has no simple closed form,
and base-stock policies are known to be suboptimal. That makes it a good test of
whether a learned policy can match or beat tuned classical heuristics.

Everything is numpy-vectorized over B environments, so PPO can collect thousands of
transitions per step cheaply. Given the same seed, any policy sees the same demand path
(common random numbers), which makes policy comparisons low-variance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class InventoryConfig:
    lead_time: int = 2
    mean_demand: float = 20.0
    season_amplitude: float = 0.35
    season_period: int = 26
    holding_cost: float = 1.0
    lost_sale_penalty: float = 12.0
    order_fixed_cost: float = 40.0
    unit_cost: float = 2.0
    max_order: int = 100
    order_step: int = 5
    max_inventory: int = 250
    horizon: int = 104

    @property
    def n_actions(self) -> int:
        return self.max_order // self.order_step + 1


class InventoryEnv:
    def __init__(self, cfg: InventoryConfig = InventoryConfig(), batch: int = 64, seed: int = 0):
        self.cfg, self.B = cfg, batch
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ----- demand -----
    def demand_mean(self, t: np.ndarray) -> np.ndarray:
        c = self.cfg
        return c.mean_demand * (1 + c.season_amplitude * np.sin(2 * np.pi * t / c.season_period))

    # ----- core API -----
    def reset(self) -> np.ndarray:
        c = self.cfg
        self.t = np.zeros(self.B, dtype=int)
        self.phase = self.rng.integers(0, c.season_period, self.B)  # random season start
        self.on_hand = self.rng.integers(0, 3 * int(c.mean_demand), self.B).astype(float)
        self.pipeline = np.zeros((self.B, c.lead_time))  # pipeline[:, 0] arrives next
        return self.observe()

    def observe(self) -> np.ndarray:
        """Inventory position + pipeline + season clock + upcoming demand forecast, scaled to ~[0, 1]."""
        c = self.cfg
        s = self.t + self.phase
        horizon_mean = np.stack([self.demand_mean(s + k) for k in range(c.lead_time + 1)], 1)
        return np.column_stack(
            [
                self.on_hand / c.max_inventory,
                self.pipeline / c.max_order,
                (self.on_hand + self.pipeline.sum(1)) / c.max_inventory,
                np.sin(2 * np.pi * s / c.season_period),
                np.cos(2 * np.pi * s / c.season_period),
                horizon_mean.sum(1) / (c.mean_demand * (c.lead_time + 1) * 2),
                # Gap between inventory position and expected demand over the protection
                # interval, in periods of demand: the quantity (s, S) rules threshold on.
                (self.on_hand + self.pipeline.sum(1) - horizon_mean.sum(1)) / c.mean_demand / 3,
            ]
        ).astype(np.float32)

    @property
    def obs_dim(self) -> int:
        return 6 + self.cfg.lead_time

    def inventory_position(self) -> np.ndarray:
        return self.on_hand + self.pipeline.sum(1)

    def step(self, order_qty: np.ndarray):
        c = self.cfg
        q = np.clip(np.asarray(order_qty, float), 0, c.max_order)
        q = np.minimum(q, np.maximum(c.max_inventory - self.inventory_position(), 0))

        # arrivals
        self.on_hand += self.pipeline[:, 0]
        self.pipeline = np.roll(self.pipeline, -1, axis=1)
        self.pipeline[:, -1] = q

        demand = self.rng.poisson(self.demand_mean(self.t + self.phase))
        sales = np.minimum(self.on_hand, demand)
        lost = demand - sales
        self.on_hand -= sales

        cost = (
            c.order_fixed_cost * (q > 0)
            + c.unit_cost * q
            + c.holding_cost * self.on_hand
            + c.lost_sale_penalty * lost
        )
        self.t += 1
        done = self.t >= c.horizon
        info = {"cost": cost, "lost": lost, "demand": demand, "fill_rate_num": sales}
        obs = self.observe()
        if done.all():
            obs_final = obs
            obs = self.reset()
            info["final_obs"] = obs_final
        return obs, -cost, done, info


def rollout(policy, cfg: InventoryConfig, episodes: int = 256, seed: int = 123) -> dict:
    """Average cost per period of a policy(env) -> order_qty over many CRN episodes."""
    env = InventoryEnv(cfg, batch=episodes, seed=seed)
    env.reset()
    total = np.zeros(episodes)
    demand = sales = 0.0
    for _ in range(cfg.horizon):
        _, r, _, info = env.step(policy(env))
        total -= r
        demand += info["demand"].sum()
        sales += info["fill_rate_num"].sum()
    per_period = total / cfg.horizon
    return {
        "cost_per_period": float(per_period.mean()),
        "cost_se": float(per_period.std(ddof=1) / np.sqrt(episodes)),
        "fill_rate": float(sales / demand),
    }
