import numpy as np
import pytest
import torch

from rlinv.cli import load_model, main, save_model
from rlinv.env import InventoryConfig, InventoryEnv, rollout
from rlinv.policies import base_stock, random_policy, s_S, seasonal_s_S, tune
from rlinv.ppo import PPOConfig, greedy, n_actions, to_order, train_ppo

CFG = InventoryConfig()


def test_order_arrives_after_lead_time():
    env = InventoryEnv(CFG, batch=1, seed=0)
    env.on_hand[:] = 0
    env.pipeline[:] = 0
    env.step(np.array([50]))
    assert env.pipeline[0, -1] == 50 and env.on_hand[0] == 0
    env.step(np.array([0]))
    assert env.pipeline[0, 0] == 50
    env.step(np.array([0]))  # arrives at start of period L+1, then demand is served
    assert env.pipeline.sum() == 0
    assert env.on_hand[0] <= 50


def test_cost_accounting_and_lost_sales():
    env = InventoryEnv(CFG, batch=1, seed=1)
    env.on_hand[:] = 0
    env.pipeline[:] = 0
    _, r, _, info = env.step(np.array([0]))
    assert info["lost"][0] == info["demand"][0]  # nothing on hand: all demand lost
    assert -r[0] == pytest.approx(CFG.lost_sale_penalty * info["lost"][0])
    env.on_hand[:] = 1000
    _, r, _, info = env.step(np.array([10]))
    expected = CFG.order_fixed_cost + CFG.unit_cost * 0 + CFG.holding_cost * env.on_hand[0]
    # order capped by max_inventory (position already above it) -> no order costs
    assert -r[0] == pytest.approx(expected - CFG.order_fixed_cost)


def test_common_random_numbers():
    a = rollout(base_stock(80, CFG), CFG, episodes=16, seed=5)
    b = rollout(base_stock(80, CFG), CFG, episodes=16, seed=5)
    assert a == b


def test_episode_resets_at_horizon():
    env = InventoryEnv(InventoryConfig(horizon=3), batch=4, seed=0)
    for k in range(3):
        _, _, done, info = env.step(np.zeros(4))
    assert done.all() and "final_obs" in info and (env.t == 0).all()


def test_observation_shape_and_scale():
    env = InventoryEnv(CFG, batch=8, seed=0)
    o = env.observe()
    assert o.shape == (8, env.obs_dim) and o.dtype == np.float32
    assert np.abs(o).max() < 5


def test_policies_rank_sensibly():
    rnd = rollout(random_policy(CFG), CFG, episodes=64, seed=3)["cost_per_period"]
    ss = rollout(s_S(60, 100, CFG), CFG, episodes=64, seed=3)["cost_per_period"]
    sss = rollout(seasonal_s_S(0.0, 1.5, CFG), CFG, episodes=64, seed=3)["cost_per_period"]
    assert sss < ss < rnd


def test_tune_finds_grid_minimum():
    best, cost = tune(base_stock, {"S": [20, 75, 200]}, CFG, episodes=32)
    assert best["S"] == 75


def test_skip_action_never_orders():
    env = InventoryEnv(CFG, batch=5, seed=0)
    pc = PPOConfig()
    assert (to_order(np.zeros(5, int), env, CFG, pc) == 0).all()
    big = np.full(5, n_actions(CFG, pc) - 1)
    assert (to_order(big, env, CFG, pc) >= 0).all()


def test_ppo_learns_beyond_random_quickly():
    pc = PPOConfig(total_steps=150_000, n_envs=64, hidden=64, epochs=4, minibatch=2048, lr=3e-4)
    net = train_ppo(CFG, pc, eval_every=1000, verbose=False)
    ppo = rollout(greedy(net, CFG, pc), CFG, episodes=64, seed=11)["cost_per_period"]
    rnd = rollout(random_policy(CFG), CFG, episodes=64, seed=11)["cost_per_period"]
    assert ppo < 0.75 * rnd


def test_checkpoint_roundtrip(tmp_path):
    pc = PPOConfig(total_steps=13_312, n_envs=128, hidden=32, epochs=1)
    net = train_ppo(CFG, pc, eval_every=1000, verbose=False)
    save_model(net, CFG, pc, tmp_path / "m.pt")
    net2, cfg2, pc2 = load_model(tmp_path / "m.pt")
    obs = torch.as_tensor(InventoryEnv(CFG, batch=3, seed=0).observe())
    assert torch.allclose(net.actor(obs), net2.actor(obs))
    assert cfg2 == CFG and pc2.hidden == 32


def test_cli_train_smoke(tmp_path):
    assert main(["train", "--steps", "26624", "--envs", "128", "--out", str(tmp_path), "--no-plot"]) == 0
    assert (tmp_path / "results.json").exists() and (tmp_path / "ppo_inventory.pt").exists()
