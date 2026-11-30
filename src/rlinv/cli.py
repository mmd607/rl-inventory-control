"""Train PPO and benchmark it against tuned classical inventory policies."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .env import InventoryConfig, InventoryEnv, rollout
from .policies import base_stock, random_policy, s_S, seasonal_s_S, tuned_baselines
from .ppo import ActorCritic, PPOConfig, greedy, n_actions, train_ppo

TEST_SEED = 2026
FACTORIES = {"base_stock": base_stock, "s_S": s_S, "seasonal_s_S": seasonal_s_S}


def save_model(net: ActorCritic, env_cfg: InventoryConfig, ppo_cfg: PPOConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {k: v for k, v in asdict(ppo_cfg).items() if k != "log"}
    torch.save({"state_dict": net.state_dict(), "env": asdict(env_cfg), "ppo": cfg}, path)


def load_model(path: Path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    env_cfg, ppo_cfg = InventoryConfig(**ck["env"]), PPOConfig(**ck["ppo"])
    ppo_cfg.device = "cpu"
    obs_dim = InventoryEnv(env_cfg, batch=1).obs_dim
    net = ActorCritic(obs_dim, n_actions(env_cfg, ppo_cfg), ppo_cfg.hidden)
    net.load_state_dict(ck["state_dict"])
    return net, env_cfg, ppo_cfg


def benchmark(policies: dict, cfg: InventoryConfig, episodes: int = 1024) -> dict:
    return {name: rollout(pol, cfg, episodes=episodes, seed=TEST_SEED) for name, pol in policies.items()}


def plot(policies: dict, cfg: InventoryConfig, log: list, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    if log:
        ax[0].plot([r["steps"] / 1e6 for r in log], [r["cost_per_period"] for r in log], color="#7c3aed", label="PPO (greedy eval)")
    colors = {"base_stock": "#9ca3af", "s_S": "#f59e0b", "seasonal_s_S": "#16a34a"}
    for name in colors:
        if name in policies:
            c = rollout(policies[name], cfg, episodes=256, seed=99)["cost_per_period"]
            ax[0].axhline(c, ls="--", color=colors[name], label=f"{name} (tuned)")
    ax[0].set(xlabel="environment steps (millions)", ylabel="cost per period", title="PPO learning curve")
    ax[0].set_ylim(top=130)
    ax[0].legend()

    for name, color in (("PPO", "#7c3aed"), ("seasonal_s_S", "#16a34a")):
        env = InventoryEnv(cfg, batch=1, seed=7)
        env.reset()
        env.phase[:] = 0
        ip, orders = [], []
        for _ in range(52):
            q = policies[name](env)
            ip.append(env.inventory_position()[0])
            orders.append(q[0])
            env.step(q)
        ax[1].plot(ip, color=color, label=f"{name} inventory position")
        ax[1].bar(np.arange(52) + (0.2 if name == "PPO" else -0.2), orders, width=0.4, color=color, alpha=0.35)
    t = np.arange(52)
    ax[1].plot(env.demand_mean(t) * (cfg.lead_time + 1), color="#555", ls=":", label="demand over lead time + 1")
    ax[1].set(xlabel="week", ylabel="units", title="One year, same demand path (bars = orders)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    path = out / "benchmark.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rlinv", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="tune baselines, train PPO, benchmark, save model + report")
    t.add_argument("--steps", type=int, default=8_000_000)
    t.add_argument("--envs", type=int, default=256)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="cpu", help="cpu or cuda")
    t.add_argument("--out", type=Path, default=Path("outputs"))
    t.add_argument("--model", type=Path, default=None, help="where to save the checkpoint")
    t.add_argument("--no-plot", action="store_true")
    e = sub.add_parser("evaluate", help="benchmark a saved PPO checkpoint against tuned baselines")
    e.add_argument("--model", type=Path, default=Path("models/ppo_inventory.pt"))
    e.add_argument("--episodes", type=int, default=1024)
    a = ap.parse_args(argv)

    if a.cmd == "train":
        cfg = InventoryConfig()
        print("Tuning classical baselines on a tuning seed ...")
        tuned = tuned_baselines(cfg)
        for k, (params, c) in tuned.items():
            print(f"  {k:13s} {({p: float(v) for p, v in params.items()})}  tuning cost {c:.2f}")
        pc = PPOConfig(total_steps=a.steps, n_envs=a.envs, seed=a.seed, device=a.device)
        print(f"Training PPO for {a.steps:,} steps on {a.device} ...")
        t0 = time.time()
        net = train_ppo(cfg, pc, eval_every=max(1, (a.steps // (pc.rollout_len * pc.n_envs)) // 12))
        train_s = time.time() - t0
        net = net.cpu()
        pc.device = "cpu"
        policies = {k: FACTORIES[k](**p, cfg=cfg) for k, (p, _) in tuned.items()}
        policies["random"] = random_policy(cfg)
        policies["PPO"] = greedy(net, cfg, pc)
        res = benchmark(policies, cfg)
        print(f"\nHeld-out test (seed {TEST_SEED}, 1024 episodes x {cfg.horizon} weeks):")
        for k, r in sorted(res.items(), key=lambda kv: kv[1]["cost_per_period"]):
            print(f"  {k:13s} cost/period {r['cost_per_period']:7.2f} +/- {r['cost_se']:.2f}   fill rate {r['fill_rate']:.3f}")
        a.out.mkdir(parents=True, exist_ok=True)
        save_model(net, cfg, pc, a.model or a.out / "ppo_inventory.pt")
        (a.out / "results.json").write_text(json.dumps(
            {"test": res, "baseline_params": {k: {p: float(v) for p, v in prm.items()} for k, (prm, _) in tuned.items()},
             "training_seconds": round(train_s, 1), "learning_curve": pc.log}, indent=2))
        if not a.no_plot:
            print(f"Plot: {plot(policies, cfg, pc.log, a.out)}")
        return 0

    net, cfg, pc = load_model(a.model)
    tuned = tuned_baselines(cfg)
    policies = {k: FACTORIES[k](**p, cfg=cfg) for k, (p, _) in tuned.items()}
    policies["PPO"] = greedy(net, cfg, pc)
    res = benchmark(policies, cfg, a.episodes)
    for k, r in sorted(res.items(), key=lambda kv: kv[1]["cost_per_period"]):
        print(f"  {k:13s} cost/period {r['cost_per_period']:7.2f} +/- {r['cost_se']:.2f}   fill rate {r['fill_rate']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
