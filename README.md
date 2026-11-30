# Reinforcement Learning for Inventory Control (PPO vs tuned (s, S))

Can a deep RL agent learn an inventory policy as good as the ones operations research has refined for decades? This project tests that on a problem where the textbook answer does not apply:

- **Lost sales.** Demand that cannot be met is gone, not backordered.
- **Lead time of 2 periods.** Orders arrive later, so the agent must plan ahead.
- **Fixed ordering cost.** Every order pays a setup cost, so it pays to batch orders.
- **Seasonal Poisson demand.** The mean demand moves through a 26-week cycle.

With lost sales and a positive lead time, no simple policy is known to be optimal and base-stock policies are provably suboptimal. That makes this a fair contest.

PPO is implemented **from scratch in PyTorch** (clipped objective, GAE, separate actor and critic gradient clipping, learning-rate annealing). It runs against a **numpy-vectorized environment** that simulates 256 parallel stores.

![Benchmark](docs/benchmark.png)

## Results (held-out demand, 1,024 episodes × 104 weeks, common random numbers)

| Policy | Cost per period | Fill rate | vs PPO |
|---|---|---|---|
| Seasonal (s, S), tuned (forecast-aware heuristic) | **84.45 ± 0.09** | 0.970 | −0.3% |
| **PPO (this repo)** | **84.73 ± 0.08** | 0.979 | |
| (s, S), tuned | 93.38 ± 0.10 | 0.953 | +10.2% |
| Base-stock, tuned | 106.33 ± 0.09 | 0.957 | +25.5% |
| Random | 262.55 ± 0.11 | 0.991 | |

Each classical policy's parameters were grid-searched by simulation on a separate tuning seed. All policies were then scored on the same held-out demand paths.

**What the numbers show**

- **PPO comes within 0.3% of the strongest heuristic.** That heuristic is a hand-built seasonal (s, S) rule that knows the demand forecast. PPO matches it without being told the policy structure.
- **PPO is 9% cheaper than a tuned static (s, S)** and 20% cheaper than base-stock. It learned to batch orders to save on the fixed cost (base-stock cannot) and to follow the seasonal cycle (static (s, S) cannot).
- **PPO buys a higher fill rate.** It holds slightly more stock than the seasonal heuristic: 97.9% vs 97.0% of demand served, at nearly the same total cost.
- **The OR baseline is an honest one.** PPO does not beat the well-designed heuristic. A careful baseline matters as much as the RL agent.

## Design decisions that made PPO work

The first attempts, with raw order-quantity actions, collapsed to "never order" or stalled at about 100 cost per period. The fixes below are the core of the project.

| Change | Why it helps |
|---|---|
| **Structured action space.** The action is an order-up-to target, set as the demand forecast over lead time + 1 plus a learned offset, plus an explicit "skip" action. | Base-stock becomes one constant action and "do not order" is always available, so the agent can discover fixed-cost batching. |
| **Inventory-gap feature.** The observation includes (inventory position − forecast demand) in periods of demand. | This is the quantity (s, S) rules threshold on. Without it, the MLP has to rebuild it from raw, badly scaled inputs. |
| **Separate gradient clipping for actor and critic** | Large value-loss gradients were starving the policy update under a shared clip. |
| **Reward scaling (×0.001) and 256 parallel environments** | Keeps value targets near 1 and lowers the variance of a very noisy cost signal. |

## Quick start

```bash
pip install -e ".[dev]"

# Benchmark the included trained checkpoint (no training needed)
rlinv evaluate --model models/ppo_inventory.pt

# Full pipeline: tune baselines, train PPO (8M steps, ~10 min on CPU), benchmark, plot
rlinv train --out outputs --model models/ppo_inventory.pt

pytest   # 11 tests, ~20 s
```

## Environment

| Parameter | Value |
|---|---|
| Lead time | 2 periods |
| Mean demand | 20/period, ±35% seasonal over 26 periods, Poisson |
| Holding cost | 1 per unit per period |
| Lost-sale penalty | 12 per unit |
| Fixed / unit order cost | 40 / 2 |
| Episode | 104 periods, random season start and initial stock |

The tests check order arrival timing, lost-sales accounting, common random numbers, episode resets, that the skip action never orders, that tuning finds the grid optimum, that PPO beats random within 150k steps, and that checkpoints round-trip.

## Layout

```
src/rlinv/
  env.py        vectorized lost-sales inventory env + CRN rollout evaluator
  policies.py   base-stock, (s,S), seasonal (s,S), simulation-based tuning
  ppo.py        actor-critic, PPO with GAE, structured action spaces
  cli.py        `rlinv train` / `rlinv evaluate`, checkpointing, plots
models/         trained PPO checkpoint
docs/           benchmark plot and full results (incl. learning curve)
```

## License

MIT
