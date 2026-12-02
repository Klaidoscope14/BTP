# Density benchmark (30 routes of 15 stops per cell)

Settings: model=models/experiments/v8_s1/ppo_evrp_final.zip, norm=models/experiments/v8_s1/vec_normalize.pkl, train_config_sha256=8970d4bd6468, city=True, visit=15, episodes=30, tw_prob=0.0, traffic=synthetic, time_cost=10.0, solver=rust, optimal_time=180.0, seeds=5000000 + (round(10*half)*100 + stations)*1000 + route

Rows: map size (stops per km², sparse at the bottom); columns: stations (stations per km²). Stations sit in a ring around the depot.

## Difficulty

Route energy ÷ battery (direct driving), optimum's charges, routes proven optimal.

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | 1.13 · 0.67 charges · 30/30 | 1.17 · 0.93 charges · 30/30 | 1.19 · 1.57 charges · 30/30 |
| 24×24 (0.026) | 1.69 · 2.27 charges · 30/30 | 1.76 · 2.37 charges · 30/30 | 1.76 · 2.72 charges · 29/30 |
| 36×36 (0.012) | 2.61 · 3.43 charges · 30/30 | 2.55 · 3.40 charges · 20/30 | 2.66 · 3.29 charges · 7/30 |

## Gap to the optimum

**PPO Agent**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | 2.3% ± 0.4 | 2.0% ± 0.4 | 2.0% ± 0.4 |
| 24×24 (0.026) | 3.5% ± 0.6 | 2.3% ± 0.4 | 3.8% ± 0.5 |
| 36×36 (0.012) | 5.4% ± 0.8 | 6.1% ± 1.0 | 4.9% ± 1.0 |

**Smart Rule-Based**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | 1.1% ± 0.5 | 2.0% ± 0.5 | 3.1% ± 0.7 |
| 24×24 (0.026) | 8.0% ± 1.2 | 6.7% ± 0.8 | 8.8% ± 1.0 |
| 36×36 (0.012) | 14.2% ± 1.2 | 17.0% ± 2.4 | 15.6% ± 1.9 |

**Greedy Cheapest**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | 1.5% ± 0.5 | 2.0% ± 0.6 | 3.0% ± 0.6 |
| 24×24 (0.026) | 7.9% ± 1.2 | 6.1% ± 0.9 | 9.2% ± 1.1 |
| 36×36 (0.012) | 10.7% ± 1.4 | 15.0% ± 1.5 | 22.5% ± 3.7 |

**Charge When Forced**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | 0.9% ± 0.3 | 1.1% ± 0.3 | 2.4% ± 0.5 |
| 24×24 (0.026) | 7.2% ± 1.2 | 6.3% ± 0.7 | 6.5% ± 0.7 |
| 36×36 (0.012) | 9.2% ± 1.0 | 10.7% ± 1.0 | 15.3% ± 4.7 |

## Gap on the controllable cost

**PPO Agent**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | 2.7% | 2.4% | 2.4% |
| 24×24 (0.026) | 4.1% | 2.7% | 4.5% |
| 36×36 (0.012) | 6.3% | 6.9% | 5.7% |

**Smart Rule-Based**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | 1.4% | 2.5% | 3.8% |
| 24×24 (0.026) | 9.3% | 7.8% | 10.3% |
| 36×36 (0.012) | 16.0% | 18.8% | 18.1% |

**Greedy Cheapest**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | 2.0% | 2.5% | 3.6% |
| 24×24 (0.026) | 9.3% | 6.8% | 11.0% |
| 36×36 (0.012) | 12.4% | 17.2% | 26.4% |

**Charge When Forced**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | 1.2% | 1.3% | 3.0% |
| 24×24 (0.026) | 8.7% | 7.3% | 7.7% |
| 36×36 (0.012) | 10.5% | 12.6% | 17.9% |

## Paired difference to the agent

Per route: method's cost minus the agent's, ÷ optimum; mean [95% CI], share of routes where the agent is cheaper.

**Smart Rule-Based − agent**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | -1.1% [-2.2, -0.1], 10% | +0.0% [-0.8, +0.9], 27% | +1.1% [+0.0, +2.1], 53% |
| 24×24 (0.026) | +4.5% [+1.7, +7.2], 73% | +4.3% [+2.6, +6.1], 80% | +5.0% [+2.5, +7.5], 79% |
| 36×36 (0.012) | +8.8% [+5.7, +12.0], 87% | +10.9% [+4.9, +16.8], 90% | +10.7% [+5.5, +15.9], 100% |

**Greedy Cheapest − agent**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | -0.7% [-1.9, +0.5], 20% | +0.1% [-0.8, +0.9], 33% | +0.9% [-0.1, +2.0], 40% |
| 24×24 (0.026) | +4.3% [+1.8, +6.8], 67% | +3.7% [+1.7, +5.8], 67% | +5.4% [+3.5, +7.4], 86% |
| 36×36 (0.012) | +5.4% [+1.9, +8.8], 70% | +8.9% [+5.0, +12.9], 80% | +17.6% [+8.3, +26.9], 100% |

**Charge When Forced − agent**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | -1.3% [-2.3, -0.4], 10% | -0.9% [-1.5, -0.3], 13% | +0.4% [-0.5, +1.3], 37% |
| 24×24 (0.026) | +3.6% [+1.1, +6.1], 67% | +4.0% [+2.6, +5.4], 80% | +2.7% [+1.6, +3.8], 76% |
| 36×36 (0.012) | +3.8% [+1.0, +6.7], 73% | +4.6% [+1.4, +7.8], 75% | +10.4% [-3.0, +23.8], 57% |
