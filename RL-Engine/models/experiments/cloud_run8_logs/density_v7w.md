# Density benchmark (30 routes of 15 stops per cell)

Settings: model=models/experiments/v7w_s1/ppo_evrp_final.zip, norm=models/experiments/v7w_s1/vec_normalize.pkl, train_config_sha256=452a146ff293, city=True, visit=15, episodes=30, tw_prob=0.0, traffic=None, time_cost=None, solver=rust, optimal_time=180.0, seeds=5000000 + (round(10*half)*100 + stations)*1000 + route

Rows: map size (stops per km², sparse at the bottom); columns: stations (stations per km²). Stations sit in a ring around the depot.

## Difficulty

Route energy ÷ battery (direct driving), optimum's charges, routes proven optimal.

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | 0.72 · 0.00 charges · 30/30 | 0.75 · 0.00 charges · 30/30 | 0.77 · 0.00 charges · 30/30 |
| 24×24 (0.026) | 1.08 · 0.90 charges · 30/30 | 1.13 · 0.97 charges · 30/30 | 1.14 · 1.00 charges · 30/30 |
| 36×36 (0.012) | 1.68 · 1.77 charges · 30/30 | 1.64 · 1.77 charges · 30/30 | 1.73 · 1.97 charges · 30/30 |

## Gap to the optimum

**PPO Agent**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | 0.0% ± 0.0 | 0.0% ± 0.0 | 0.0% ± 0.0 |
| 24×24 (0.026) | 0.4% ± 0.2 | 1.1% ± 0.3 | 0.5% ± 0.1 |
| 36×36 (0.012) | 2.9% ± 0.7 | 1.4% ± 0.4 | 0.9% ± 0.2 |

**Smart Rule-Based**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | 0.0% ± 0.0 | 0.0% ± 0.0 | 0.0% ± 0.0 |
| 24×24 (0.026) | 4.0% ± 1.0 | 4.1% ± 0.9 | 3.0% ± 0.6 |
| 36×36 (0.012) | 7.4% ± 1.1 | 9.2% ± 1.4 | 7.5% ± 1.2 |

**Greedy Cheapest**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | 0.0% ± 0.0 | 0.0% ± 0.0 | 0.0% ± 0.0 |
| 24×24 (0.026) | 6.7% ± 1.5 | 5.4% ± 1.1 | 4.7% ± 0.8 |
| 36×36 (0.012) | 13.6% ± 2.2 | 10.0% ± 1.4 | 8.8% ± 1.4 |

**Charge When Forced**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | 0.0% ± 0.0 | 0.0% ± 0.0 | 0.0% ± 0.0 |
| 24×24 (0.026) | 5.8% ± 1.5 | 9.3% ± 1.7 | 10.0% ± 1.9 |
| 36×36 (0.012) | 21.1% ± 2.7 | 20.2% ± 2.5 | 21.4% ± 2.9 |

## Gap on the controllable cost

**PPO Agent**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | - | - | - |
| 24×24 (0.026) | 12.2% | 30.6% | 13.7% |
| 36×36 (0.012) | 21.6% | 11.6% | 8.4% |

**Smart Rule-Based**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | - | - | - |
| 24×24 (0.026) | 117.9% | 112.2% | 85.2% |
| 36×36 (0.012) | 52.5% | 81.2% | 69.6% |

**Greedy Cheapest**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | - | - | - |
| 24×24 (0.026) | 206.4% | 144.0% | 138.1% |
| 36×36 (0.012) | 101.2% | 86.9% | 80.4% |

**Charge When Forced**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | - | - | - |
| 24×24 (0.026) | 181.1% | 270.5% | 313.4% |
| 36×36 (0.012) | 153.9% | 178.9% | 190.4% |

## Paired difference to the agent

Per route: method's cost minus the agent's, ÷ optimum; mean [95% CI], share of routes where the agent is cheaper.

**Smart Rule-Based − agent**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | +0.0% [+0.0, +0.0], 0% | +0.0% [+0.0, +0.0], 0% | +0.0% [+0.0, +0.0], 0% |
| 24×24 (0.026) | +3.6% [+1.5, +5.6], 53% | +2.9% [+1.1, +4.7], 60% | +2.5% [+1.3, +3.7], 77% |
| 36×36 (0.012) | +4.5% [+1.8, +7.2], 67% | +7.8% [+4.9, +10.7], 100% | +6.6% [+4.2, +9.1], 90% |

**Greedy Cheapest − agent**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | +0.0% [+0.0, +0.0], 0% | +0.0% [+0.0, +0.0], 0% | +0.0% [+0.0, +0.0], 0% |
| 24×24 (0.026) | +6.3% [+3.1, +9.5], 63% | +4.2% [+1.9, +6.6], 70% | +4.2% [+2.6, +5.9], 83% |
| 36×36 (0.012) | +10.6% [+5.7, +15.6], 70% | +8.7% [+5.8, +11.5], 87% | +7.8% [+4.8, +10.9], 87% |

**Charge When Forced − agent**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | +0.0% [+0.0, +0.0], 0% | +0.0% [+0.0, +0.0], 0% | +0.0% [+0.0, +0.0], 0% |
| 24×24 (0.026) | +5.4% [+2.4, +8.4], 53% | +8.1% [+4.5, +11.7], 83% | +9.5% [+5.5, +13.5], 77% |
| 36×36 (0.012) | +18.1% [+12.3, +23.9], 87% | +18.8% [+13.5, +24.2], 97% | +20.5% [+14.2, +26.8], 97% |
