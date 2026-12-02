# Density benchmark (30 routes of 15 stops per cell)

Settings: model=models/experiments/v7w_s1/ppo_evrp_final.zip, norm=models/experiments/v7w_s1/vec_normalize.pkl, train_config_sha256=452a146ff293, city=True, visit=15, episodes=30, tw_prob=1.0, traffic=None, time_cost=None, solver=rust, optimal_time=180.0, seeds=5000000 + (round(10*half)*100 + stations)*1000 + route

Rows: map size (stops per km², sparse at the bottom); columns: stations (stations per km²). Stations sit in a ring around the depot.

## Difficulty

Route energy ÷ battery (direct driving), optimum's charges, routes proven optimal.

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | 0.72 · 0.00 charges · 30/30 | 0.75 · 0.00 charges · 30/30 | 0.77 · 0.00 charges · 30/30 |
| 24×24 (0.026) | 1.08 · 0.87 charges · 30/30 | 1.13 · 0.97 charges · 30/30 | 1.14 · 1.07 charges · 30/30 |
| 36×36 (0.012) | 1.68 · 2.27 charges · 30/30 | 1.64 · 2.20 charges · 30/30 | 1.73 · 2.13 charges · 30/30 |

## Gap to the optimum

**PPO Agent**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | 0.0% ± 0.0 | 0.0% ± 0.0 | 0.0% ± 0.0 |
| 24×24 (0.026) | 0.6% ± 0.2 | 1.0% ± 0.2 | 0.6% ± 0.2 |
| 36×36 (0.012) | 3.9% ± 1.0 | 2.3% ± 0.6 | 2.0% ± 0.5 |

**Smart Rule-Based**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | 0.0% ± 0.0 | 0.0% ± 0.0 | 0.0% ± 0.0 |
| 24×24 (0.026) | 3.0% ± 0.8 | 2.8% ± 0.7 | 3.8% ± 1.6 |
| 36×36 (0.012) | 13.0% ± 3.3 | 14.2% ± 5.0 | 10.0% ± 3.0 |

**Greedy Cheapest**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | 0.0% ± 0.0 | 0.0% ± 0.0 | 0.0% ± 0.0 |
| 24×24 (0.026) | 7.8% ± 2.2 | 5.1% ± 1.0 | 5.5% ± 1.8 |
| 36×36 (0.012) | 21.9% ± 3.7 | 18.7% ± 3.8 | 32.4% ± 9.2 |

**Charge When Forced**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | 0.0% ± 0.0 | 0.0% ± 0.0 | 0.0% ± 0.0 |
| 24×24 (0.026) | 5.7% ± 1.4 | 9.5% ± 1.7 | 9.7% ± 1.7 |
| 36×36 (0.012) | 20.5% ± 2.5 | 21.1% ± 2.4 | 21.3% ± 2.3 |

## Gap on the controllable cost

**PPO Agent**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | - | - | - |
| 24×24 (0.026) | 18.6% | 28.4% | 18.0% |
| 36×36 (0.012) | 25.7% | 18.8% | 16.6% |

**Smart Rule-Based**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | - | - | - |
| 24×24 (0.026) | 90.9% | 77.9% | 102.8% |
| 36×36 (0.012) | 83.2% | 115.6% | 78.4% |

**Greedy Cheapest**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | - | - | - |
| 24×24 (0.026) | 233.0% | 138.5% | 155.5% |
| 36×36 (0.012) | 143.4% | 151.5% | 272.8% |

**Charge When Forced**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | - | - | - |
| 24×24 (0.026) | 178.2% | 274.7% | 288.2% |
| 36×36 (0.012) | 130.7% | 171.0% | 170.8% |

## Paired difference to the agent

Per route: method's cost minus the agent's, ÷ optimum; mean [95% CI], share of routes where the agent is cheaper.

**Smart Rule-Based − agent**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | +0.0% [+0.0, +0.0], 0% | +0.0% [+0.0, +0.0], 0% | +0.0% [+0.0, +0.0], 0% |
| 24×24 (0.026) | +2.4% [+0.7, +4.1], 43% | +1.7% [+0.4, +3.1], 57% | +3.1% [-0.2, +6.4], 77% |
| 36×36 (0.012) | +9.1% [+2.5, +15.6], 67% | +11.9% [+1.4, +22.4], 77% | +8.0% [+1.9, +14.1], 80% |

**Greedy Cheapest − agent**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | +0.0% [+0.0, +0.0], 0% | +0.0% [+0.0, +0.0], 0% | +0.0% [+0.0, +0.0], 0% |
| 24×24 (0.026) | +7.1% [+2.6, +11.7], 63% | +4.1% [+2.1, +6.1], 83% | +4.9% [+1.2, +8.6], 80% |
| 36×36 (0.012) | +18.0% [+10.5, +25.5], 80% | +16.4% [+8.5, +24.2], 80% | +30.4% [+11.5, +49.3], 90% |

**Charge When Forced − agent**

| map (stops/km²) \ stations | 3 (0.005 @ mid size) | 6 (0.010 @ mid size) | 12 (0.021 @ mid size) |
|---|---|---|---|
| 16×16 (0.059) | +0.0% [+0.0, +0.0], 0% | +0.0% [+0.0, +0.0], 0% | +0.0% [+0.0, +0.0], 0% |
| 24×24 (0.026) | +5.1% [+2.1, +8.0], 50% | +8.4% [+4.9, +11.9], 83% | +9.0% [+5.6, +12.5], 83% |
| 36×36 (0.012) | +16.6% [+10.8, +22.3], 87% | +18.8% [+13.4, +24.1], 90% | +19.3% [+14.4, +24.2], 97% |
