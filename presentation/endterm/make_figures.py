"""Charts for the end-term slides. Every number is copied from the run logs
(RL-Engine/models/experiments/cloud_run*_logs, RL-Engine/PLAN.md and
docs/PROJECT_LOG.md). Run: python make_figures.py  -> figures/*.pdf"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

INK = "#1f2a44"
GRID = "#d9dde5"
C = {"v6": "#2b6cb0", "v5": "#90b4dc", "smart": "#dd8a2e", "greedy": "#9aa3b2",
     "forced": "#c9ced8", "opt": "#1f2a44", "v4": "#c3d6ec", "v2": "#dfe9f5"}

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)


def label_bars(ax, bars, fmt="{:.1f}%"):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.8, fmt.format(h),
                ha="center", va="bottom", fontsize=8.5, color=INK)


# 1. Gap to the optimum on the four test sets (original maps)
sets = ["Short", "Short +\nwindows", "Long", "Long +\nwindows"]
rows = [("v6 (ours)", [10.2, 20.8, 21.4, 28.7], C["v6"]),
        ("v5", [16.0, 25.3, 25.0, 30.9], C["v5"]),
        ("Smart rule-based", [35.4, 47.0, 51.2, 48.1], C["smart"]),
        ("Greedy cheapest", [48.1, 50.4, 73.3, 67.3], C["greedy"])]
fig, ax = plt.subplots(figsize=(8, 3.8))
x = np.arange(len(sets))
w = 0.2
for i, (name, vals, col) in enumerate(rows):
    label_bars(ax, ax.bar(x + (i - 1.5) * w, vals, w, label=name, color=col))
ax.set_xticks(x, sets)
ax.set_ylabel("Extra cost over the optimum (%)")
ax.set_ylim(0, 82)
ax.legend(ncol=4, loc="upper left", fontsize=9.5)
save(fig, "gap_test_sets.pdf")

# 2. Version history: short / long test gap (no windows), clamp on
vers = ["v2+clamp", "v4+clamp", "v5", "v6"]
short = [21.3, 37.9, 16.0, 10.2]
fig, ax = plt.subplots(figsize=(5.2, 3.4))
bars = ax.bar(vers, short, color=[C["v2"], C["v4"], C["v5"], C["v6"]], edgecolor=INK,
              linewidth=0.6)
label_bars(ax, bars)
ax.axhline(35.4, color=C["smart"], ls="--", lw=1.4)
ax.text(3.45, 36.4, "smart rule-based 35.4%", ha="right", va="bottom",
        fontsize=9, color=C["smart"])
ax.set_ylabel("Gap on short test routes (%)")
ax.set_ylim(0, 45)
save(fig, "versions_short_gap.pdf")

# 3. Unseen station counts
st = [4, 6, 8, 12]
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.plot(st, [19.0, 17.8, 15.7, 10.9], "o-", color=C["v6"], lw=2.2, label="v6 (one model)")
ax.plot([6], [29.2], "s", color=C["v5"], ms=8, label="v5 (6 stations only)")
ax.plot(st, [50.2, 47.8, 41.3, 35.1], "o--", color=C["smart"], lw=1.8, label="Smart rule-based")
ax.plot(st, [69.4, 60.5, 52.6, 41.6], "o:", color=C["greedy"], lw=1.8, label="Greedy cheapest")
ax.set_xticks(st)
ax.set_xlabel("Stations on the (unseen) map")
ax.set_ylabel("Gap to optimum (%)")
ax.set_ylim(0, 75)
ax.legend(fontsize=9, loc="upper right")
save(fig, "unseen_stations.pdf")

# 4. Architecture vs training budget (run 4)
labels = ["v5 recipe\n2M", "v5 recipe\n4M", "encoder\n2M", "encoder\n4M (v6)"]
vals = [25.0, 25.6, 20.9, 21.4]
fig, ax = plt.subplots(figsize=(5.2, 3.4))
bars = ax.bar(labels, vals, color=[C["v5"], C["v5"], C["v6"], C["v6"]], edgecolor=INK,
              linewidth=0.6)
label_bars(ax, bars)
ax.set_ylabel("Gap on long test routes (%)")
ax.set_ylim(0, 32)
save(fig, "budget_control.pdf")

# 5. Phase 1 (manual simulation): toy world costs
fig, ax = plt.subplots(figsize=(4.6, 3.2))
bars = ax.bar(["Brute-force\noptimum", "Smart\nrule-based", "Greedy\n(charge when low)"],
              [17.10, 18.48, 42.69], color=[C["opt"], C["smart"], C["greedy"]])
for b in bars:
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"${b.get_height():.2f}",
            ha="center", fontsize=9.5, color=INK)
ax.set_ylabel("Route cost ($)")
ax.set_ylim(0, 50)
save(fig, "phase1_toy.pdf")

# 6. City scale: normal gap vs controllable-cost gap (v6 zero-shot, 25-30 stops)
meth = ["v6 (zero-shot)", "Smart rule-based", "Greedy cheapest", "Charge when forced"]
gap = [3.9, 12.1, 14.7, 43.0]
ctrl = [28.7, 90.1, 111.3, 335.2]
fig, axs = plt.subplots(1, 2, figsize=(8, 3.2))
cols = [C["v6"], C["smart"], C["greedy"], C["forced"]]
for a, vals, title in ((axs[0], gap, "Gap on total cost"),
                       (axs[1], ctrl, "Gap on controllable cost")):
    bars = a.barh(meth[::-1], vals[::-1], color=cols[::-1])
    for b in bars:
        a.text(b.get_width() * 1.02 + 0.5, b.get_y() + b.get_height() / 2,
               f"{b.get_width():.1f}%", va="center", fontsize=9, color=INK)
    a.set_title(title, fontsize=11, color=INK)
    a.set_xlim(0, max(vals) * 1.3)
    a.grid(axis="y", visible=False)
axs[1].set_yticklabels([])
save(fig, "city_gaps.pdf")
print("figures written to", OUT)

# 7. Hourly prices of the sample map's stations
import json  # noqa: E402
with open(os.path.join(os.path.dirname(OUT), "..", "..", "RL-Engine", "examples",
                       "sample_map.json")) as f:
    spec = json.load(f)
fig, ax = plt.subplots(figsize=(5.4, 3.6))
pal = ["#2b6cb0", "#dd8a2e", "#3c9d74", "#8a5bb8", "#c2543d", "#6b7a8f"]
for s, col in zip(spec["stations"], pal):
    p = s["prices"] + [s["prices"][-1]]
    ax.step(range(25), p, where="post", color=col, lw=1.8, label=s["name"])
ax.set_xticks(range(0, 25, 4))
ax.set_xlabel("Hour of day")
ax.set_ylabel("Price ($/kWh)")
ax.legend(ncol=3, fontsize=8.5, loc="upper left")
ax.set_ylim(0, max(max(s["prices"]) for s in spec["stations"]) * 1.35)
save(fig, "station_prices.pdf")

# 8. v7 at city scale (run 5): controllable-cost gap, 25-30 stops
meth = ["v7 (physics inputs)", "v6 retrained, no physics", "v6 zero-shot",
        "Smart rule-based", "Greedy cheapest"]
ctrl = [7.0, 9.1, 18.0, 75.6, 133.4]
tot = [0.9, 1.2, 2.2, 9.4, 17.2]
cols = [C["v6"], "#5f9bd1", C["v5"], C["smart"], C["greedy"]]
fig, ax = plt.subplots(figsize=(8, 3.3))
bars = ax.barh(meth[::-1], ctrl[::-1], color=cols[::-1])
for b, t in zip(bars, tot[::-1]):
    ax.text(b.get_width() + 1.5, b.get_y() + b.get_height() / 2,
            f"{b.get_width():.1f}%   (bill: {t:.1f}%)", va="center", fontsize=9, color=INK)
ax.set_xlabel("Gap on the controllable cost (%)")
ax.set_xlim(0, 175)
ax.grid(axis="y", visible=False)
save(fig, "city_v7.pdf")
