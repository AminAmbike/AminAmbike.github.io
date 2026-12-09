"""
SYDE 572 - Assignment 5
Draws the figures of the report from vi_results.json and q_results.json
(run vi_experiments.py and q_experiments.py first).

    python3 make_figures.py
"""
import json
import os
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from scipy import stats

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(HERE, "..", "media")
os.makedirs(MEDIA, exist_ok=True)
VI = json.load(open(os.path.join(HERE, "vi_results.json")))
Q = json.load(open(os.path.join(HERE, "q_results.json")))

INK = "#1d2330"
MUTED = "#6b6f7a"
GRID = "#e6e4df"
SURFACE = "#fcfcfb"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
VIOLET = "#4a3aa7"
AQUA = "#1baf7a"
RED = "#e34948"
LIGHT = "#c9c6bf"
GREY = "#8d8f96"

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "mathtext.fontset": "stixsans", "font.size": 10.5,
    "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "axes.labelcolor": INK, "axes.edgecolor": LIGHT, "axes.linewidth": 0.8, "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "legend.frameon": False, "legend.fontsize": 9.5, "savefig.dpi": 200,
    "savefig.bbox": "tight", "savefig.facecolor": SURFACE,
})


def save(fig, name):
    fig.savefig(os.path.join(MEDIA, name))
    plt.close(fig)
    print("saved", name)


def t_band(rows):
    """Mean over instances and the half-width of a 95% t interval (rows = instances)."""
    rows = np.asarray(rows, dtype=float)
    n = rows.shape[0]
    half = stats.t.ppf(0.975, n - 1) * rows.std(axis=0, ddof=1) / np.sqrt(n)
    return rows.mean(axis=0), half


def q_rows(d):
    return d[[k for k in d if k.startswith("Q")][0]]


def cumulative_panel(ax, entries, title):
    """entries: list of (label, per-episode reward rows, colour, linestyle)."""
    for label, rows, col, ls in entries:
        m, h = t_band(np.cumsum(rows, axis=1))
        x = np.arange(1, len(m) + 1)
        ax.plot(x, m, color=col, lw=2, ls=ls, label=f"{label}  ({m[-1]:.0f})")
        ax.fill_between(x, m - h, m + h, color=col, alpha=0.14, lw=0)
    ax.set_xlabel("episode")
    ax.set_ylabel("cumulative reward")
    ax.set_title(title)
    ax.legend(loc="lower left")


def smooth_panel(ax, entries, title, w=10):
    """Per-episode reward of the 300-episode runs, moving average over w episodes."""
    k = np.ones(w) / w
    for label, rows, col, ls in entries:
        rows = np.asarray(rows, dtype=float)
        sm = np.array([np.convolve(r, k, mode="valid") for r in rows])
        m, h = t_band(sm)
        x = np.arange(w, w + len(m))
        ax.plot(x, m, color=col, lw=1.8, ls=ls, label=label)
        ax.fill_between(x, m - h, m + h, color=col, alpha=0.14, lw=0)
    ax.axhline(-1.0, color=INK, lw=0.8, ls=":")
    ax.text(300, -1.0, "best possible ≈ −1.0 ", ha="right", va="bottom", fontsize=8.5, color=MUTED)
    ax.set_xlabel("episode")
    ax.set_ylabel(f"reward per episode ({w}-episode moving average)")
    ax.set_title(title)


def compare(names_labels_cols, fname, title_left, title_right, random_too=True):
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4))
    left, right = [], []
    for name, label, col in names_labels_cols:
        left.append((label, q_rows(Q["demo"][name]["data"]), col, "-"))
        right.append((label, q_rows(Q["long"][name]), col, "-"))
    if random_too:
        left.append(("Random", Q["demo"]["default"]["data"]["Random"], GREY, "--"))
        right.append(("Random", Q["long"]["default"]["Random"], GREY, "--"))
    cumulative_panel(axes[0], left, title_left)
    smooth_panel(axes[1], right, title_right + " (colours as on the left)")
    fig.tight_layout(w_pad=3)
    save(fig, fname)


# ------------------------------------------------------------------ Problem 2
DEF = ("default", "Q-learning, ε = 0.1, α = 0.2", BLUE)
compare([DEF], "f_q_default.png", "Demo run: 5 instances × 60 episodes", "Longer run: 10 instances × 300 episodes")
compare([("eps_0.01", "ε = 0.01", VIOLET), ("default", "ε = 0.1 (default)", BLUE),
         ("eps_0.5", "ε = 0.5", ORANGE), ("eps_0.99", "ε = 0.99", AQUA)],
        "f_q_eps.png", "Exploration rate ε: demo run (60 episodes)", "Exploration rate ε: 300 episodes")
compare([("eps_0", "ε = 0 (always greedy)", VIOLET), ("default", "ε = 0.1 (default)", BLUE),
         ("eps_1", "ε = 1 (always random)", ORANGE)],
        "f_q_eps_extreme.png", "ε = 0 and ε = 1: demo run (60 episodes)", "ε = 0 and ε = 1: 300 episodes")
compare([("alpha_0.01", "α = 0.01", VIOLET), ("default", "α = 0.2 (default)", BLUE),
         ("alpha_0.5", "α = 0.5", ORANGE), ("alpha_0.99", "α = 0.99", AQUA)],
        "f_q_alpha.png", "Learning rate α: demo run (60 episodes)", "Learning rate α: 300 episodes")
compare([("default", "uniform (ε-greedy, ε = 0.1)", BLUE), ("softmax", "softmax (β = 0.2)", ORANGE)],
        "f_q_explore.png", "Exploration policy: demo run (60 episodes)", "Exploration policy: 300 episodes")
compare([("default", "no annealing", BLUE), ("anneal", "annealing", ORANGE)],
        "f_q_anneal.png", "Annealing: demo run (60 episodes)", "Annealing: 300 episodes")

# boxed start: only the demo run is needed, both agents are identical
fig, ax = plt.subplots(figsize=(6.4, 4.2))
cumulative_panel(ax, [("Q-learning", q_rows(Q["demo"]["boxed"]["data"]), BLUE, "-"),
                      ("Random", Q["demo"]["boxed"]["data"]["Random"], ORANGE, "--")],
                 "Start cell walled in: demo run")
save(fig, "f_q_boxed.png")

# annealing schedule: the divisor 1 + (t / 1000)(k + 1) / 2000 along a typical run
fig, ax = plt.subplots(figsize=(6.4, 4.0))
ep = np.arange(0, 301)
for steps_per_ep, col, lab in ((200, ORANGE, "every episode times out (200 steps)"),
                               (40, BLUE, "about 40 steps per episode (this maze)")):
    t = ep * steps_per_ep
    f = 1 + (t / 1000) * (ep + 1) / 2000
    ax.plot(ep, 0.1 / f, color=col, lw=2, label=f"ε, {lab}")
ax.axvline(60, color=MUTED, lw=0.8, ls=":")
ax.text(62, 0.096, "end of the demo run", fontsize=8.5, color=MUTED)
ax.set_xlabel("episode k")
ax.set_ylabel("ε after annealing (ε₀ = 0.1)")
ax.set_title("Annealing schedule of the library")
ax.legend(loc="lower left")
save(fig, "f_q_anneal_schedule.png")

# ------------------------------------------------------------------ Problem 1
# (b) value of the start state per sweep, for each discount factor
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
cols = {"0.95": BLUE, "0.9": VIOLET, "0.7": AQUA, "0.1": ORANGE, "0.001": RED}
for g, r in VI["b_gamma"].items():
    tr = r["init_trace"]
    axes[0].plot(range(1, len(tr) + 1), tr, "o-", ms=3.5, color=cols[g], lw=1.8,
                 label=f"γ = {g}  ({r['iterations']} sweeps)")
axes[0].set_xlabel("sweep")
axes[0].set_ylabel("V(start)")
axes[0].set_title("(b) Value of the start cell while VI runs")
axes[0].legend()
for key, col, lab in (("b_gamma1", BLUE, "γ = 1, goal reachable"), ("b_gamma1_boxed", ORANGE, "γ = 1, start walled in"),
                      ("b_gamma1_nogoal", VIOLET, "γ = 1, no terminal cells")):
    tr = VI[key]["init_trace"]
    axes[1].plot(range(1, len(tr) + 1), tr, color=col, lw=2, ls="-" if key != "b_gamma1_nogoal" else (0, (4, 3)),
                 label=f"{lab}  ({VI[key]['iterations']} sweeps)")
axes[1].set_xlabel("sweep")
axes[1].set_ylabel("V(start)")
axes[1].set_title("(b)(ii) γ = 1")
axes[1].legend(loc="lower left")
fig.tight_layout(w_pad=3)
save(fig, "f_vi_gamma.png")

# (c) and (d)
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
ds = list(VI["c_delta"].keys())
its = [VI["c_delta"][d]["iterations"] for d in ds]
axes[0].plot([float(d) for d in ds], its, "o-", color=BLUE, lw=2)
for d, it in zip(ds, its):
    axes[0].annotate(f"{it}", (float(d), it), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
axes[0].set_xscale("log")
axes[0].invert_xaxis()
axes[0].set_xlabel("δ (stopping threshold, log scale)")
axes[0].set_ylabel("sweeps until max change ≤ δ")
axes[0].set_title("(c) Sweeps needed against δ (γ = 0.95)")
tr = np.array(VI["d_boxed"]["init_trace"])
k = np.arange(1, len(tr) + 1)
axes[1].plot(k, tr, color=BLUE, lw=2.2, label="value iteration, V_k(start)")
axes[1].plot(k, -2 * (1 - 0.95 ** k), color=ORANGE, lw=1.4, ls="--", label="closed form −2(1 − 0.95ᵏ)")
axes[1].axhline(-2, color=INK, lw=0.8, ls=":")
axes[1].set_xlabel("sweep k")
axes[1].set_ylabel("V(start)")
axes[1].set_title(f"(d) Walled-in start: {VI['d_boxed']['iterations']} sweeps to converge")
axes[1].legend(loc="upper right")
fig.tight_layout(w_pad=3)
save(fig, "f_vi_delta_boxed.png")

# (e) grid size
E = VI["e_size"]
S = np.array([e["n_states"] for e in E], dtype=float)
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
axes[0].plot(S, [e["seconds"] for e in E], "o-", color=BLUE, lw=2, label="total (what the demo prints)")
axes[0].plot(S, [e["seconds_matrix"] for e in E], "s--", color=ORANGE, lw=1.6, label="sampling the transition model")
axes[0].plot(S, [e["seconds_backups"] for e in E], "^-", color=AQUA, lw=1.6, label="Bellman sweeps")
for e in E:
    axes[0].annotate(f"{e['n']}×{e['n']}", (e["n_states"], e["seconds"]), textcoords="offset points",
                     xytext=(-6, 8), ha="right", fontsize=8.5, color=MUTED)
axes[0].set_xscale("log")
axes[0].set_yscale("log")
axes[0].set_xticks(S)
axes[0].set_xticklabels([str(int(v)) for v in S])
axes[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axes[0].set_xlabel("number of states |S| (log)")
axes[0].set_ylabel("seconds (log)")
axes[0].set_title("(e) Running time against grid size")
axes[0].legend(loc="upper left")
per = np.array([e["seconds_backups"] / e["iterations"] for e in E]) * 1000
axes[1].plot(S, per, "o-", color=AQUA, lw=2, label="ms per sweep (measured)")
c = per[-1] / S[-1]
axes[1].plot(S, c * S, ls="--", color=MUTED, lw=1.2, label="∝ |S|")
ax2 = axes[1].twinx()
ax2.plot(S, [e["iterations"] for e in E], "s-", color=VIOLET, lw=1.6, label="sweeps to converge")
ax2.set_ylabel("sweeps", color=VIOLET)
ax2.grid(False)
ax2.spines["right"].set_visible(True)
axes[1].set_xlabel("number of states |S|")
axes[1].set_ylabel("milliseconds per sweep", color=AQUA)
axes[1].set_title("(e) Cost of one sweep, and number of sweeps")
h1, l1 = axes[1].get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
axes[1].legend(h1 + h2, l1 + l2, loc="upper left")
fig.tight_layout(w_pad=3)
save(fig, "f_vi_size.png")

slope = np.polyfit(np.log(S), np.log([e["seconds"] for e in E]), 1)[0]
slope_b = np.polyfit(np.log(S), np.log(per), 1)[0]
print(f"log-log slope of total time {slope:.2f}, of time per sweep {slope_b:.2f}")
print("done")
