"""
SYDE 572 - Assignment 5, Problem 1
Value iteration experiments on simple_rl GridWorlds.

Every MDP is built exactly as value_iteration_update_viz_example.py builds it
(same GridWorldMDP arguments, step cost 0.1, lava cost 1.0), and solved with the
library's ValueIteration.run_vi_histories(), the call the demo makes.  This
script only records what the demo prints or draws (iterations, time, values,
policy) so the results can be tabulated and plotted.

    python3 vi_experiments.py      # writes vi_results.json
"""
import json
import os
import random
import statistics
import time

import numpy as np

from simple_rl.planning.ValueIterationClass import ValueIteration
from simple_rl.tasks import GridWorldMDP

HERE = os.path.dirname(os.path.abspath(__file__))
ARROW = {"up": "↑", "down": "↓", "left": "←", "right": "→", "": "·"}


def generate_MDP(width, height, init_loc, goal_locs, lava_locs, gamma, walls, slip_prob):
    """Same as generate_MDP() in value_iteration_update_viz_example.py."""
    return GridWorldMDP(width=width, height=height, init_loc=init_loc, goal_locs=goal_locs,
                        lava_locs=lava_locs, gamma=gamma, walls=walls, slip_prob=slip_prob,
                        lava_cost=1.0, step_cost=0.1)


def solve(mdp, delta=0.0001, max_iter=500, seed=572):
    """Run VI as the demo does; return iterations, wall time and the final value/policy grids."""
    random.seed(seed)
    np.random.seed(seed)
    st = time.time()
    vi = ValueIteration(mdp, max_iterations=max_iter, delta=delta)
    t0 = time.time()
    vi._compute_matrix_from_trans_func()          # the sampling step the demo's timer also includes
    t1 = time.time()
    num_hist, v_init, q_hist, v_hist = vi.run_vi_histories()
    end = time.time()
    W, H = mdp.width, mdp.height
    values, policy = {}, {}
    for s in vi.get_states():
        key = f"{s.x},{s.y}"
        if (s.x, s.y) in mdp.goal_locs or (s.x, s.y) in mdp.lava_locs:
            continue
        values[key] = v_hist[-1][s]
        policy[key] = q_hist[-1][s]
    init = mdp.get_init_state()
    trace = [h[init] for h in v_hist]
    return {"iterations": num_hist, "seconds": end - st, "seconds_matrix": t1 - t0,
            "seconds_backups": end - t1, "n_states": len(vi.get_states()),
            "values": values, "policy": policy, "v_init": v_init, "init_trace": trace,
            "W": W, "H": H, "walls": [list(w) for w in mdp.walls],
            "goals": [list(g) for g in mdp.goal_locs], "lava": [list(l) for l in mdp.lava_locs]}


def grid_text(res):
    """Policy as text, top row first (y = H at the top, as in the visualizer)."""
    rows = []
    for y in range(res["H"], 0, -1):
        row = []
        for x in range(1, res["W"] + 1):
            k = f"{x},{y}"
            if [x, y] in res["walls"]:
                row.append("█")
            elif [x, y] in res["goals"]:
                row.append("G")
            elif [x, y] in res["lava"]:
                row.append("L")
            else:
                row.append(ARROW[res["policy"].get(k, "")])
        rows.append(" ".join(row))
    return "\n".join(rows)


# The gridworld of parts (a) to (c): 4 x 4, goal top-right, lava below it,
# agent bottom-left, wall above the agent.
BASE = dict(width=4, height=4, init_loc=(1, 1), goal_locs=[(4, 4)], lava_locs=[(4, 3)],
            walls=[(1, 2)], slip_prob=0.05)

if __name__ == "__main__":
    R = {}

    # (b) discount factor, delta fixed at the default 1e-4
    R["b_gamma"] = {}
    for g in (0.95, 0.9, 0.7, 0.1, 0.001):
        res = solve(generate_MDP(gamma=g, **BASE), delta=0.0001)
        res["policy_text"] = grid_text(res)
        R["b_gamma"][str(g)] = res
        print(f"gamma={g}: {res['iterations']} iterations, V(start)={res['v_init']:.4f}\n{res['policy_text']}\n")

    # (b)(ii) gamma = 1, and two gridworlds where gamma = 1 cannot converge
    R["b_gamma1"] = solve(generate_MDP(gamma=1.0, **BASE), delta=0.0001)
    R["b_gamma1"]["policy_text"] = grid_text(R["b_gamma1"])
    boxed = dict(BASE, walls=[(1, 2), (2, 1), (2, 2)])
    R["b_gamma1_boxed"] = solve(generate_MDP(gamma=1.0, **boxed), delta=0.0001)
    nogoal = dict(BASE, goal_locs=[], lava_locs=[])
    R["b_gamma1_nogoal"] = solve(generate_MDP(gamma=1.0, **nogoal), delta=0.0001)
    for k in ("b_gamma1", "b_gamma1_boxed", "b_gamma1_nogoal"):
        print(k, R[k]["iterations"], "iterations, V(start) =", round(R[k]["v_init"], 4))

    # (c) delta, gamma fixed at the default 0.95
    R["c_delta"] = {}
    for d in (1, 0.1, 0.01, 0.001, 0.0001):
        res = solve(generate_MDP(gamma=0.95, **BASE), delta=d)
        res["policy_text"] = grid_text(res)
        R["c_delta"][str(d)] = res
        print(f"delta={d}: {res['iterations']} iterations, V(start)={res['v_init']:.5f}")

    # (d) agent boxed in by three walls, goal top-right, no lava, all else default
    d_mdp = generate_MDP(width=4, height=4, init_loc=(1, 1), goal_locs=[(4, 4)], lava_locs=[],
                         walls=[(1, 2), (2, 1), (2, 2)], gamma=0.95, slip_prob=0.05)
    R["d_boxed"] = solve(d_mdp, delta=0.0001)
    R["d_boxed"]["policy_text"] = grid_text(R["d_boxed"])
    print("boxed:", R["d_boxed"]["iterations"], "iterations, V(start) =", R["d_boxed"]["v_init"])

    # (e) grid size, everything else default (goal (3,3), lava (3,2), wall (2,2), gamma 0.95)
    R["e_size"] = []
    for n in (5, 10, 15, 20, 25):
        runs = []
        for rep in range(3):
            m = generate_MDP(width=n, height=n, init_loc=(1, 1), goal_locs=[(3, 3)], lava_locs=[(3, 2)],
                             walls=[(2, 2)], gamma=0.95, slip_prob=0.05)
            runs.append(solve(m, delta=0.0001, seed=572 + rep))
        R["e_size"].append({"n": n, "n_states": runs[0]["n_states"], "iterations": runs[0]["iterations"],
                            "seconds": statistics.median(r["seconds"] for r in runs),
                            "seconds_matrix": statistics.median(r["seconds_matrix"] for r in runs),
                            "seconds_backups": statistics.median(r["seconds_backups"] for r in runs),
                            "all_seconds": [r["seconds"] for r in runs]})
        e = R["e_size"][-1]
        print(f"{n}x{n}: |S|={e['n_states']} it={e['iterations']} total={e['seconds']:.3f}s "
              f"(matrix {e['seconds_matrix']:.3f}s, backups {e['seconds_backups']:.3f}s)")

    with open(os.path.join(HERE, "vi_results.json"), "w") as fh:
        json.dump(R, fh, indent=1, ensure_ascii=False)
    print("wrote vi_results.json")
