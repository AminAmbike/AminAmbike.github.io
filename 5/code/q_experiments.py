"""
SYDE 572 - Assignment 5, Problem 2
Q-learning experiments with the simple_rl demo q_learning_viz_example.py.

1. Every setting in the handout is run through the demo itself in "agent" mode
   (-m agent: Q-learning vs a random agent, 5 instances x 60 episodes x 200 steps),
   via run_demo.py. The demo writes one CSV per agent (rows = instances,
   columns = per-episode reward); those CSVs are what the plots are drawn from.
2. Because 60 episodes is short, the same settings are also run for longer
   (300 episodes x 10 instances) with the library's run_agents_on_mdp(), to
   see where each setting is heading.

    python3 q_experiments.py        # writes q_results.json
"""
import csv
import json
import os
import random
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEMO = os.path.join(ROOT, "simple_rl_src", "examples", "q_learning_viz_example.py")
RUNS = os.path.join(ROOT, "runs")

DEFAULT_WALLS = [(2, 1), (3, 1), (4, 1), (10, 1), (6, 2), (7, 2), (8, 2), (9, 2), (10, 2), (1, 3), (2, 3), (4, 3),
                 (1, 4), (2, 4), (4, 4), (5, 4), (6, 4), (10, 4), (1, 5), (4, 5), (5, 5), (6, 5), (7, 5), (9, 5),
                 (10, 5), (1, 6), (4, 6), (5, 6), (6, 6), (7, 6), (8, 6), (9, 6), (10, 6), (1, 7), (7, 7), (8, 7),
                 (9, 7), (10, 7), (4, 8), (5, 8), (7, 8), (1, 9), (2, 9), (3, 9), (4, 9), (5, 9), (7, 9), (9, 9),
                 (10, 9), (1, 10), (2, 10), (3, 10), (9, 10), (10, 10)]
BOXED_WALLS = DEFAULT_WALLS + [(1, 2), (2, 2)]     # (2, 1) is already a wall

# name -> demo arguments (everything not listed stays at the demo default:
# alpha 0.2, epsilon 0.1, gamma 0.95, uniform exploration, no annealing)
CONFIGS = {
    "default": [],
    "eps_0.01": ["-ep", "0.01"], "eps_0.5": ["-ep", "0.5"], "eps_0.99": ["-ep", "0.99"],
    "eps_1": ["-ep", "1"], "eps_0": ["-ep", "0"],
    "alpha_0.01": ["-a", "0.01"], "alpha_0.5": ["-a", "0.5"], "alpha_0.99": ["-a", "0.99"],
    "softmax": ["-ex", "softmax"], "uniform": ["-ex", "uniform"],
    "anneal": ["-an"],
    "boxed": ["-W", repr(BOXED_WALLS)],
}


def read_csv(path):
    with open(path) as fh:
        return [[float(v) for v in row if v] for row in csv.reader(fh) if row]


def run_demo(name, args, seed=572):
    cwd = os.path.join(RUNS, "q_" + name)
    shutil.rmtree(cwd, ignore_errors=True)       # the library appends to existing CSVs
    os.makedirs(cwd, exist_ok=True)
    env = dict(os.environ, A5_SEED=str(seed))
    out = subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, "run_demo.py"), DEMO, "-", "-m", "agent"] + args,
                         cwd=cwd, env=env, capture_output=True, text=True)
    res_dir = os.path.join(cwd, "results", "gridworld_h-10_w-10")
    data = {}
    for f in os.listdir(res_dir):
        if f.endswith(".csv"):
            data[f[:-4]] = read_csv(os.path.join(res_dir, f))
    summary = [l.strip() for l in out.stdout.splitlines() if "conf_interv" in l]
    return data, summary


def long_run(name, kwargs, episodes=300, instances=10, seed=572):
    """Same agents and MDP as the demo, run for longer with the library's experiment runner."""
    import time
    time.clock = time.perf_counter
    os.environ.setdefault("MPLBACKEND", "Agg")
    from simple_rl.agents import QLearningAgent, RandomAgent
    from simple_rl.run_experiments import run_agents_on_mdp
    from simple_rl.tasks import GridWorldMDP
    random.seed(seed)
    np.random.seed(seed)
    walls = kwargs.pop("walls", DEFAULT_WALLS)
    mdp = GridWorldMDP(width=10, height=10, init_loc=(1, 1), goal_locs=[(10, 8)],
                       lava_locs=[(9, 1), (8, 5), (2, 5), (8, 3), (1, 8)], gamma=0.95, walls=walls,
                       slip_prob=0.05, lava_cost=1.0, step_cost=0.1)
    params = dict(epsilon=0.1, alpha=0.2, gamma=0.95, explore="uniform", anneal=False)
    params.update(kwargs)
    agents = [RandomAgent(actions=mdp.get_actions()), QLearningAgent(mdp.get_actions(), **params)]
    # The experiment runner calls reset() after every instance, which replaces the Q-table.
    # Keep a reference to the table being replaced so the last instance's Q-table can be inspected.
    q_agent, plain_reset = agents[1], agents[1].reset

    def keep_then_reset():
        q_agent.trained_q = q_agent.q_func
        q_agent.trained_alpha, q_agent.trained_epsilon = q_agent.alpha, q_agent.epsilon
        q_agent.trained_steps = q_agent.step_number
        plain_reset()
    q_agent.reset = keep_then_reset
    d = os.path.join(RUNS, "long_" + name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(d)
    try:
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            run_agents_on_mdp(agents, mdp, open_plot=False, episodes=episodes, steps=200, instances=instances,
                              success_reward=1)
    finally:
        os.chdir(cwd)
    res_dir = os.path.join(d, "results", "gridworld_h-10_w-10")
    out = {f[:-4]: read_csv(os.path.join(res_dir, f)) for f in os.listdir(res_dir) if f.endswith(".csv")}
    q = agents[1]
    q.q_func = q.trained_q              # the Q-table of the last instance, as it was after training
    init = mdp.get_init_state()
    out["diag"] = {"final_alpha": q.trained_alpha, "final_epsilon": q.trained_epsilon, "steps": q.trained_steps,
                   "q_start": {a: q.get_q_value(init, a) for a in q.actions},
                   "greedy": evaluate_greedy(q, mdp)}
    return out


def evaluate_greedy(agent, mdp, episodes=200, steps=200, seed=1):
    """Return of the greedy policy argmax_a Q(s, a) learned by the agent (no exploration, no learning)."""
    random.seed(seed)
    np.random.seed(seed)
    returns, reached = [], 0
    for _ in range(episodes):
        mdp.reset()
        state, total = mdp.get_init_state(), 0.0
        for _ in range(steps):
            reward, state = mdp.execute_agent_action(agent.get_max_q_action(state))
            total += reward
            if state.is_terminal():
                reached += (state.x, state.y) in mdp.goal_locs
                break
        returns.append(total)
    mdp.reset()
    return {"mean_return": float(np.mean(returns)), "goal_rate": reached / episodes}


LONG = {
    "default": {}, "eps_0.01": {"epsilon": 0.01}, "eps_0.5": {"epsilon": 0.5}, "eps_0.99": {"epsilon": 0.99},
    "eps_1": {"epsilon": 1.0}, "eps_0": {"epsilon": 0.0},
    "alpha_0.01": {"alpha": 0.01}, "alpha_0.5": {"alpha": 0.5}, "alpha_0.99": {"alpha": 0.99},
    "softmax": {"explore": "softmax"}, "anneal": {"anneal": True},
    "boxed": {"walls": BOXED_WALLS},
}

if __name__ == "__main__":
    R = {"demo": {}, "long": {}}
    for name, args in CONFIGS.items():
        data, summary = run_demo(name, args)
        R["demo"][name] = {"data": data, "printed": summary}
        q = np.array(data["Q-learning" if "Q-learning" in data else [k for k in data if k.startswith("Q")][0]])
        print(f"{name:12s} demo: {summary}")
    for name, kw in LONG.items():
        data = long_run(name, dict(kw))
        R["long"][name] = data
        qk = [k for k in data if k.startswith("Q")][0]
        q = np.array(data[qk])
        g = data["diag"]["greedy"]
        print(f"{name:12s} long: Q mean reward/episode first 20 = {q[:, :20].mean():.2f}, "
              f"last 50 = {q[:, -50:].mean():.2f}, cumulative = {q.sum(1).mean():.1f}, "
              f"greedy return {g['mean_return']:.2f} (goal {g['goal_rate']:.0%}), "
              f"final alpha {data['diag']['final_alpha']:.3f} eps {data['diag']['final_epsilon']:.3f}")
    with open(os.path.join(HERE, "q_results.json"), "w") as fh:
        json.dump(R, fh)
    print("wrote q_results.json")
