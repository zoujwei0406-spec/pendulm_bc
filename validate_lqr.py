"""Accept the LQR expert on seeds 1000–1049 at 200 and 500 control steps."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from lqr_expert import ACTION_COST, FD_EPS, STATE_COST, STATE_ORDER, LQRExpert, state_vector
from mujoco_vla_test import ENV_ID, legacy_action


def evaluate(env, policy, seeds, max_steps):
    episodes = []
    for seed in seeds:
        env.reset(seed=seed)
        state = state_vector(env.unwrapped.data)
        max_x, max_theta = abs(state[:2])
        max_u, total = 0.0, 0.0
        for step in range(1, max_steps + 1):
            action = np.asarray(policy(state), dtype=env.action_space.dtype)
            if not env.action_space.contains(action) or not np.isfinite(action).all():
                raise RuntimeError(f"invalid action at seed {seed}, step {step}: {action}")
            max_u = max(max_u, abs(float(action[0])))
            _, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            state = state_vector(env.unwrapped.data)
            if not np.isfinite(state).all():
                raise RuntimeError(f"nonfinite state at seed {seed}, step {step}")
            max_x, max_theta = np.maximum((max_x, max_theta), np.abs(state[:2]))
            if terminated or truncated:
                break
        episodes.append({"seed": seed, "steps": step, "return": total, "terminated": bool(terminated),
                         "truncated": bool(truncated), "passed": bool(step == max_steps and not terminated and truncated),
                         "max_abs_x": float(max_x), "max_abs_theta": float(max_theta), "max_abs_u": max_u})
    return {"max_steps": max_steps, "episodes_passed": sum(ep["passed"] for ep in episodes),
            "episodes_total": len(episodes), "mean_return": float(np.mean([ep["return"] for ep in episodes])),
            "min_return": min(ep["return"] for ep in episodes),
            **{key: max(ep[key] for ep in episodes) for key in ("max_abs_x", "max_abs_theta", "max_abs_u")},
            "episodes": episodes}


def diagnose_legacy(env, expert, seeds, steps):
    """Separate the effect of the old cart feedback signs from clipping."""
    variants = {
        "original": ([-0.2, 8.0, -0.1, 1.5], 1.0),
        "action_bounds_only": ([-0.2, 8.0, -0.1, 1.5], float(expert.high[0])),
        "cart_signs_only": ([0.2, 8.0, 0.1, 1.5], 1.0),
    }
    output = {}
    for name, (coefficients, limit) in variants.items():
        gains = np.asarray(coefficients).reshape(1, 4)

        def policy(state):
            return np.clip(gains @ state, -limit, limit)

        stats = evaluate(env, legacy_action if name == "original" else policy, seeds, steps)
        if name != "original":
            del stats["episodes"]
        stats.update(coefficients=coefficients, action_limit=limit, unsaturated_spectral_radius=float(
            np.max(np.abs(np.linalg.eigvals(expert.a + expert.b @ gains)))
        ))
        output[name] = stats
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/lqr_acceptance.json"))
    args = parser.parse_args()
    seeds = range(1000, 1050)
    report = {"env_id": ENV_ID, "gymnasium": gym.__version__, "mujoco": mujoco.__version__,
              "numpy": np.__version__, "seeds": list(seeds), "state_order": STATE_ORDER,
              "linearization": "central differences of one full RK4 control interval at nominal zero",
              "linearization_center": [0.0] * 4, "fd_epsilon": FD_EPS, "q_diagonal": STATE_COST, "r": ACTION_COST,
              "acceptance": {}}
    for steps in (200, 500):
        with gym.make(ENV_ID, max_episode_steps=steps) as env:
            expert = LQRExpert.from_env(env)
            sim = env.unwrapped
            report.update({"physics_dt": sim.model.opt.timestep, "frame_skip": sim.frame_skip, "control_dt": sim.dt,
                           "equilibrium": expert.equilibrium.tolist(), "zero_state_drift_per_step": expert.nominal_drift.tolist(),
                           "a": expert.a.tolist(), "b": expert.b.tolist(), "k": expert.gain[0].tolist(),
                           "dare_iterations": expert.dare_iterations, "dare_residual_inf": expert.dare_residual_inf,
                           "closed_loop_spectral_radius": expert.closed_loop_radius,
                           "action_low": expert.low.tolist(), "action_high": expert.high.tolist()})
            stats = evaluate(env, expert.action, seeds, steps)
            report["acceptance"][str(steps)] = stats
            print(json.dumps({key: value for key, value in stats.items() if key != "episodes"}), flush=True)
            if steps == 200:
                report["legacy_diagnostics_200"] = diagnose_legacy(env, expert, seeds, steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"K={report['k']}; report: {args.output}")
    return 0 if all(stats["episodes_passed"] == len(seeds) for stats in report["acceptance"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
