"""Discrete LQR for near-upright balancing in MuJoCo InvertedPendulum-v5."""

from dataclasses import dataclass

import mujoco
import numpy as np


STATE_ORDER = ("x", "theta", "dx", "dtheta")
STATE_COST = (1.0, 10.0, 0.1, 0.1)
ACTION_COST = 0.1
FD_EPS = 1e-6


def state_vector(data):
    return np.concatenate((data.qpos, data.qvel))


def find_upright_equilibrium(model, data):
    """Find the torque-free angle near nominal zero without editing the model."""
    def torque(theta):
        data.qpos[1] = theta
        mujoco.mj_forward(model, data)
        return float(data.qfrc_bias[1])

    theta = 0.0
    for _ in range(12):
        value = torque(theta)
        if abs(value) <= 1e-12:
            break
        slope = (torque(theta + FD_EPS) - torque(theta - FD_EPS)) / (2 * FD_EPS)
        if abs(slope) <= 1e-10:
            raise RuntimeError("near-upright gravity torque has no usable derivative")
        theta -= value / slope
    torque(theta)
    if abs(theta) > 0.05 or np.linalg.norm(data.qacc, ord=np.inf) > 1e-10:
        raise RuntimeError("could not locate a stationary near-upright state")
    return state_vector(data)


def linearize_control_step(env, center, *, eps=FD_EPS):
    """Central differences of the unchanged MuJoCo map over one env.step()."""
    sim = env.unwrapped
    model = sim.model
    data = mujoco.MjData(model)  # Scratch data; never perturb the live rollout.

    def advance(state, action):
        mujoco.mj_resetData(model, data)
        data.qpos[:] = state[:2]
        data.qvel[:] = state[2:]
        data.ctrl[:] = action
        # mjd_transitionFD does not support the bundled model's RK4 integrator.
        # Differentiate the actual transition, including its held-input substeps.
        mujoco.mj_step(model, data, nstep=sim.frame_skip)
        return state_vector(data)

    offsets = np.eye(4) * eps
    a = np.column_stack([(advance(center + dx, 0) - advance(center - dx, 0)) / (2 * eps) for dx in offsets])
    b = ((advance(center, eps) - advance(center, -eps)) / (2 * eps)).reshape(4, 1)
    return a, b, advance(center, 0) - center


def solve_dare(a, b, q, r, *, tolerance=1e-12, max_iterations=10_000):
    """Solve the infinite-horizon DARE by finite-horizon value iteration."""
    p = q.copy()
    for iteration in range(1, max_iterations + 1):
        rhs = b.T @ p @ a
        k = np.linalg.solve(r + b.T @ p @ b, rhs)
        updated = q + a.T @ p @ a - rhs.T @ k
        updated = (updated + updated.T) * 0.5
        if np.linalg.norm(updated - p, ord=np.inf) <= tolerance * (1 + np.linalg.norm(updated, ord=np.inf)):
            p = updated
            break
        p = updated
    else:
        raise RuntimeError("DARE iteration did not converge")

    rhs = b.T @ p @ a
    k = np.linalg.solve(r + b.T @ p @ b, rhs)
    residual = float(np.linalg.norm(q + a.T @ p @ a - rhs.T @ k - p, ord=np.inf))
    radius = float(np.max(np.abs(np.linalg.eigvals(a - b @ k))))
    if not np.isfinite(residual) or residual > 1e-8 or not radius < 1:
        raise RuntimeError(f"invalid LQR solution: DARE residual={residual}, spectral radius={radius}")
    return k, residual, radius, iteration


@dataclass(frozen=True)
class LQRExpert:
    gain: np.ndarray
    a: np.ndarray
    b: np.ndarray
    equilibrium: np.ndarray
    nominal_drift: np.ndarray
    low: np.ndarray
    high: np.ndarray
    action_dtype: np.dtype
    dare_residual_inf: float
    closed_loop_radius: float
    dare_iterations: int

    @classmethod
    def from_env(cls, env):
        model = env.unwrapped.model
        if (model.nq, model.nv, model.na, model.nu) != (2, 2, 0, 1):
            raise ValueError("expected the four-state, one-actuator inverted pendulum")
        equilibrium = find_upright_equilibrium(model, mujoco.MjData(model))
        a, b, drift = linearize_control_step(env, np.zeros(4))
        k, residual, radius, iterations = solve_dare(a, b, np.diag(STATE_COST), np.array([[ACTION_COST]]))
        space = env.action_space
        return cls(k, a, b, equilibrium, drift, space.low.copy(), space.high.copy(), space.dtype,
                   residual, radius, iterations)

    def action(self, state):
        error = np.asarray(state, dtype=np.float64) - self.equilibrium
        return np.clip(-self.gain @ error, self.low, self.high).astype(self.action_dtype)
