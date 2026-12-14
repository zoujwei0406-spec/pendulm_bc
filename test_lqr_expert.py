"""Fast, headless regressions for linearization and feedback."""

import unittest

import gymnasium as gym
import mujoco
import numpy as np

from lqr_expert import LQRExpert, state_vector
from mujoco_vla_test import ENV_ID
from validate_lqr import evaluate


class LQRExpertTests(unittest.TestCase):
    def setUp(self):
        self.env = gym.make(ENV_ID, max_episode_steps=500)
        self.addCleanup(self.env.close)
        self.env.reset(seed=1000)
        self.expert = LQRExpert.from_env(self.env)

    def test_build_does_not_change_live_state(self):
        sim = self.env.unwrapped
        before = state_vector(sim.data)
        integrator = sim.model.opt.integrator
        again = LQRExpert.from_env(self.env)
        np.testing.assert_array_equal(before, state_vector(sim.data))
        np.testing.assert_array_equal(self.expert.gain, again.gain)
        self.assertEqual(sim.model.opt.integrator, integrator)

    def test_control_step_jacobian(self):
        sim = self.env.unwrapped
        tiny_state = np.array([1e-4, -2e-4, 1.5e-4, 2.5e-4])
        tiny_u = 1.5e-4
        scratch = mujoco.MjData(sim.model)
        scratch.qpos[:] = tiny_state[:2]
        scratch.qvel[:] = tiny_state[2:]
        scratch.ctrl[:] = tiny_u
        mujoco.mj_step(sim.model, scratch, nstep=sim.frame_skip)
        predicted = self.expert.nominal_drift + self.expert.a @ tiny_state + self.expert.b[:, 0] * tiny_u
        np.testing.assert_allclose(state_vector(scratch), predicted, rtol=0, atol=1e-8)

    def test_stability_and_clipping(self):
        self.assertLess(self.expert.closed_loop_radius, 1)
        self.assertLess(self.expert.dare_residual_inf, 1e-8)
        np.testing.assert_array_equal(self.expert.action(self.expert.equilibrium), [0.0])
        np.testing.assert_array_equal(self.expert.action([10, 0, 0, 0]), self.env.action_space.high)
        np.testing.assert_array_equal(self.expert.action([-10, 0, 0, 0]), self.env.action_space.low)

    def test_closed_loop(self):
        report = evaluate(self.env, self.expert.action, (1000, 1049), max_steps=500)
        self.assertEqual(report["episodes_passed"], 2)
        self.assertEqual(report["min_return"], 500.0)


if __name__ == "__main__":
    unittest.main()
