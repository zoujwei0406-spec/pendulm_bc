"""Check the perturbation protocol independently of BLIP and graphical rendering."""

import unittest

import gymnasium as gym
import numpy as np

from eval_phase4 import MAX_STEPS, POLICIES, SCENARIOS, Scenario, impulse, reset, run_episode, summarize
from lqr_expert import LQRExpert
from mujoco_vla_test import ENV_ID, get_state


class Phase4Protocol(unittest.TestCase):
    def setUp(self):
        self.env = gym.make(ENV_ID, max_episode_steps=MAX_STEPS)
        self.addCleanup(self.env.close)

    def test_paired_initial_conditions(self):
        for seed in (3000, 3001):
            original = reset(self.env, Scenario("standard"), seed)
            changed = reset(self.env, Scenario("angle", .12), seed)
            np.testing.assert_array_equal(original[[0, 2, 3]], changed[[0, 2, 3]])
            self.assertEqual(changed[1], .12 if seed == 3000 else -.12)
        for scenario in (s for s in SCENARIOS if s.kind == "angle"):
            self.assertEqual(sum(seed % 2 for seed in scenario.seeds), 5)
        self.assertEqual(len(POLICIES) * sum(len(s.seeds) for s in SCENARIOS if s.kind != "standard"), 350)

    def test_impulse_does_not_change_other_state_or_advance_time(self):
        before = reset(self.env, Scenario("standard"), 1000)
        original_time = self.env.unwrapped.data.time
        old, new = impulse(self.env, .6)
        after = get_state(self.env, dtype=np.float64)
        np.testing.assert_array_equal(before[:3], after[:3])
        self.assertAlmostEqual(new-old,.6)
        self.assertEqual(self.env.unwrapped.data.time, original_time)

    def test_impact_order_and_recovery(self):
        controller = LQRExpert.from_env(self.env)
        def predict(state, image):
            return controller.action(state)

        baseline, trace = run_episode(self.env,"expert",Scenario("standard"),1000,predict,[0],None)
        shocked, shock_trace = run_episode(self.env,"expert",Scenario("shock",.6),1000,predict,[0],None)
        self.assertEqual(trace[:51], shock_trace[:51])
        self.assertNotEqual(trace[51], shock_trace[51])
        self.assertAlmostEqual(shocked["dtheta_before_shock"], trace[50]["dtheta"])
        self.assertAlmostEqual(shocked["dtheta_after_shock"]-shocked["dtheta_before_shock"], .6)
        self.assertTrue(baseline["limit_reached"] and shocked["limit_reached"])
        self.assertGreater(shocked["recovery_seconds"],0)
        self.assertEqual(summarize([baseline])["median_recovery_seconds"],None)


if __name__ == "__main__":
    unittest.main()
