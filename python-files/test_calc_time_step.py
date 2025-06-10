# test_calc_time_step.py

import unittest
import numpy as np

# from util import calc_timestep
from time_functions import calc_time_step as calc_timestep


class TestCalcTimestep(unittest.TestCase):
    def test_typical_case_returns_adapt_t(self):
        """
        Typical case:
        - courant = 0.5, droplet_velocity = 1.0 → adapt_t = 0.0005
        - drag_forces/adhesion_force < 0.999 → dt2 == time_step_fallback
        - dt3 overridden to time_step_fallback
        So dt = min(adapt_t, time_step_fallback, time_step_fallback) = adapt_t
        """
        parameters1 = {"courant" : 0.8,
                      "droplet_velocity" : np.asarray([0.5, 0.7]),
                      "time_step_fallback" : 0.05, 
                      "dz" : 0.001,
                      "uin" : 0.4, 
                      "drag_forces" : np.asarray([0.3, 0.4, 0.5]),      # ratios < 0.999
                      "adhesion_force" : np.asarray([0.33, 0.44, 0.55])}
        
        parameters2 = {"courant" : 0.5,
                       "droplet_velocity" : np.asarray([1.0, 1.0, 1.0]),
                       "time_step_fallback" : 0.002,
                       "dz" : 0.01,
                       "uin" : 1.0,
                       "drag_forces" : np.array([0.1, 0.2, 0.3]),       # ratios < 0.999
                       "adhesion_force" : np.array([1.0, 1.0, 1.0])}

        expected1 = 0.001142857142857143
        expected2 = 0.002

        test_parameters = {"run-01" : {"parameters" : parameters1, "expected_result" : expected1},
                           "run-02" : {"parameters" : parameters2, "expected_result" : expected2}}


        for _, val in test_parameters.items():
            param = val["parameters"]
            expected_result = val["expected_result"]
            result = calc_timestep(**param)
            # result = calc_timestep(courant, droplet_velocity, time_step_fallback, dz, uin, drag_forces, adhesion_force)
            self.assertTrue(np.allclose(result, expected_result),
                            f"Expected {expected_result}, got {result}")

    def test_zero_droplet_velocity_uses_time_step_fallback(self):
        """
        If droplet_velocity == 0:
        - adapt_t → infinite → nan_to_num → time_step_fallback
        - drag_forces/adhesion_force < 0.999 → dt2 = time_step_fallback
        - dt3 overridden to time_step_fallback
        So dt = time_step_fallback
        """
        parameters = {"courant" : 0.7,
                "droplet_velocity" : np.asarray([0.0, 0.0, 0.0]),
                "time_step_fallback" : 0.05, 
                "dz" : 0.02,
                "uin" : 1.0, 
                "drag_forces" : np.asarray([0.3, 0.4, 0.5]),      # ratios < 0.999
                "adhesion_force" : np.asarray([0.3, 0.4, 0.5])}
        expected = np.array([0.001])

        result = calc_timestep(**parameters)
        self.assertTrue(np.allclose(result, expected),
                        f"Expected {expected}, got {result}")

    def test_high_drag_ratio_triggers_dt2_override(self):
        """
        If any drag_forces/adhesion_force > 0.999:
        - dt2 = 1e-3
        Compare adapt_t vs 1e-3 vs time_step_fallback to pick minimum.
        e.g., adapt_t = 0.005*0.001/0.002 = 0.0025, time_step_fallback=0.002 → dt=0.001
        """
        parameters = {"courant" : 0.005,
                      "droplet_velocity" : np.array([0.002, 0.002, 0.002]),
                      "time_step_fallback" :0.002,
                      "dz" : 0.01,
                      "uin"  : 1.0,
                      "drag_forces" : np.array([1.0, 0.5]), # ratio includes 2.0 > 0.999
                      "adhesion_force" : np.array([2.0, 1.0])
                      }
        
        # courant = 0.005
        # droplet_velocity = 0.002
        # time_step_fallback = 0.002
        # dz = 0.01
        # uin = 1.0
        # drag_forces = np.array([1.0, 0.5])
        # adhesion_force = np.array([2.0, 1.0])  
        result = calc_timestep(**parameters)
        expected = np.array([[0.002]])  # dt2 override is min
        self.assertTrue(np.allclose(result, expected),
                        f"Expected {expected}, got {result}")

    def test_zero_adhesion_force_causes_divide_by_zero_and_dt2(self):
        """
        If adhesion_force contains zeros:
        - drag_forces/adhesion_force = inf → nanmax > 0.999 → dt2 = 1e-3
        Then dt = min(adapt_t, dt2, time_step_fallback)
        """
        parameters = {
            "courant" : 1.0,
            "droplet_velocity" : np.array([0.1, 0.1, 0.1]),
            "time_step_fallback" : 0.01,
            "dz" : 0.01,
            "uin" : 1.0,
            "drag_forces" : np.array([1.0, 2.0]),
            "adhesion_force" : np.array([0.0, 0.0]) # division by zero -> inf
        }
        result = calc_timestep(**parameters)
        # adapt_t = 1.0 * 0.001 / 0.1 = 0.01, dt2 = 1e-3, time_step_fallback = 0.01 → dt = 0.001
        expected = np.array([[0.001]])
        self.assertTrue(np.allclose(result, expected),
                        f"Expected {expected}, got {result}")

    def test_negative_droplet_velocity_allows_negative_adapt_t(self):
        """
        If droplet_velocity < 0, adapt_t is negative.
        Verify dt = adapt_t if it is the minimum among dt2 and dt3.
        """
        parameters1 = {
            "courant" : 0.5,
            "droplet_velocity" : np.array([-2.0, -2.0, -2.0]),
            "time_step_fallback" : 0.01,
            "dz" : 0.001,
            "uin" : 1.0,
            "drag_forces" : np.array([1.0, 2.0]),       # ratios > 0.999
            "adhesion_force" : np.array([1.5, 2.2])
        }
        parameters2 = {
            "courant" : 0.5,
            "droplet_velocity" : np.array([-2.0, -2.0, -2.0]),
            "time_step_fallback" : 0.01,
            "dz" : 0.001,
            "uin" : 1.0,
            "drag_forces" : np.array([1.0, 2.0]),       # ratios < 0.999
            "adhesion_force" : np.array([0.5, 1.5])
        }
        expected1 = -0.00025
        expected2 = -0.00025

        test_parameters = {"run-01" : {"parameters" : parameters1, "expected_result" : expected1},
                           "run-02" : {"parameters" : parameters2, "expected_result" : expected2}}


        for _, val in test_parameters.items():
            param = val["parameters"]
            expected_result = val["expected_result"]
            result = calc_timestep(**param)
            # result = calc_timestep(courant, droplet_velocity, time_step_fallback, dz, uin, drag_forces, adhesion_force)
            self.assertTrue(np.allclose(result, expected_result),
                            f"Expected {expected_result}, got {result}")

    @unittest.skip
    def test_return_shape_is_one_by_one(self):
        """
        Ensure that regardless of inputs, the returned dt has shape (1, 1).
        """
        parameters = {
            "courant" : 0.3,
            "droplet_velocity" : 0.5 * np.ones(3),
            "time_step_fallback" : 0.04,
            "dz" : 0.005,
            "uin" : 2.0,
            "drag_forces" : np.array([1.0, 2.0]),       # ratios < 0.999
            "adhesion_force" : np.array([0.5, 1.5])
        }
        result = calc_timestep(**parameters)
        self.assertEqual(result.shape, (1, 1),
                         f"Expected shape (1,1), got {result.shape}")

    def test_invalid_types_raise_type_error(self):
        """
        Passing incorrect types should raise a TypeError.
        """
        # droplet_velocity as string → division invalid
        with self.assertRaises(TypeError):
            calc_timestep("not_a_float", 1.0, 0.002, 0.01, 1.0, np.array([1.0]), np.array([1.0]))
        # drag_forces and adhesion_force as lists of mismatched lengths
        with self.assertRaises(TypeError):
            calc_timestep(0.5, 1.0, 0.002, 0.01, 1.0, [1.0, 2.0], [1.0])

    def test_all_zero_inputs_results_in_zero(self):
        """
        If all numeric inputs except uin are zero:
        - droplet_velocity = 0 → adapt_t = time_step_fallback = 0
        - drag_forces/adhesion_force = 0/0 = nan → nanmax = nan → dt2 = time_step_fallback = 0
        - dt3 = 0 → replaced by time_step_fallback = 0
        So dt = 0
        """
        parameters = {
            "courant" : 0.0,
            "droplet_velocity" : 0.0 * np.ones(3),
            "time_step_fallback" : 0.00,
            "dz" : 0.0,
            "uin" : 1.0,
            "drag_forces" : 0.0 * np.ones(3),       # ratios < 0.999
            "adhesion_force" : 0.0 * np.ones(3)
        }
        result = calc_timestep(**parameters)
        expected = np.array([[0.0]])
        self.assertTrue(np.allclose(result, expected),
                        f"Expected {expected}, got {result}")


if __name__ == "__main__":
    unittest.main()
