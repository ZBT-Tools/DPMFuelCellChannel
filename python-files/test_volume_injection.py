# test_inject_volume.py

import unittest
import numpy as np

# Adjust import to match module where inject_volume is defined
from volume_injection import inject_volume


class TestInjectVolume(unittest.TestCase):
    def setUp(self):
        # Common initial arrays for tests
        self.volumes = np.array([1.0, 0.5, 0.0, -0.2])
        self.evap = np.array([0.1, 0.5, 0.0, 0.1])
        self.flow = np.array([0.2, 0.0, 0.1, 0.0])
        self.time_step = 2.0

    def test_typical_injection(self):
        """Typical case: new volumes = old + time_step*(flow - evap), mask positives."""
        new_vol, mask = inject_volume(
            volume_droplets=self.volumes.copy(),
            volume_evaporation=self.evap,
            water_flow_rate=self.flow,
            time_step=self.time_step,
        )
        expected = self.volumes + self.time_step * (self.flow - self.evap)
        expected_mask = expected > 0

        # Verify numerical results and boolean mask
        np.testing.assert_allclose(new_vol, expected,
                                   err_msg=f"Expected volumes {expected}, got {new_vol}")
        np.testing.assert_array_equal(mask, expected_mask,
                                      err_msg=f"Expected mask {expected_mask}, got {mask}")

    def test_zero_timestep_no_change(self):
        """If time_step is zero, volumes remain unchanged and mask reflects original volumes."""
        new_vol, mask = inject_volume(
            volume_droplets=self.volumes.copy(),
            volume_evaporation=self.evap,
            water_flow_rate=self.flow,
            time_step=0.0,
        )
        np.testing.assert_allclose(new_vol, self.volumes,
                                   err_msg="Volumes should not change when time_step is zero")
        np.testing.assert_array_equal(mask, self.volumes > 0,
                                      err_msg="Mask should reflect original positive volumes")

    def test_negative_resulting_volumes(self):
        """When evaporation exceeds flow, volumes can become negative and mask should be False."""
        # Set up flow < evaporation to force negative increment
        flow = np.array([0.0, 0.1, 0.0, 0.0])
        evap = np.array([1.0, 1.0, 1.0, 1.0])
        vol = np.array([0.5, 0.5, 0.5, 0.5])
        time_step = 1.0

        new_vol, mask = inject_volume(
            volume_droplets=vol.copy(),
            volume_evaporation=evap,
            water_flow_rate=flow,
            time_step=time_step,
        )
        expected = vol + time_step * (flow - evap)
        expected_mask = expected > 0

        np.testing.assert_allclose(new_vol, expected,
                                   err_msg="Volumes did not decrease correctly when evap > flow")
        np.testing.assert_array_equal(mask, expected_mask,
                                      err_msg="Mask incorrect for negative volumes")

    def test_mismatched_shape_raises_value_error(self):
        """Passing arrays of differing shapes should raise a ValueError."""
        with self.assertRaises(ValueError):
            inject_volume(
                volume_droplets=np.ones(3),
                volume_evaporation=np.ones(4),
                water_flow_rate=np.ones(3),
                time_step=1.0,
            )

    def test_invalid_types_raise_type_error(self):
        """Non-numeric inputs (e.g., strings) should raise a TypeError."""
        with self.assertRaises(TypeError):
            inject_volume(
                volume_droplets=["a", "b", "c"],
                volume_evaporation=self.evap,
                water_flow_rate=self.flow,
                time_step=self.time_step,
            )
        with self.assertRaises(TypeError):
            inject_volume(
                volume_droplets=self.volumes,
                volume_evaporation=self.evap,
                water_flow_rate="invalid",
                time_step=self.time_step,
            )
        with self.assertRaises(TypeError):
            inject_volume(
                volume_droplets=self.volumes,
                volume_evaporation=self.evap,
                water_flow_rate=self.flow,
                time_step="time_step",
            )


if __name__ == "__main__":
    unittest.main()
