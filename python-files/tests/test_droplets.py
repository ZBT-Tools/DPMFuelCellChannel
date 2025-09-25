# test_droplets.py

import unittest
import numpy as np
from unittest.mock import patch
from Droplet import Droplets  # adjust to actual module path



# For this test, we'll define dummy imports inline
from dataclasses import dataclass, field

# Dummy calc_flow_rate_from_velocity to patch
def dummy_calc_flow_rate_from_velocity(velocity_water, pores):
    # Return total flow and per-pore flow as fixed values
    return (None, 0.123)

# Dummy Pores class
@dataclass
class DummyPores:
    number_pores: int
    xcoord: np.ndarray
    ycoord: np.ndarray
    zcoord: np.ndarray





class TestDroplets(unittest.TestCase):
    def setUp(self):
        # Create a dummy Pores instance
        n = 5
        self.pores = DummyPores(
            number_pores=n,
            xcoord=np.linspace(0, 1, n),
            ycoord=np.linspace(1, 2, n),
            zcoord=np.linspace(2, 3, n)
        )

    @patch('droplets_module.calc_flow_rate_from_velocity', side_effect=dummy_calc_flow_rate_from_velocity)
    def test_create_new_droplets_initial_values(self, mock_calc):
        """
        Test that create_new_droplets initializes all arrays with correct shapes
        and default values.
        """
        radius = 0.05
        initial_h = 1e-6
        initial_T = 350.0

        drops = Droplets.create_new_droplets(
            pores=self.pores,
            radius=radius,
            initial_height=initial_h,
            initial_temperature=initial_T
        )

        # All arrays should have length equal to number_pores
        n = self.pores.number_pores
        for attr in (
            'volume', 'flow_rate', 'xcoord', 'ycoord', 'zcoord',
            'state', 'radius', 'contact_radius', 'radius_pore',
            'height', 'medial_axis', 'characteristic_length', 'length',
            'area_surface', 'area_cross_section', 'length_adhesion_contact_line',
            'area_GDL', 'area_solid_liquid_coverage', 'volume_evaporation',
            'velocity_droplets', 'velocity_air', 'velocity_air_channel_section',
            'force_drag', 'force_adhesion', 'angle_apparent_contact',
            'height_limit_slug', 'temperature_droplet'
        ):
            arr = getattr(drops, attr)
            self.assertIsInstance(arr, np.ndarray, f"{attr} is not ndarray")
            self.assertEqual(arr.shape, (n,), f"{attr} has incorrect shape")

        # Check specific default values
        self.assertTrue(np.all(drops.volume == 0.0))
        self.assertTrue(np.all(drops.flow_rate == 0.123))
        self.assertTrue(np.all(drops.height == initial_h))
        self.assertTrue(np.all(drops.temperature_droplet == initial_T))
        self.assertTrue(np.all(drops.length_adhesion_contact_line == 2 * radius))

    def test_merge_large_array(self):
        """
        Test that merge_large_array stacks all attributes horizontally.
        """
        # Prepare a Droplets instance with small arrays
        n = 3
        size = (n,)
        arrays = [np.full(size, i) for i in range(1, 28)]  # 27 attributes
        drops = Droplets(*arrays)

        merged = drops.merge_large_array()
        # merged should have shape (n, 27)
        self.assertEqual(merged.shape, (n, 27))
        # Check first column equals first attribute
        self.assertTrue(np.all(merged[:, 0] == 1))
        # Last column equals last attribute
        self.assertTrue(np.all(merged[:, -1] == 27))

    def test_select_droplets_filters_correctly(self):
        """
        Test that select_droplets applies mask to all attributes in place.
        """
        n = 4
        arrays = [np.arange(n) for _ in range(27)]
        drops = Droplets(*arrays)

        # Keep only indices 1 and 3
        mask = np.array([False, True, False, True])
        drops.select_droplets(mask)

        # Each attribute should now have length 2 and values [1, 3]
        for arr in drops._list_attributes:
            self.assertEqual(arr.shape, (2,))
            np.testing.assert_array_equal(arr, np.array([1, 3]))

    def test_select_droplets_invalid_mask_raises(self):
        """
        Passing a mask of incorrect length should raise an IndexError.
        """
        n = 4
        arrays = [np.arange(n) for _ in range(27)]
        drops = Droplets(*arrays)

        bad_mask = np.array([True, False])  # wrong length
        with self.assertRaises(Exception):
            drops.select_droplets(bad_mask)


if __name__ == '__main__':
    unittest.main()
