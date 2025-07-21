import unittest
import numpy as np
from pores import Pores

# Define a dummy Channel class for testing purposes
class DummyChannel:
    def __init__(self, xmax, width, length):
        self.xmax = xmax
        self.width = width
        self.length = length

class TestPores(unittest.TestCase):
    # Test that pore_area is computed correctly in __post_init__
    def test_pore_area_computation(self):
        """Verify pore_area equals π * radius_max^2 with default radius_max"""
        pores = Pores(number_pores=5)
        expected = np.pi * (pores.radius_max ** 2)
        self.assertAlmostEqual(pores.pore_area, expected,
            msg="pore_area should be π * radius_max^2")

    # Test create_evenly_spaces_pores for typical inputs
    def test_create_evenly_spaces_pores_typical(self):
        """Ensure evenly spaced coordinates for a standard channel"""
        pores = Pores(number_pores=4)
        channel = DummyChannel(xmax=2.0, width=1.0, length=0.5)
        pores.create_evenly_spaces_pores(channel)

        # xcoord starts at radius_max and ends at xmax - radius_max
        self.assertEqual(len(pores.xcoord), 4)
        self.assertAlmostEqual(pores.xcoord[0], pores.radius_max)
        self.assertAlmostEqual(pores.xcoord[-1], channel.xmax - pores.radius_max)

        # ycoord should be all zeros
        np.testing.assert_array_equal(pores.ycoord, np.zeros(4))

        # zcoord should be monotonically non-decreasing
        self.assertEqual(len(pores.zcoord), 4)
        diffs = np.diff(pores.zcoord)
        self.assertTrue(np.all(diffs >= 0),
            msg="zcoord should be non-decreasing")

    # Test create_randomly_spaced_pores with a seeded RNG for reproducibility
    def test_create_randomly_spaced_pores_seeded(self):
        """Seed numpy RNG and verify random xcoord values and correct length"""
        np.random.seed(0)
        pores = Pores(number_pores=3)
        channel = DummyChannel(xmax=0.0, width=10.0, length=2.0)
        pores.create_randomly_spaced_pores(channel)

        # Using the same seed, generate expected values
        rng = np.random.RandomState(0)
        expected_x = rng.rand(3) * channel.width
        np.testing.assert_allclose(pores.xcoord, expected_x,
            err_msg="Random xcoord does not match expected seeded values")

        # ycoord and zcoord shapes
        self.assertEqual(pores.ycoord.shape, (3,))
        self.assertEqual(pores.zcoord.shape, (3,))

    # Edge case: negative number_pores should raise ValueError
    def test_negative_number_pores_even(self):
        """Creating pores with negative count should error in linspace"""
        pores = Pores(number_pores=-1)
        channel = DummyChannel(xmax=1.0, width=1.0, length=1.0)
        with self.assertRaises(ValueError):
            pores.create_evenly_spaces_pores(channel)



    # Edge case: non-integer number_pores type raises TypeError
    def test_invalid_number_pores_type(self):
        """Passing a non-integer number_pores should error in linspace"""
        pores = Pores(number_pores="three")
        channel = DummyChannel(xmax=1.0, width=1.0, length=1.0)
        with self.assertRaises(TypeError):
            pores.create_evenly_spaces_pores(channel)

if __name__ == '__main__':
    unittest.main()
