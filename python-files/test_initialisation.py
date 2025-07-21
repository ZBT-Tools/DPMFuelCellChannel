import unittest
import numpy as np
from initalisation import (
    calc_flow_rate,
    calc_velocity_water,
    calc_flow_rate_from_velocity,
    calc_initial_ahesion_force
)

# Mock classes for Channel and Pores
class MockChannel:
    def __init__(self, area_GDL):
        self.area_GDL = area_GDL

class MockPores:
    def __init__(self, number_pores, pore_area):
        self.number_pores = number_pores
        self.pore_area = pore_area

class TestFlowCalculations(unittest.TestCase):

    def test_calc_flow_rate_typical(self):
        """Test calc_flow_rate with typical inputs"""
        channel = MockChannel(area_GDL=1.0)
        pores = MockPores(number_pores=10, pore_area=1e-6)
        current_density = 1000  # A/m^2

        vol_total, vol_pore = calc_flow_rate(channel, current_density, pores)

        expected_mass_flow = 1000 * 1.0 * 0.018 / (2 * 96487)
        expected_vol_total = expected_mass_flow / 1000
        expected_vol_pore = expected_vol_total / 10

        self.assertAlmostEqual(vol_total, expected_vol_total, places=10)
        self.assertAlmostEqual(vol_pore, expected_vol_pore, places=10)

    def test_calc_flow_rate_zero_current(self):
        """Test calc_flow_rate with zero current"""
        channel = MockChannel(area_GDL=1.0)
        pores = MockPores(number_pores=5, pore_area=1e-6)
        vol_total, vol_pore = calc_flow_rate(channel, 0, pores)
        self.assertEqual(vol_total, 0.0)
        self.assertEqual(vol_pore, 0.0)

    def test_calc_velocity_water_typical(self):
        """Test calc_velocity_water with typical input"""
        pores = MockPores(number_pores=5, pore_area=1e-6)
        velocity = calc_velocity_water(5e-6, pores)
        self.assertAlmostEqual(velocity, 5.0)

    def test_calc_flow_rate_from_velocity_typical(self):
        """Test calc_flow_rate_from_velocity with typical values"""
        pores = MockPores(number_pores=20, pore_area=1e-6)
        volume_total, volume_pore = calc_flow_rate_from_velocity(2.0, pores)
        self.assertAlmostEqual(volume_pore, 2e6)
        self.assertAlmostEqual(volume_total, 4e7)

    def test_calc_initial_ahesion_force_typical(self):
        """Test adhesion force with reasonable angles and radius"""
        force = calc_initial_ahesion_force(
            GDL_contact_angle=np.deg2rad(120),
            hyteresis_contact_angle=np.deg2rad(25),
            pore_radius=0.5 * 50e-6,
            surface_tension=0.072
        )
        # Value checked by approximate physical calc
        self.assertTrue(np.isfinite(force))
        self.assertLess(0, force)

    def test_calc_flow_rate_invalid_inputs(self):
        """Test calc_flow_rate raises error on invalid types"""
        channel = MockChannel(area_GDL="not_a_float")
        pores = MockPores(number_pores=10, pore_area=1e-6)
        with self.assertRaises(TypeError):
            _ = calc_flow_rate(channel, 1000, pores)

    def test_calc_flow_rate_divide_by_zero(self):
        """Test calc_flow_rate raises ZeroDivisionError when pore number is zero"""
        channel = MockChannel(area_GDL=1.0)
        pores = MockPores(number_pores=0, pore_area=1e-6)
        with self.assertRaises(ZeroDivisionError):
            _ = calc_flow_rate(channel, 1000, pores)

    def test_calc_velocity_water_invalid_pore_area(self):
        """Test calc_velocity_water with zero pore area"""
        pores = MockPores(number_pores=5, pore_area=0.0)
        with self.assertRaises(ZeroDivisionError):
            _ = calc_velocity_water(1e-9, pores)

    def test_calc_flow_rate_from_velocity_zero_area(self):
        """Test flow rate from velocity with zero pore area"""
        pores = MockPores(number_pores=10, pore_area=0.0)
        with self.assertRaises(ZeroDivisionError):
            _ = calc_flow_rate_from_velocity(1.0, pores)

    def test_adhesion_force_invalid_angle(self):
        """Test adhesion force with NaN angle input"""
        with self.assertRaises(ValueError):
            _ = calc_initial_ahesion_force(
                GDL_contact_angle=float('nan'),
                wall_contact_angle=0.0,
                hyteresis_contact_angle=0.0,
                pore_radius=1e-6,
                surface_tension=0.072
            )

if __name__ == '__main__':
    unittest.main()
