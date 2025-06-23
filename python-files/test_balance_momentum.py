# test_balance_momentum.py

import unittest
import numpy as np

# Adjust this import to match where your function is defined:
# from momentum import balance_momentum
from util import balance_momentum


class TestBalanceMomentum(unittest.TestCase):
    def setUp(self):
        # Common parameters for tests
        self.density_water = 1000.0  # kg/m³
        self.dt = 0.1  # s
        self.uin = 2.0  # m/s

        # Example forces (N), volumes (m³), initial velocities (m/s), and z-coords (m)
        self.drag = np.array([1.0, 0.5, 0.0, -1.0])
        self.adhesion = np.array([0.2, 0.5, 1.0, 2.0])
        self.vol = np.array([1e-6, 2e-6, 1e-6, 1e-6])
        self.vel = np.array([0.0, 1.0, 0.5, 3.0])
        self.zcoord = np.array([0.0, 0.5, 1.0, 2.0])

        # Plug-flow indices: force velocities to uin
        self.indices = np.array([False, True, False, False])

    def test_positive_acceleration_and_velocity_update(self):
        """
        When drag > adhesion, dvdt positive => velocity increases by dvdt*dt.
        Also velocities do not go negative.
        """
        vel, z = balance_momentum(
            drag_force=self.drag,
            adhesion_force=self.adhesion,
            droplet_volume=self.vol,
            density_water=self.density_water,
            dt=self.dt,
            droplet_velocity=self.vel.copy(),
            indices_plugflow=np.zeros_like(self.indices, dtype=bool),
            uin=self.uin,
            droplets_zcoord=self.zcoord.copy()
        )

        # Manually compute expected dvdt and velocity
        dvdt = np.maximum((self.drag - self.adhesion) / (self.vol * self.density_water), 0)
        expected_vel = self.vel + dvdt * self.dt
        expected_vel[expected_vel < 0] = 0  # truncate negatives

        # Position update: z + vel*dt
        expected_z = self.zcoord + expected_vel * self.dt

        np.testing.assert_allclose(vel, expected_vel, rtol=1e-6,
                                   err_msg=f"Expected velocities {expected_vel}, got {vel}")
        np.testing.assert_allclose(z, expected_z, rtol=1e-6,
                                   err_msg=f"Expected z-coords {expected_z}, got {z}")

    def test_negative_acceleration_truncated_to_zero(self):
        """
        When drag < adhesion, dvdt = negative => truncated to zero => vel unchanged (except negative clamp).
        """
        # Use forces that produce negative acceleration for all
        drag = np.zeros_like(self.drag)
        adhesion = np.ones_like(self.adhesion) * 10.0

        vel, _ = balance_momentum(
            drag_force=drag,
            adhesion_force=adhesion,
            droplet_volume=self.vol,
            density_water=self.density_water,
            dt=self.dt,
            droplet_velocity=self.vel.copy(),
            indices_plugflow=np.zeros_like(self.indices, dtype=bool),
            uin=self.uin,
            droplets_zcoord=self.zcoord.copy()
        )

        # dvdt all zero => vel unchanged except clamp to >=0
        expected_vel = np.maximum(self.vel, 0)
        np.testing.assert_allclose(vel, expected_vel, rtol=1e-6,
                                   err_msg="Velocities should remain unchanged when acceleration negative")

    def test_plugflow_indices_override(self):
        """
        For indices_plugflow=True, velocity set to uin regardless of forces.
        """
        vel, _ = balance_momentum(
            drag_force=self.drag,
            adhesion_force=self.adhesion,
            droplet_volume=self.vol,
            density_water=self.density_water,
            dt=self.dt,
            droplet_velocity=self.vel.copy(),
            indices_plugflow=self.indices,
            uin=self.uin,
            droplets_zcoord=self.zcoord.copy()
        )

        # Expect vel[1] == uin
        self.assertEqual(vel[1], self.uin,
                         "Plug-flow index should override velocity to uin")

    def test_velocity_capped_at_uin(self):
        """
        Any velocity > uin after update should be capped to uin.
        """
        # Choose forces to produce very high dvdt
        drag = np.ones_like(self.drag) * 1e6
        adhesion = np.zeros_like(self.adhesion)

        vel, _ = balance_momentum(
            drag_force=drag,
            adhesion_force=adhesion,
            droplet_volume=self.vol,
            density_water=self.density_water,
            dt=self.dt,
            droplet_velocity=self.vel.copy(),
            indices_plugflow=np.zeros_like(self.indices, dtype=bool),
            uin=self.uin,
            droplets_zcoord=self.zcoord.copy()
        )

        # All velocities should <= uin
        self.assertTrue(np.all(vel <= self.uin),
                        f"Velocities should be capped at {self.uin}, got {vel}")

    def test_position_update_with_capped_velocity(self):
        """
        Ensures droplets_zcoord updated using the (possibly capped) velocities.
        """
        # Set initial vel higher than uin so capping occurs
        vel_init = np.ones_like(self.vel) * (self.uin * 2)

        vel, z = balance_momentum(
            drag_force=self.drag,
            adhesion_force=self.adhesion,
            droplet_volume=self.vol,
            density_water=self.density_water,
            dt=self.dt,
            droplet_velocity=vel_init.copy(),
            indices_plugflow=np.zeros_like(self.indices, dtype=bool),
            uin=self.uin,
            droplets_zcoord=self.zcoord.copy()
        )

        # After capping, vel == uin
        expected_vel = np.ones_like(self.vel) * self.uin
        expected_z = self.zcoord + expected_vel * self.dt

        np.testing.assert_allclose(vel, expected_vel, rtol=1e-6)
        np.testing.assert_allclose(z, expected_z, rtol=1e-6)

    def test_invalid_shapes_raise_value_error(self):
        """
        Mismatched array lengths should raise a ValueError on broadcasting operations.
        """
        with self.assertRaises(ValueError):
            balance_momentum(
                drag_force=np.ones(3),
                adhesion_force=np.ones(4),
                droplet_volume=self.vol,
                density_water=self.density_water,
                dt=self.dt,
                droplet_velocity=self.vel,
                indices_plugflow=self.indices,
                uin=self.uin,
                droplets_zcoord=self.zcoord,
            )

    def test_invalid_types_raise_type_error(self):
        """
        Passing wrong types (e.g. list instead of ndarray) should raise a TypeError.
        """
        with self.assertRaises(TypeError):
            balance_momentum(
                drag_force=[1, 2, 3, 4],
                adhesion_force=self.adhesion,
                droplet_volume=self.vol,
                density_water=self.density_water,
                dt=self.dt,
                droplet_velocity=self.vel,
                indices_plugflow=self.indices,
                uin=self.uin,
                droplets_zcoord=self.zcoord,
            )


if __name__ == "__main__":
    unittest.main()
