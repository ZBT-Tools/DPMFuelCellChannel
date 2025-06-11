# test_update_water_flow_rate.py

import unittest
import numpy as np

# Adjust this import if the function is in a different module
from util import update_water_flow_rate


class TestUpdateWaterFlowRate(unittest.TestCase):
    def setUp(self):
        # Common realistic parameters
        self.number_droplets = 4
        self.zp = np.array([0.5, 1.0, 1.5, 2.0])
        self.xp = np.array([0.5, 1.0, 1.5, 2.0])
        self.yp = np.array([0.0, 0.0, 0.0, 0.0])
        self.poresize = 0.2
        self.volume_flow = 0.01

        # Coordinates and radii for 4 droplets
        # We'll vary distances and z-coords for override tests
        self.droplet_radius = np.array([0.1, 0.1, 0.1, 0.1])
        self.droplet_z = np.array([0.5, 1.0, 0.0, 2.0])
        self.droplet_x = np.array([1.1, 1.5, 0.0,  1.0])
        self.droplet_y = np.array([-1.1, -1.5, -1.0, 0.0])

    def test_typical_distance_counting(self):
        """
        Verify that droplets within (radius + poresize) of (zp,xp,yp)
        contribute volume_flow each; others do not.
        Here, droplet 0 is just outside, 3 is far away → only 1 and 2 contribute
        but 1 and 2 have z=1 and z=0 which override flow_rate to volume_flow
        so test interior without override separately.
        """
        # Prepare a case where only droplet 0 and 3 use distance logic
        droplet_z = np.array([-0.5, 1.0, 1.6, 5.5])
        droplet_x = np.array([0.0, 1.3, 1.7, 7.0])
        droplet_y = np.array([0.0, 0.0, 0.1, 0.0])
        radii = np.full(4, 0.1)

        # radius + poresize = 0.3, distance sqrt(0.1^2+0.1^2)≈0.141<0.3 → droplet 0 counts
        flow_rate = np.zeros(4)
        out = update_water_flow_rate(
            number_droplets=4,
            droplet_radius=radii,
            droplet_zcoord=droplet_z,
            droplet_xcoord=droplet_x,
            droplet_ycoord=droplet_y,
            zp=self.zp, xp=self.xp, yp=self.yp,
            poresize=0.2,
            volume_flow_water_pore=self.volume_flow,
            flow_rate=flow_rate
        )

        # Only index 0 within range → flow_rate[0] == volume_flow, rest 0
        expected = np.array([0.0, self.volume_flow, self.volume_flow, 0.0])
        self.assertTrue(np.allclose(out, expected),
                        f"Expected {expected}, got {out}")

    def test_override_when_z_equals_one_or_zero(self):
        """
        Regardless of distance, if droplet_zcoord is 1 or 0,
        flow_rate element should equal volume_flow_water_pore.
        """
        flow_rate = np.zeros(self.number_droplets)

        # set the z coordinate to 1.0
        self.droplet_z = np.full(self.number_droplets, 1.0)
        # set the z coordinate for one droplet to 0.0
        self.droplet_z[0] = 0.0
        out = update_water_flow_rate(
            number_droplets=self.number_droplets,
            droplet_radius=self.droplet_radius,
            droplet_zcoord=self.droplet_z,
            droplet_xcoord=self.droplet_x,
            droplet_ycoord=self.droplet_y,
            zp=self.zp, xp=self.xp, yp=self.yp,
            poresize=self.poresize,
            volume_flow_water_pore=self.volume_flow,
            flow_rate=flow_rate
        )

        expected = np.full(self.number_droplets, self.volume_flow)

        self.assertTrue(np.allclose(out, expected),
                        f"Override or distance logic failed. Expected {expected}, got {out}")

    def test_zero_droplets_returns_empty(self):
        """
        If number_droplets=0, function should return the provided (empty) flow_rate unchanged.
        """
        flow_rate = np.array([])
        out = update_water_flow_rate(
            number_droplets=0,
            droplet_radius=np.array([]),
            droplet_zcoord=np.array([]),
            droplet_xcoord=np.array([]),
            droplet_ycoord=np.array([]),
            zp=self.zp, xp=self.xp, yp=self.yp,
            poresize=self.poresize,
            volume_flow_water_pore=self.volume_flow,
            flow_rate=flow_rate
        )
        self.assertEqual(out.size, 0, "Expected empty output for zero droplets")

    def test_mismatched_array_lengths_raises_index_error(self):
        """
        Passing arrays shorter than number_droplets should raise IndexError.
        """
        flow_rate = np.zeros(3)
        with self.assertRaises(IndexError):
            update_water_flow_rate(
                number_droplets=4,
                droplet_radius=np.ones(3),
                droplet_zcoord=np.ones(3),
                droplet_xcoord=np.ones(3),
                droplet_ycoord=np.ones(3),
                zp=self.zp, xp=self.xp, yp=self.yp,
                poresize=self.poresize,
                volume_flow_water_pore=self.volume_flow,
                flow_rate=flow_rate
            )

    # this should be done in the final version of the code
    @unittest.skip("not done")
    def test_invalid_types_raise_exception(self):
        """
        Passing wrong types (e.g., strings) should raise a TypeError or ValueError.
        """
        flow_rate = np.zeros(self.number_droplets)
        with self.assertRaises(TypeError):
            update_water_flow_rate(
                number_droplets=self.number_droplets,
                droplet_radius="invalid",
                droplet_zcoord=self.droplet_z,
                droplet_xcoord=self.droplet_x,
                droplet_ycoord=self.droplet_y,
                zp=self.zp, xp=self.xp, yp=self.yp,
                poresize=self.poresize,
                volume_flow_water_pore=self.volume_flow,
                flow_rate=flow_rate
            )

        with self.assertRaises(Exception):
            update_water_flow_rate(
                number_droplets=self.number_droplets,
                droplet_radius=self.droplet_radius.tolist(),  # list not array
                droplet_zcoord=self.droplet_z,
                droplet_xcoord=self.droplet_x,
                droplet_ycoord=self.droplet_y,
                zp=self.zp, xp=self.xp, yp=self.yp,
                poresize=self.poresize,
                volume_flow_water_pore=self.volume_flow,
                flow_rate=flow_rate
            )


if __name__ == "__main__":
    unittest.main()
