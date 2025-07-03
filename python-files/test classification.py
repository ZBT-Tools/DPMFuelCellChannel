# test classification

import numpy as np
import unittest

from classification_update import update_classification2 as update_classification

def old_classification(droplets, theta_GDL, W, H, L, plug_formation, film_formation):
     ## ========== After water injection, update classifications ==========
    
    # Hier wird eine Fall Unterscheidung gemacht

    # class 0 - ghost      
    # D[D[:, 5] == 0, 6] == Rpmax
    
    # class 1 - emerging
    mask1 = droplets[:, 0] > 0 
    mask2 = droplets[:, 5] == 0
    mask = mask1 & mask2
    droplets[mask, 5] = 1 # finds all droplets with volume and assigns as amerging (1)
    # D[D[:,0] > 0 & D[:, 5]== 0, 5] = 1             

    mask1 = droplets[:, 5] == 2
    mask2 = droplets[:, 24] < theta_GDL
    mask = mask1 & mask2  
    droplets[mask, 5] = 1
    # D[D[:,5] == 2 & D[:, 24] < theta_GDL, 5] = 1
    # D[D[:,5] == 1, 6] = Rpmax

    # class 2 - isolated
    mask1 = droplets[:, 5] == 1
    mask2 = droplets[:, 24] > theta_GDL
    mask = mask1 & mask2
    droplets[mask, 6] = 2       # finds all emerging droplets and assigns isolated if constant angle regime (2)

    # clas 3 - side wall (west)
    mask1 = droplets[:, 5] < 3
    mask2 = (droplets[:, 2] - droplets[:, 6]) < 0
    r3find_minus = mask1 & mask2
    #r3find_minus = np.where((D[:, 5] < 3) & ((D[:, 2] - D[:, 6]) < 0))[0] # finds droplets in class less than 3 and that have a radius that touches the left wall
    droplets[r3find_minus, 5] = 3                   # assign classification 3
    droplets[r3find_minus, 2] = 0                   # x position is left wall
    droplets[r3find_minus, 3] = 0                   # y position is zero

    # class 3 - side wall (east)
    mask1 = droplets[:, 5] < 3
    mask2 = (droplets[:, 2] + droplets[:, 6]) > W
    r3find_plus = mask1 & mask2
    #r3find_plus = np.where(D[:, 5] < 3 & (D[:, 2] + D[:, 6]) > W)   # finds droplets in class less than 3 and that have a radius that touches the right wall
    droplets[r3find_plus, 5] = 3                   # assign classfification 3
    droplets[r3find_plus, 2] = W                   # x position is left wall
    droplets[r3find_plus, 3] = 0                   # y position is zero


    # class 4 - corner droplet (north)
    mask1 = droplets[:, 5] < 4
    mask2 = droplets[:, 9] > H
    r4find = mask1 & mask2
    # r4find = np.where( D[:, 5] < 4 & D[:, 9] > H) # find droplets class less than 4 and also greater than the height of channel
    droplets[r4find, 5] = 4
    droplets[r4find, 3] = H
    droplets[r4find, 1] = 0

    # class 5 - truncated capillary bridge
    mask1 = droplets[:, 5] < 5
    mask2 = droplets[:, 11] > W
    r5find = mask1 & mask2
    # r5find = np.where( D[:, 5] < 5 & D[:, 11] > W) # find droplets class less than 5 and where Lc (length across width) is greater than the channel width
    droplets[r5find, 5] = 5


    if film_formation == 1:
        mask1 = droplets[:, 5] == 5
        mask2 = droplets[:, 9] > droplets[:, 25]
        r6find = mask1 & mask2
        # r6find = np.where(D[:,5] == 5 & D[:, 9] > D[:, 25])
        droplets[r6find, 5] = 6

    if plug_formation == 1:
        # class 6 plug flow
        mask1 = droplets[:, 5] == 6
        mask2 = droplets[:, 9] > 0.99 * H
        r7find = mask1 & mask2
        # r7find = np.where(D[:, 5] == 6 & D[:, 9] > (0.99 * H))
        droplets[r7find, 5] = 7
        mask1 = droplets[:, 5] == 7
        mask2 = droplets[:, 9] < H
        r5find2 = mask1 & mask2
        # r5find2 = np.where(D[:,5] == 7 & D[:, 9] < H)
        droplets[r5find2, 5] = 5

    return droplets

class TestUpdateClassification(unittest.TestCase):
    def setUp(self):
        # Common parameters
        self.theta_GDL = 20.0
        self.xmax = 1.0     # channel width
        self.ymax = 1.0     # channel height
        self.L = 3.0        # channel length
        self.plug_formation = 1
        self.film_formation = 1
        # Define a small droplets array with the minimal number of columns needed
        # Columns used: 
        # 0: volume, 2: x, 3: y, 4: water_removed_check, 
        # 5: class, 6: radius, 9: z, 11: Lc, 12: prior_removed, 24: theta, 25: film_threshold
        self.base = np.zeros((12, 26))
        # droplet 0: volume>0, state=0 => emerging
        self.base[0, 0] = 1.0
        self.base[0, 5] = 0
        # droplet 1: state=2, theta<theta_GDL => emerging override
        self.base[1, 5] = 2
        self.base[1, 24] = 10.0
        # droplet 2: state= 0 and volume 0 => no change ghost droplet remains the same
        self.base[2, 5] = 0
        self.base[2, 0] = 0.0
        # adjust the apparent 

        # droplet 3: emerging state = 1, theta > theta_GDL => emerging
        self.base[3, 5] = 1
        self.base[3, 24] = self.theta_GDL + 1.0

        # droplet 4: emerging state = 1, theta < theta_GDL => isolated
        self.base[4, 5] = 1
        self.base[4, 24] = self.theta_GDL - 1.0

        # droplet 5: isolated state = 2, xcoord - radius < 0 => side wall (west)
        self.base[5, 5] = 2
        self.base[5, 2] = 0.3
        self.base[5, 6] = 0.5

        # droplet 6: isolated state = 2, xcoord + radius > xmax => side wall (east)
        self.base[6, 5] = 2
        self.base[6, 2] = 0.8
        self.base[6, 6] = 0.4

        # droplet 7: isolated state 2, 0 < xcoord - radius < xcoord + radius < xmax => isolated
        self.base[7, 5] = 2
        self.base[7, 2] = 0.5
        self.base[7, 6] = 0.2

        # droplet 8: isolated state = 2, height > ymax => corner droplet
        self.base[8, 5] = 2
        self.base[8, 9] = self.ymax + 1.0

        # droplet 9: isolated state = 2, characteristic_length > xmax
        self.base[9, 5] = 2
        self.base[9, 11] = self.xmax + 1.0

        # droplet 10: capillary bridge, state = 5, height > height_limit_slug
        self.base[10, 5] = 5
        self.base[10, 9] = 1
        self.base[10, 25] = 0.5

        # droplet 11: plug flow, state = 6, height = ymax
        self.base[11, 5] = 6
        self.base[11, 9] = self.ymax


        self.expected = old_classification(droplets=self.base, theta_GDL=self.theta_GDL,
        W=self.xmax, H=self.ymax, L=self.L, plug_formation=self.plug_formation,
         film_formation=self.film_formation)

        # rename columns
        self.state_droplets = self.base[:, 5]
        self.volume_droplets = self.base[:, 0]
        self.apparent_contact_angle = self.base[:, 24]
        self.xcoord_droplets = self.base[:, 2]
        self.ycoord_droplets = self.base[:, 3]
        self.radius_droplets = self.base[:, 6]
        self.height_droplets = self.base[:, 9]
        self.characteristic_length_droplets = self.base[:, 11]
        self.height_limit_slug = self.base[:, 25]
        self.flow_rate_droplets = self.base[:, 1]
        # TODO add expected outcome

    def test_typical_values(self):

        result = update_classification(self.state_droplets,
        self.volume_droplets,
        self.theta_GDL,
        self.apparent_contact_angle,
        self.xcoord_droplets,
        self.ycoord_droplets,
        self.radius_droplets,
        self.height_droplets,
        self.characteristic_length_droplets,
        self.height_limit_slug,
        self.flow_rate_droplets,
        self.xmax,
        self.ymax,
        bool(self.film_formation),
        bool(self.plug_formation))

        np.testing.assert_allclose(result, self.expected[:,5], rtol=1e-6)


if __name__ == "__main__":
    unittest.main()