import numpy as np


def calc_new_radius(droplet_volume, contact_angle):
    return (droplet_volume / ((4.0 / 3.0) * np.pi - (np.pi / 3.0) * ((2.0 + np.cos(np.pi - contact_angle)) * ((1.0 - np.cos(np.pi - contact_angle)) ** 2.0)))) ** (1.0 / 3.0)