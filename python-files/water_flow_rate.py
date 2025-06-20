# water flow rate

import numpy as np

def update_water_flow_rate(number_droplets, droplet_radius, droplet_zcoord, droplet_xcoord, droplet_ycoord, zp, xp, yp, poresize, volume_flow_water_pore, flow_rate):
    for i in np.arange(0, number_droplets):
        # improve speed algorithm
        # TODO insert commented lines

        distance_compare = droplet_radius[i] + (poresize) > np.sqrt((droplet_zcoord[i] - zp)**2 + (droplet_xcoord[i] - xp)**2 + (droplet_ycoord[i]- yp)**2)
        flow_rate[i] = np.sum(distance_compare) * volume_flow_water_pore

        # why is there a special case?
        # especially, this can not occur in the original configuration.
        # If the pores are random, than there is a zero probability that
        # it occurs on the boundary only, but the pores are inside
        if droplet_zcoord[i] == 1:
            flow_rate[i] = volume_flow_water_pore

        if droplet_zcoord[i] == 0:
            flow_rate[i] = volume_flow_water_pore

    return flow_rate