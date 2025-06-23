# water flow rate

import numpy as np

# def update_water_flow_rate(number_droplets, droplet_radius, droplet_zcoord, droplet_xcoord, droplet_ycoord, zp, xp, yp, radius_pores, volume_flow_water_pore):

#     flow_rate = np.zeros(number_droplets)
#     for i in np.arange(0, number_droplets):
#         # improve speed algorithm
#         # TODO insert commented lines

#         distance_compare = droplet_radius[i] + (radius_pores) > np.sqrt((droplet_zcoord[i] - zp)**2 + (droplet_xcoord[i] - xp)**2 + (droplet_ycoord[i]- yp)**2)
#         flow_rate[i] = np.sum(distance_compare) * volume_flow_water_pore

#         # why is there a special case?
#         # especially, this can not occur in the original configuration.
#         # If the pores are random, than there is a zero probability that
#         # it occurs on the boundary only, but the pores are inside
#         if droplet_zcoord[i] == 1:
#             flow_rate[i] = volume_flow_water_pore

#         if droplet_zcoord[i] == 0:
#             flow_rate[i] = volume_flow_water_pore

#     return flow_rate


def update_water_flow_rate(
    number_droplets: int,
    droplet_radius: np.ndarray,
    droplet_zcoord: np.ndarray,
    droplet_xcoord: np.ndarray,
    droplet_ycoord: np.ndarray,
    zp: np.ndarray,
    xp: np.ndarray,
    yp: np.ndarray,
    radius_pores: float,
    volume_flow_water_pore: float,
) -> np.ndarray:
    """
    Compute the volumetric water flow rate into the droplets from the pores.

    For each droplet, the function determines whether it is close to a pore based on
    the Euclidean distance between droplet center and pore center plus the droplet radius
    and pore radius. Special boundary conditions at z=0 and z=1 always yield full pore flow.

    Parameters
    ----------
    number_droplets : int
        Total number of droplets to evaluate.
    droplet_radius : np.ndarray
        Array of droplet radii (length == number_droplets).
    droplet_zcoord : np.ndarray
        Array of z-coordinates for droplet's center (length == number_droplets).
    droplet_xcoord : np.ndarray
        Array of x-coordinates for droplet's center (length == number_droplets).
    droplet_ycoord : np.ndarray
        Array of y-coordinates for droplet's center (length == number_droplets).
    zp : np.ndarray
        Array of pore z-coordinates (same length as droplets or scalar).
    xp : np.ndarray
        Array of pore x-coordinates (same length as droplets or scalar).
    yp : np.ndarray
        Array of pore y-coordinates (same length as droplets or scalar).
    radius_pores : float
        Radius of the pore (m).
    volume_flow_water_pore : float
        Volumetric flow rate of water per pore intersection (m³/s).

    Returns
    -------
    np.ndarray
        Array of flow rates for each droplet (length == number_droplets), where each
        entry is either volume_flow_water_pore if intersection occurs (or boundary condition),
        or zero otherwise.
    """
    flow_rate = np.zeros(number_droplets)

    for idx in range(number_droplets):
        z = droplet_zcoord[idx]
        x = droplet_xcoord[idx]
        y = droplet_ycoord[idx]

        # Boundary droplets at z=0 or z=1 always full flow
        if z == 0 or z == 1:
            flow_rate[idx] = volume_flow_water_pore
            continue

        # Compute Euclidean distance from droplet center to pore center
        distance = np.sqrt((z - zp) ** 2 + (x - xp) ** 2 + (y - yp) ** 2)

        # Check if droplet intersects pore
        intersects = droplet_radius[idx] + radius_pores > distance

        # Assign flow rate based on intersection
        flow_rate[idx] = np.sum(intersects) * volume_flow_water_pore

    return flow_rate

if __name__ == "__main__":
    droplet_z = np.array([-0.5, 1.0, 1.6, 5.5])
    droplet_x = np.array([0.0, 1.3, 1.7, 7.0])
    droplet_y = np.array([0.0, 0.0, 0.1, 0.0])
    radii = np.full(4, 0.1)

    number_droplets = 4
    zp = np.array([0.5, 1.0, 1.5, 2.0])
    xp = np.array([0.5, 1.0, 1.5, 2.0])
    yp = np.array([0.0, 0.0, 0.0, 0.0])
    radius_pores = 0.2
    volume_flow = 0.01

    
    out = update_water_flow_rate2(
            number_droplets=number_droplets,
            droplet_radius=radii,
            droplet_zcoord=droplet_z,
            droplet_xcoord=droplet_x,
            droplet_ycoord=droplet_y,
            zp=zp, xp=xp, yp=yp,
            radius_pores=0.2,
            volume_flow_water_pore=volume_flow
        )