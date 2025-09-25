# Momentum balance and update z coordinates

import numpy as np
from Droplet import Droplets
from constants import *

def balance_momentum_droplets(droplets:Droplets, time_step:float, velocity_air_inlet:float):
    """
    Update droplet velocities and z-coordinates based on momentum balance.

    This function applies the droplet momentum balance by combining drag and 
    adhesion forces with droplet mass, time step, and plug-flow conditions. 
    Velocities and positions (z-coordinates) are updated using 
    `balance_momentum`, and the changes are stored back in the `droplets` object.

    Droplets flagged as being in the plug-flow regime have their velocities 
    overridden with the inlet air velocity.

    Parameters
    ----------
    droplets : Droplets
        Data class containing all droplet attributes, including:
        - `force_drag` (np.ndarray): Drag forces acting on droplets (N).
        - `force_adhesion` (np.ndarray): Adhesion forces acting on droplets (N).
        - `volume` (np.ndarray): Droplet volumes (m³).
        - `velocity_droplets` (np.ndarray): Current droplet velocities (m/s).
        - `zcoord` (np.ndarray): Current droplet z-coordinates (m).
        - `state` (np.ndarray): Droplet state flags (used to detect plug-flow).
    time_step : float
        Time step duration for the update (s).
    velocity_air_inlet : float
        Inlet air velocity (m/s), used for plug-flow droplets and as a velocity cap.

    Returns
    -------
    Droplets
        The updated `Droplets` object with new velocities and z-coordinates.

    Notes
    -----
    - Plug-flow droplets are detected where `droplets.state == TOPOLOGY_PLUGFLOW`.
    - Uses `balance_momentum` to compute velocity and position updates.
    - Calls `droplets.refresh()` to ensure derived attributes are updated.

    See Also
    --------
    balance_momentum : Low-level function performing the momentum balance calculation.
    """
    mask_plugflow = droplets.state == TOPOLOGY_PLUGFLOW



    velocity_droplets_new, zcoord_new = balance_momentum(force_drag=droplets.force_drag,
                                                         force_adhesion=droplets.force_adhesion,
                                                         volume_droplet=droplets.volume,
                                                         density_water=DENSITY_WATER,
                                                         time_step=time_step,
                                                         velocity_droplet=droplets.velocity_droplets,
                                                         mask_plugflow=mask_plugflow,
                                                         velocity_inlet=velocity_air_inlet,
                                                         zcoord_droplets=droplets.zcoord)
    
    droplets.velocity_droplets = velocity_droplets_new
    droplets.zcoord = zcoord_new

    droplets.refresh()

    return droplets


def balance_momentum(
    force_drag: np.ndarray,
    force_adhesion: np.ndarray,
    volume_droplet: np.ndarray,
    density_water: float,
    time_step: float,
    velocity_droplet: np.ndarray,
    mask_plugflow: np.ndarray,
    velocity_inlet: float,
    zcoord_droplets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Update droplet velocities and positions based on force balance and plug-flow conditions.

    This function computes the acceleration from drag and adhesion forces, applies it
    to update velocities, enforces non-negative and maximum velocity constraints,
    optionally overrides velocities via the mask of plug-flow, and updates droplet
    z-coordinates using the new velocities.

    Parameters
    ----------
    force_drag : np.ndarray
        Array of drag force magnitudes acting on droplets (N).
    force_adhesion : np.ndarray
        Array of adhesion force magnitudes acting on droplets (N).
    volume_droplet : np.ndarray
        Array of droplet volumes (m^3).
    density_water : float
        Density of water (kg/m^3).
    time_step : float
        Time step duration (s).
    velocity_droplet : np.ndarray
        Array of initial droplet velocities (m/s).
    mask_plugflow : np.ndarray
        Boolean mask array indicating droplets in plug-flow regime.
    velocity_inlet : float
        Inlet velocity (m/s) to enforce for plug-flow droplets.
    zcoord_droplets : np.ndarray
        Array of initial z-coordinates for droplets (m).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Updated droplet velocities and z-coordinates.
    """
    # Compute acceleration: (drag - adhesion) / (volume * density)
    acceleration = (force_drag - force_adhesion) / (volume_droplet * density_water)
    # Only allow non-negative acceleration
    acceleration = np.maximum(acceleration, 0)

    # Update velocities with Euler integration
    new_velocity = velocity_droplet + acceleration * time_step
    # Enforce non-negative velocities
    new_velocity = np.maximum(new_velocity, 0)

    # Plug-flow: override specified velocities to inlet velocity
    new_velocity = np.where(mask_plugflow, velocity_inlet, new_velocity)
    # Cap velocities at inlet velocity
    new_velocity = np.minimum(new_velocity, velocity_inlet)

    # Update positions based on new velocities
    new_zcoord = zcoord_droplets + new_velocity * time_step

    return new_velocity, new_zcoord