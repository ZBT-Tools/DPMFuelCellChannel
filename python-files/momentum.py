# Momentum balance and update z coordinates

import numpy as np


def balance_momentum(
    force_drag: np.ndarray,
    force_adhesion: np.ndarray,
    volume_droplet: np.ndarray,
    density_water: float,
    time_step: float,
    velocity_droplet: np.ndarray,
    indices_plugflow: np.ndarray,
    velocity_inlet: float,
    zcoord_droplets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Update droplet velocities and positions based on force balance and plug-flow conditions.

    This function computes the acceleration from drag and adhesion forces, applies it
    to update velocities, enforces non-negative and maximum velocity constraints,
    optionally overrides velocities via plug-flow indices, and updates droplet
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
    indices_plugflow : np.ndarray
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
    new_velocity = np.where(indices_plugflow, velocity_inlet, new_velocity)
    # Cap velocities at inlet velocity
    new_velocity = np.minimum(new_velocity, velocity_inlet)

    # Update positions based on new velocities
    new_zcoord = zcoord_droplets + new_velocity * time_step

    return new_velocity, new_zcoord