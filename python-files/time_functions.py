import numpy as np

def calc_time_step(courant: float,
                   droplet_velocity: np.ndarray,
                   time_step_fallback: float,
                   dz: float,
                   uin: float,
                   drag_forces: np.ndarray,
                   adhesion_force: np.ndarray,
                   transport_mode: bool = False) -> np.ndarray:
    """
    Compute an adaptive time step for droplet simulations based on stability criteria.

    This function evaluates three candidate time steps and returns the minimum:
    1. Courant-based time step from droplet velocity.
    2. A fixed time step if the drag-to-adhesion force ratio exceeds a threshold.
    3. An optional transport-based time step when transport_mode is enabled.

    Parameters
    ----------
    courant : float
        The Courant number for stability (dimensionless).
    droplet_velocity : np.ndarray
        Array of droplet velocities (m/s); used to compute local time steps.
    time_step_fallback : float
        Fallback time step (s) to use if primary criteria yield non-finite or zero values.
    dz : float
        Spatial discretization step (m).
    uin : float
        Inlet velocity (m/s) used to compute transport-based time step when enabled.
    drag_forces : np.ndarray
        Array of drag force magnitudes acting on droplets.
    adhesion_force : np.ndarray
        Array of adhesion force magnitudes acting on droplets.
    transport_mode : bool, optional
        If True, includes a transport-based time step (0.5·dz/uin) in the candidates.
        If False (default), transport time step is disabled and treated as fallback.

    Returns
    -------
    float
        The minimum time step (s) among the adaptive, force-ratio, and transport candidates.

    Notes
    -----
    - Any infinite values in the Courant-based computation are replaced by `time_step_fallback`.
    - If the maximum drag-to-adhesion ratio exceeds 0.999, a small fixed time step of 1e-3 s is used;
      otherwise, `time_step_fallback` is used.
    - Zero or near-zero candidates are reset to `time_step_fallback` to avoid vanishing time steps.
    - Transport-based time stepping is experimental and only included if `transport_mode=True`.
    """
    # TODO If there is no droplet, then this function fails. This should be fixed.
    # 1. Compute adaptive time step; replace +inf by fallback
    # Hypothesis dz = 0.001 in the standard configuration?
    time_step_droplet_velocity = courant * dz / droplet_velocity
    time_step_droplet_velocity = np.nan_to_num(time_step_droplet_velocity, posinf=time_step_fallback)
    time_step_candidate = np.min(time_step_droplet_velocity)

    # 2. Check drag/adhesion ratio to possibly override time_step_force_ratio
    # TODO Check the magic number 1e-3 value, what does it stand for?
    # Better to compute the courant number by using the gas velocity? Or timestep?
    ratio = drag_forces / adhesion_force
    if np.nanmax(ratio) > 0.999:
        time_step_force_ratio = 1e-3 # np.array([1e-3])
    else:
        time_step_force_ratio = time_step_fallback # np.array([time_step_fallback])

    # If time_step_force_ratio is effectively zero, reset to fallback
    if np.isclose(time_step_force_ratio, 0.0):
        time_step_force_ratio = time_step_fallback

    # TODO Check if it is needed in the transport step for stability issues
    # 3. Transport-based time step (disabled → always fallback)
    #    Original code computes 0.5 * dz / uin, 
    if transport_mode:
        time_step_transport = 0.5 * dz / uin
    else:
        time_step_transport = 0.0

    if np.isclose(time_step_transport, 0.0):
        time_step_transport = time_step_fallback

    # Select minimum of the three candidates
    dt_min = min(time_step_candidate, time_step_force_ratio, time_step_transport)


    return dt_min