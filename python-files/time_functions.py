import numpy as np

def calc_time_step(courant: float,
                   droplet_velocity: np.ndarray,
                   time_step_fallback: float,
                   dz: float,
                   uin: float,
                   drag_forces: np.ndarray,
                   adhesion_force: np.ndarray,
                   transport_mode: bool = False) -> np.ndarray:
    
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
    #    Original code computes 0.5 * dz / uin, then sets dt3 = 0.
    if transport_mode:
        time_step_transport = 0.5 * dz / uin
    else:
        time_step_transport = 0.0

    if np.isclose(time_step_transport, 0.0):
        time_step_transport = time_step_fallback
    # dt3 = np.array([0.0])
    # if dt3 == 0:
    #     dt3 = time_step_fallback

    # Select minimum of the three candidates
    dt_min = min(time_step_candidate, time_step_force_ratio, time_step_transport)

    # Reshape to (1, 1) before returning
    # return np.reshape(dt_min, (1, 1))
    return dt_min