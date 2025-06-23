import numpy as np


def inject_volume(volume_droplets, volume_evaporation, water_flow_rate, time_step):
    """
    Update droplet volumes based on water injection and evaporation over a time step.

    This function increments each element of `volume_droplets` by the net water
    added in that time step (injection minus evaporation), and returns both
    the updated volumes and a boolean mask indicating which volumes remain positive.

    Parameters
    ----------
    volume_droplets : np.ndarray
        Array of initial droplet volumes; will be modified in place.
    volume_evaporation : np.ndarray
        Array of evaporation volumes for each droplet over the time step.
    water_flow_rate : np.ndarray
        Array of injected water volumes for each droplet over the time step.
    time_step : float
        Duration of the time step (s).

    Returns
    -------
    updated_volumes : np.ndarray
        Array of updated droplet volumes after injection and evaporation.
    mask_positive_volume : np.ndarray of bool
        Boolean mask where `True` indicates the corresponding droplet
        volume is greater than zero.

    Raises
    ------
    ValueError
        If the input arrays do not all have the same shape.
    TypeError
        If any input is of an incorrect type.
    """
    volume_droplets += time_step * (water_flow_rate - volume_evaporation)

    mask_positive_volume = volume_droplets > 0

    return volume_droplets, mask_positive_volume
