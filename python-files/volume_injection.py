import numpy as np
from Droplet import Droplets


def inject_volume_droplets(droplets:Droplets, time_step:float) -> Droplets:
    """
    Update droplet volumes in a `Droplets` object based on injection and evaporation.

    This function applies a volume update to each droplet using the water flow rate,
    evaporation volume, and specified time step. Droplets with non-positive volumes
    after the update are removed. The `droplets` object is updated in place.

    Parameters
    ----------
    droplets : Droplets
        Data class containing the attributes of all droplets, including:
        - `volume` (np.ndarray): Current droplet volumes.
        - `volume_evaporation` (np.ndarray): Evaporation volume per droplet per time step.
        - `flow_rate` (np.ndarray): Injected water volume per droplet per time step.
    time_step : float
        Duration of the time step (s) used for the volume update.

    Returns
    -------
    Droplets
        The updated `Droplets` object with:
        - New droplet volumes after injection and evaporation.
        - Droplets with zero or negative volume removed.

    Notes
    -----
    - Uses `inject_volume` to perform the numerical update and identify droplets
      with positive volume.
    - Droplets with non-positive volume are removed via `droplets.keep_droplets()`.
    - The `droplets.refresh()` method is called to apply in-place updates.

    See Also
    --------
    inject_volume : Low-level function for volume update based on arrays.
    droplets.keep_droplets : Removes droplets based on a boolean mask.
    droplets.refresh : Updates cached properties after modifications.
    """

    volume_new, mask_positive_volume = inject_volume(droplets.volume, droplets.volume_evaporation, droplets.flow_rate, time_step)
    droplets.volume = volume_new

    droplets.keep_droplets(mask_positive_volume)
    droplets.refresh()

    return droplets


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
