import numpy as np

# import constants with the droplet's state
from constants import *
from Droplet import Droplets
from channel import Channel


def update_emerging_droplets(state_droplets: np.ndarray,
                            volume_droplets: np.ndarray,
                            contact_angle_GDL: float,
                            apparent_contact_angle: np.ndarray) -> np.ndarray:
    """
    Reclassify droplets as “emerging” based on volume and contact angle thresholds.

    This function takes the current classification of droplets (e.g., ghost, isolated,
    emerging, etc.) and updates their state to “emerging” (TOPOLOGY_EMERGING) in two cases:
      1. Ghost droplets with positive volume.
      2. Isolated droplets whose apparent contact angle falls below the GDL threshold.

    Parameters
    ----------
    state_droplets : np.ndarray
        1D integer array of current droplet topology states. Must use the
        TOPOLOGY_* constants (e.g., TOPOLOGY_GHOST_DROPLET, TOPOLOGY_ISOLATED).
    volume_droplets : np.ndarray
        1D float array of droplet volumes (m³). Same shape as `state_droplets`.
    contact_angle_GDL : float
        Threshold contact angle (degrees) below which isolated droplets re-emerge.
        Also known as θ_s in the literature.
    apparent_contact_angle : np.ndarray
        1D float array of each droplet’s current contact angle (degrees). Same shape
        as `state_droplets`.

    Returns
    -------
    np.ndarray
        A new 1D integer array of droplet states after applying the emerging-droplet
        transitions. The original `state_droplets` array is not modified.

    Notes
    -----
    - Ghost droplets (`state == TOPOLOGY_GHOST_DROPLET`) with `volume > 0` become
      emerging droplets.
    - Isolated droplets (`state == TOPOLOGY_ISOLATED`) with
      `apparent_contact_angle < contact_angle_GDL` also become emerging droplets.
    """
    # Copy input states so we don’t modify the caller’s array
    new_states = np.copy(state_droplets)
    # contact_angle_GDL was theta_GDL in the old code
    # in the paper it is theta_s

    # 1) Ghost → Emerging: requires positive volume
    mask_positive_volume = volume_droplets > 0
    mask_ghost_droplets = state_droplets == TOPOLOGY_GHOST_DROPLET
    mask_selection = mask_positive_volume & mask_ghost_droplets
    new_states[mask_selection] = TOPOLOGY_EMERGING

    # 2) Isolated → Emerging: requires contact angle below threshold
    mask_isolated_droplets = state_droplets == TOPOLOGY_ISOLATED
    mask_smaller_angle = apparent_contact_angle < contact_angle_GDL
    mask_selection = mask_smaller_angle & mask_isolated_droplets

    new_states[mask_selection] = TOPOLOGY_EMERGING    

    return new_states


def update_isolated_droplets(
    state_droplets: np.ndarray,
    contact_angle_GDL: float,
    apparent_contact_angle: np.ndarray) -> np.ndarray:
    """
    Reclassify emerging droplets as isolated based on apparent contact angle.

    This function examines droplets currently in the EMERGING state and checks
    their apparent contact angle against a critical threshold (contact_angle_GDL).
    Any droplet whose apparent contact angle exceeds the threshold is reclassified
    from EMERGING to ISOLATED.

    Parameters
    ----------
    state_droplets : np.ndarray
        1D integer array of droplet topology states. Values should include
        TOPOLOGY_EMERGING among others.
    contact_angle_GDL : float
        Critical contact angle (in degrees or radians, consistent with
        `apparent_contact_angle`) defining the onset of isolation.
    apparent_contact_angle : np.ndarray
        1D float array of the same shape as `state_droplets`, giving the
        apparent contact angle for each droplet.

    Returns
    -------
    np.ndarray
        A copy of `state_droplets` where entries that were
        TOPOLOGY_EMERGING and have `apparent_contact_angle > contact_angle_GDL`
        are set to TOPOLOGY_ISOLATED. Other states remain unchanged.
    """
    # Copy to avoid mutating the original array
    new_states = np.copy(state_droplets)

    mask_emering_droplets = state_droplets == TOPOLOGY_EMERGING
    mask_angle = apparent_contact_angle > contact_angle_GDL
    mask_selection = mask_angle & mask_emering_droplets

    new_states[mask_selection] = TOPOLOGY_ISOLATED

    return new_states

def update_sidewall_droplets(
    state_droplets: np.ndarray,
    xcoord_droplets: np.ndarray,
    radius_droplets: np.ndarray,
    xmax: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Identify and update droplets that contact side walls in a microchannel.

    This function classifies droplets touching the west or east walls based on their
    x-coordinate and radius. Droplets whose state is below the side-wall classification
    threshold are updated to `TOPOLOGY_SIDE_WALL`. Returns updated states and boolean masks
    indicating which droplets touch each wall.

    Parameters
    ----------
    state_droplets : np.ndarray
        Array of integer state codes for each droplet.
    xcoord_droplets : np.ndarray
        Array of x-coordinate positions (m) for each droplet center.
    radius_droplets : np.ndarray
        Array of droplet radii (m).
    xmax : float
        Maximum x-coordinate (channel width) at east wall.

    Returns
    -------
    new_states : np.ndarray
        Copy of `state_droplets` with side-wall droplets reclassified.
    mask_east_wall : np.ndarray of bool
        Boolean mask where True indicates droplets touching the east wall.
    mask_west_wall : np.ndarray of bool
        Boolean mask where True indicates droplets touching the west wall.

    Notes
    -----
    A droplet touches the west wall if `xcoord - radius < 0`, and
    touches the east wall if `xcoord + radius > xmax`. Only droplets whose
    original state is less than `TOPOLOGY_SIDE_WALL` (i.e., not already side-wall)
    will be reassigned.
    """
    # no updating of the x coordinate and the y coordinate
    new_states = np.copy(state_droplets)

    # finds droplets in class less than 3 and that have a radius that touches the left wall
    mask_states = state_droplets < TOPOLOGY_SIDE_WALL # this condition is true, iff the droplet is emerging or isolated or a ghost droplet
    mask_touching_west_wall = xcoord_droplets - radius_droplets < 0 # this condition is true, iff the droplet is touching the eastern wall, i.e. center of the droplet - radius of droplet < 0
    mask_selection_west_wall = mask_states & mask_touching_west_wall
    #r3find_minus = np.where((D[:, 5] < 3) & ((D[:, 2] - D[:, 6]) < 0))[0] # finds droplets in class less than 3 and that have a radius that touches the left wall
    new_states[mask_selection_west_wall] = TOPOLOGY_SIDE_WALL                   # assign classification 3

    mask_touching_east_wall = xcoord_droplets + radius_droplets > xmax # this condition  is true, iff the droplet touches the eastern wall
    mask_selection_east_wall = mask_states & mask_touching_east_wall
    new_states[mask_selection_east_wall] = TOPOLOGY_SIDE_WALL

    return new_states, mask_selection_east_wall, mask_selection_west_wall

def update_corner_droplets(state_droplets, height_droplets, ymax):
    """
    Identify and update droplets that reach the upper boundary of the microchannel.

    This function classifies droplets as 'corner droplets' (TOPOLOGY_CORNER) if:
    - Their current classification is less than TOPOLOGY_CORNER.
    - Their vertical position exceeds the maximum channel height `ymax`.

    Parameters
    ----------
    state_droplets : np.ndarray
        Array of integer state codes for each droplet.
    height_droplets : np.ndarray
        Array of vertical positions (m) for each droplet.
    ymax : float
        Maximum vertical height of the channel (m).

    Returns
    -------
    new_states : np.ndarray
        Copy of `state_droplets` with updated classifications for corner droplets.
    mask_selection : np.ndarray of bool
        Boolean mask where True indicates droplets newly classified as corner droplets.

    Notes
    -----
    This classification is applied only to droplets not yet assigned a more advanced
    topology class (i.e., with a state less than TOPOLOGY_CORNER).
    """
    new_states = np.copy(state_droplets)
    # class 4 - corner droplet (north)
    # find droplets class less than 4 and also greater than the height of channel
    mask_states = state_droplets < TOPOLOGY_CORNER
    mask_height = height_droplets > ymax 
    mask_selection = mask_states & mask_height

    new_states[mask_selection] = TOPOLOGY_CORNER

    return new_states, mask_selection

def update_capillary_bridge(state_droplets, characteristic_length_droplets, xmax):
    """
    Update droplet states to capillary bridge topology based on characteristic length.

    This function reclassifies droplets as truncated capillary bridges if their
    current state is below the `TOPOLOGY_CAPILLARY_BRIDGE` threshold and their
    characteristic length exceeds the channel width `xmax`.

    Parameters
    ----------
    state_droplets : np.ndarray
        Array of integer codes representing the current topological state of each droplet.
    characteristic_length_droplets : np.ndarray
        Array of characteristic lengths (e.g., span across channel width) for each droplet.
    xmax : float
        Channel width. Droplets with characteristic lengths greater than this value
        may form truncated capillary bridges.

    Returns
    -------
    new_states : np.ndarray
        A copy of `state_droplets` where eligible droplets have been reclassified
        as `TOPOLOGY_CAPILLARY_BRIDGE`.

    Notes
    -----
    A droplet is reclassified if:
    - Its current state is less than `TOPOLOGY_CAPILLARY_BRIDGE`, and
    - Its characteristic length is greater than `xmax`.

    This typically models the transition to a capillary bridge regime when droplets
    span the full width of a microchannel.
    """
    # class 5 - truncated capillary bridge
    # question: what is the characteristic length?
    new_states = np.copy(state_droplets)
    mask_states = state_droplets < TOPOLOGY_CAPILLARY_BRIDGE
    mask_length = characteristic_length_droplets> xmax
    mask_selection = mask_states & mask_length
    # r5find = np.where( D[:, 5] < 5 & D[:, 11] > W) # find droplets class less than 5 and where Lc (length across width) is greater than the channel width
    new_states[mask_selection] = TOPOLOGY_CAPILLARY_BRIDGE

    return new_states

def update_filmflow(state_droplets, height_droplets, height_limit_slug):
    """
    Update droplet states based on film flow formation criteria.

    This function transitions droplets from the capillary bridge topology to the
    film flow topology if their vertical extent exceeds a specified height threshold.
    It returns a copy of the updated state array with new classifications applied.

    Parameters
    ----------
    state_droplets : np.ndarray
        Array of integer codes representing the current state of each droplet.
    height_droplets : np.ndarray
        Array of droplet heights (m), typically measured from the substrate.
    height_limit_slug : float
        Height threshold above which a droplet transitions to film flow topology.

    Returns
    -------
    new_states : np.ndarray
        Updated array of droplet states with transitions applied where appropriate.

    Notes
    -----
    A droplet originally classified as `TOPOLOGY_CAPILLARY_BRIDGE` is reclassified as
    `TOPOLOGY_FILMFLOW` if its height exceeds `height_limit_slug`.
    """
    new_states = np.copy(state_droplets)

    mask_state = state_droplets == TOPOLOGY_CAPILLARY_BRIDGE
    mask_height= height_droplets > height_limit_slug
    mask_selection = mask_state & mask_height
    new_states[mask_selection] = TOPOLOGY_FILMFLOW

    return new_states

def update_plugflow(state_droplets, height_droplets, ymax):
    """
    Update droplet classifications based on vertical extent for plug flow detection.

    This function updates the classification of droplets based on their height relative 
    to the channel ceiling. Droplets initially classified as `TOPOLOGY_FILMFLOW` and 
    whose height exceeds 99% of `ymax` are reclassified as `TOPOLOGY_PLUGFLOW`. 
    Droplets in the `TOPOLOGY_PLUGFLOW` state that no longer reach the ceiling 
    (height < `ymax`) are demoted to `TOPOLOGY_CAPILLARY_BRIDGE`.

    Parameters
    ----------
    state_droplets : np.ndarray
        Array of integer state codes representing the current classification of each droplet.
    height_droplets : np.ndarray
        Array of droplet heights measured from the base of the channel.
    ymax : float
        Maximum vertical extent of the microchannel (channel height).

    Returns
    -------
    new_states : np.ndarray
        Updated array of droplet state classifications after applying plug flow criteria.

    Notes
    -----
    - Transitions are applied sequentially: film → plug → capillary.
    - The threshold for plug flow is 99% of the channel height (`0.99 * ymax`) to 
      allow tolerance for near-ceiling droplets.
    """
    # class 6 plug flow
    new_states = np.copy(state_droplets)
    mask_filmflow = state_droplets == TOPOLOGY_FILMFLOW
    mask_height = height_droplets > 0.99 * ymax # why do we have only at .99?
    mask_selection = mask_filmflow & mask_height

    new_states[mask_selection] = TOPOLOGY_PLUGFLOW
    
    # transition from plug flow to capillary bridge
    mask_state = state_droplets == TOPOLOGY_PLUGFLOW
    mask_height = height_droplets < ymax
    mask_selection = mask_state & mask_height

    new_states[mask_selection] = TOPOLOGY_CAPILLARY_BRIDGE

    return new_states


def select_removed_water(
    zcoord_droplets: np.ndarray,
    length_droplets: np.ndarray,
    length_channel: float,
) -> np.ndarray:
    """
    Identify droplets that have been removed due to exceeding the channel length.

    This function computes a boolean mask indicating which droplets' vertical
    coordinate minus their characteristic length exceeds the channel length.
    Such droplets are considered removed from the flow.

    Parameters
    ----------
    zcoord_droplets : np.ndarray
        Array of droplet vertical positions (m).
    length_droplets : np.ndarray
        Array of characteristic lengths (m) for each droplet.
    length_channel : float
        Channel length threshold (m) for removal.

    Returns
    -------
    np.ndarray
        Boolean mask of the same shape as inputs, where True indicates that
        `zcoord_droplets[i] - length_droplets[i] > length_channel`, i.e., the
        droplet is removed.
    """
    # Compute removal criterion: position minus length > channel threshold
    mask_removed_water = (zcoord_droplets - length_droplets) > length_channel

    return mask_removed_water

    # water_removed = np.where(droplets[:, 4] - droplets[:, 12] > L)
    
    # # water_cond is only used for saving the data and it adds all properties of the
    # # droplets togehter, even if it is not a useful information
    # water_cond = np.sum(droplets[water_removed], 0) # new addition, track water removed
    # newmatrix = np.where(droplets[:, 4] - droplets[:, 12] < L)
    # droplets = droplets[newmatrix, :]
    # droplets = droplets[0, :, :] # Adjust the shape, why does it happen? -> Because np.where returns a tuple of arrays


def update_classification(
    state_droplets: np.ndarray,
    volume_droplets: np.ndarray,
    contact_angle_GDL: float,
    apparent_contact_angle: np.ndarray,
    xcoord_droplets: np.ndarray,
    ycoord_droplets: np.ndarray,
    radius_droplets: np.ndarray,
    height_droplets: np.ndarray,
    characteristic_length_droplets: np.ndarray,
    height_limit_slug: np.ndarray,
    flow_rate_droplets: np.ndarray,
    xmax: float,
    ymax: float,
    film_formation:bool,
    plug_formation:bool    
    ):
    """
    Update droplet classification through successive stages of emergence, isolation,
    side‑wall contact, corner deposition, capillary bridging, film formation, and plug flow.

    This function applies a pipeline of classification updates:
      1. **Emerging**: droplets with positive volume or below‐threshold contact angle.
      2. **Isolated**: emerging droplets with contact angle above `contact_angle_GDL`.
      3. **Side‑wall**: droplets touching east or west walls (x ± radius vs. `xmax`).
      4. **Corner**: droplets whose height exceeds `ymax`.
      5. **Capillary bridge**: droplets whose characteristic length exceeds `xmax`.
      6. **Film formation** (optional): candidates exceeding `height_limit_slug`.
      7. **Plug flow** (optional): film‐flow droplets exceeding 0.99·`ymax`.

    Parameters
    ----------
    state_droplets : np.ndarray
        1D array of integer state codes for each droplet.
    volume_droplets : np.ndarray
        1D array of droplet volumes.
    contact_angle_GDL : float
        Critical contact anglefor GDL reclassification.
    apparent_contact_angle : np.ndarray
        1D array of actual contact angles per droplet.
    xcoord_droplets : np.ndarray
        1D array of x‐positions of droplet centers.
    ycoord_droplets : np.ndarray
        1D array of y‐positions of droplet centers.
    radius_droplets : np.ndarray
        1D array of droplet radii.
    height_droplets : np.ndarray
        1D array of droplet heights above substrate.
    characteristic_length_droplets : np.ndarray
        1D array of characteristic lengths across droplets.
    height_limit_slug : np.ndarray
        1D array of slug‐limit height for film formation.
    flow_rate_droplets : np.ndarray
        1D array of droplet flow‐rates; may be zeroed on corner deposition.
    xmax : float
        Channel width; used for sidewall and capillary checks.
    ymax : float
        Channel height; used for corner and plug‐flow checks.
    film_formation : bool
        If True, perform film‐formation reclassification.
    plug_formation : bool
        If True, perform plug‐flow reclassification.

    Returns
    -------
    np.ndarray
        Updated 1D array of droplet state codes after all classification steps.
        Implicitly changes the values by in place modification.

    Notes
    -----
    - The underlying helper functions (`update_emerging_droplets`, etc.) are assumed
      to update only the state array and return any masks or modified states as needed.
    - This function modifies coordinate and flow‐rate arrays in place for side‑wall
      and corner steps; only the state array is returned.
    """
    # right now it updates the parameters implicitly
    new_state = update_emerging_droplets(state_droplets, volume_droplets, contact_angle_GDL, apparent_contact_angle)

    new_state = update_isolated_droplets(new_state, contact_angle_GDL, apparent_contact_angle)

    new_state, mask_east_wall, mask_west_wall = update_sidewall_droplets(new_state, xcoord_droplets, radius_droplets, xmax)
    # only for very hydrophillic walls
    # this can be changed here
    xcoord_droplets[mask_east_wall] = xmax
    ycoord_droplets[mask_east_wall] = 0.0

    xcoord_droplets[mask_west_wall] = 0.0
    ycoord_droplets[mask_west_wall] = 0.0

    new_state, mask_selection = update_corner_droplets(new_state, height_droplets, ymax)
    height_droplets[mask_selection] = ymax
    flow_rate_droplets[mask_selection] = 0.0

    new_state = update_capillary_bridge(new_state, characteristic_length_droplets, xmax)

    if film_formation:
        new_state = update_filmflow(new_state, height_droplets, height_limit_slug)

    if plug_formation:
        new_state = update_plugflow(new_state, height_droplets, ymax)

    # Question: Passing of values back? Currently is is passed by reference and modified inplace
    return new_state

def update_classification_droplets(droplets:Droplets, theta_GDL:float, channel:Channel, film_formation:bool, plug_formation:bool):

    new_state = update_classification(
        state_droplets=droplets.state,
        volume_droplets=droplets.volume,
        apparent_contact_angle=droplets.angle_apparent_contact,
        xcoord_droplets=droplets.xcoord,
        ycoord_droplets=droplets.ycoord,
        radius_droplets=droplets.radius,
        height_droplets=droplets.height,
        characteristic_length_droplets=droplets.characteristic_length,
        height_limit_slug=droplets.height_limit_slug,
        flow_rate_droplets=droplets.flow_rate,
        contact_angle_GDL=theta_GDL,
        xmax = channel.xmax,
        ymax = channel.ymax,
        film_formation=film_formation,
        plug_formation=plug_formation
    )

    droplets.state = np.copy(new_state)

    droplets.refresh()

    return droplets


def remove_droplets_from_channel(droplets:Droplets, channel:Channel):
    mask = select_removed_water(zcoord_droplets=droplets.zcoord,
                                length_droplets=droplets.length,
                                length_channel=channel.length)
    
    mask = np.invert(mask)
    droplets = droplets.select(mask)
    droplets.refresh()

    return droplets

