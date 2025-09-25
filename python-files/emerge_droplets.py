import numpy as np
from constants import *
from scipy.sparse import coo_matrix, triu
from scipy.spatial.distance import cdist
from pores import Pores
from Droplet import Droplets
from copy import deepcopy



def emerge_droplets(droplets:Droplets, pores:Pores, radius_emerging_droplet:float, initial_height_droplets:float, h_limit:float):
    """
    High-level routine to create new emerging droplets and add them to the population.

    This function finds pores that are not currently covered by existing droplets,
    creates emerging droplets at those pores (using `emerge_droplets_lowlevel`),
    sets per-droplet slug-height limits and topology state for the new droplets,
    appends the new droplets to the existing `droplets` container, refreshes
    derived fields, and returns the updated `Droplets` object.

    Parameters
    ----------
    droplets : Droplets
        Existing droplet container. Used to compute currently occupied pores and
        to assemble the final droplet population. This object is **not**
        modified in-place; a new `Droplets` instance (the updated population)
        is returned.
    pores : Pores
        Pore geometry container. `pores.radius_max` and the pore coordinates are
        used when deciding where emerging droplets may appear.
    radius_emerging_droplet : float
        Maximum radius (m) assigned to newly created emerging droplets.
    initial_height_droplets : float
        Initial height (m) assigned to newly created emerging droplets.
    h_limit : float
        Height limit (m) for slug formation applied to all newly created droplets
        (written into `height_limit_slug` for the emerging droplets).

    Returns
    -------
    Droplets
        A new `Droplets` object representing the updated droplet population that
        includes the newly emerged droplets. The returned object has had
        `refresh()` called so any derived arrays are up-to-date.

    Notes
    -----
    - This routine calls `emerge_droplets_lowlevel` to determine which pores are
      free and therefore eligible for droplet emergence.
    - The function sets the `state` of the newly created droplets to the global
      constant `TOPOLOGY_EMERGING`. Ensure `TOPOLOGY_EMERGING` is defined in the
      module scope.
    - The function modifies only the *new* Droplets object that it returns; the
      original `droplets` argument is left unmodified.
    - Debug prints may appear due to calls inside `emerge_droplets_lowlevel`.

    """
    radius_pore = pores.radius_max * np.ones(pores.number_pores)
    # print(f"Number droplets = {droplets.get_number_droplets()}")
    emerging_droplets = emerge_droplets_lowlevel(xcoord_droplets=droplets.xcoord,
                        ycoord_droplets=droplets.ycoord,
                        zcoord_droplets=droplets.zcoord, 
                        pores=pores,
                        state=droplets.state,
                        radius_pore=radius_pore,
                        radius_droplet=droplets.radius,
                        max_radius_droplet=radius_emerging_droplet,
                        initial_height=initial_height_droplets)
    
    # adjust the height limit of slug flow
    emerging_droplets.height_limit_slug[:] = h_limit
    # TODO Check if there is a unifying way to adjust the state of the droplets
    # within the constructor. This is only a temporary solution.
    emerging_droplets.state[:] = TOPOLOGY_EMERGING
    
    droplets = droplets + emerging_droplets
    droplets.refresh()

    return droplets

                                                 
def emerge_droplets_lowlevel(xcoord_droplets:np.ndarray,
                      ycoord_droplets:np.ndarray, 
                      zcoord_droplets:np.ndarray,
                      pores:Pores,
                      state:np.ndarray,
                      radius_pore:np.ndarray,
                      radius_droplet:np.ndarray,
                      max_radius_droplet:float,
                      initial_height:float):
    """
    Low-level routine that identifies free pores and creates new emerging droplets.

    The function computes the pairwise Euclidean distance matrix between pore
    centers and droplet centers, determines which pores are already covered by
    existing droplets (using radii comparisons), and returns a `Droplets`
    container holding newly-created droplets for every pore that is *not*
    covered. The created droplets use `max_radius_droplet` and `initial_height`
    as their initial geometry.

    Algorithm (high level)
    ----------------------
    1. Stack pore and droplet coordinates into Nx3 and Mx3 arrays.
    2. Compute the M×N (or N×M depending on orientation) Euclidean distance
       matrix using `scipy.spatial.distance.cdist`.
    3. For droplets whose `state < TOPOLOGY_EMERGING` (including ghost or
       emerging states in legacy code), set their distances in the matrix to 0
       (matching original implementation).
    4. Compute `sum_radii = radius_pore[:, None] + radius_droplet` (outer sum).
    5. A pore is considered covered if the distance to any droplet is strictly
       less than the corresponding `sum_radii`.
    6. Select pores with zero covers (not_covered_pores) and create new droplets
       at those pore positions via `Droplets.create_new_droplets(...)`.

    Parameters
    ----------
    xcoord_droplets, ycoord_droplets, zcoord_droplets : np.ndarray
        1-D arrays of length `M` containing droplet center coordinates (x, y, z)
        in consistent physical units (e.g., meters).
    pores : Pores
        Pores container with attributes `xcoord`, `ycoord`, `zcoord`, and
        selection API: `pores.select(mask)` returning a `Pores` object of the
        selected subset.
    state : np.ndarray
        1-D integer array of length `M` containing topology/state codes for each
        droplet. The global constant `TOPOLOGY_EMERGING` is used to decide which
        droplets are considered "emerging-like" for masking.
    radius_pore : np.ndarray
        1-D array of pore radii with length equal to `pores.number_pores`.
    radius_droplet : np.ndarray
        1-D array of droplet radii with length `M`.
    max_radius_droplet : float
        Maximum radius assigned to each newly created emerging droplet.
    initial_height : float
        Initial height assigned to each newly created emerging droplet.

    Returns
    -------
    Droplets
        A `Droplets` object containing the newly created emerging droplets
        positioned at the pores that are not covered by any existing droplet.
        The returned object is ready to be appended to the existing droplet
        population.

    Notes
    -----
    - The function uses `scipy.spatial.distance.cdist` to compute `dist_matrix`.
    - The behavior of setting `dist_matrix[:, idx_emerging] = 0.0` mirrors the
      legacy implementation and should be verified for correctness; it causes
      droplets with `state < TOPOLOGY_EMERGING` to be treated as having zero
      distance to all pores (thus increasing the chance that they cover pores).
    - Pore coverage uses strict inequality `dist < sum_radii` so exact-touching
      (dist == sum_radii) is not considered coverage.
    - `Droplets.create_new_droplets(pores_subset, max_radius, initial_height)`
      is assumed to be a classmethod/factory that constructs a `Droplets`
      instance from a `Pores` object.

    """
    
    coord_pores = np.stack((pores.xcoord, pores.ycoord, pores.zcoord), axis=1)
    coord_droplets = np.stack((xcoord_droplets, ycoord_droplets, zcoord_droplets), axis=1)
    dist_matrix = cdist(coord_pores, coord_droplets, metric='euclidean')
    mask = state < TOPOLOGY_EMERGING # this also includes ghost droplets with state 0 and emerging droplets with state 1
    idx_emerging = np.where(mask)[0]
    dist_matrix[:, idx_emerging] = 0.0 # this is not a bug, the original code does the same! -> Question to Lukas

    # vector replace for dr2
    sum_radii = radius_pore[:, None] + radius_droplet # broadcasted outer sum

    pore_cover = dist_matrix < sum_radii # with < we have the case, that emerging droplets cover the pore
    pore_cover = np.sum(pore_cover, axis=1)
    pore_mask = pore_cover < 1
    not_covered_pores = pores.select(pore_mask)

    droplets_emerging = Droplets.create_new_droplets(not_covered_pores, max_radius_droplet, initial_height )
    
    return droplets_emerging


    

    # set distance to zero for 

    # 1) compute distance to pores
    # 2) set distance to zero for emerging
    # 3) check if pores are not covered
    # 4) IF pore is not covered, then copy from original to emerged droplets
    # 5) apply temperature correction -> not needed if evaporation is disabled

# TODO Delete function, this is not used in the code
def collision_droplets(droplets:Droplets,
                       d1: np.ndarray, # list of indices for first droplet
                       d2: np.ndarray, # list of indices for second droplet
                       radius_pore:float,
                       channel_height:float):
    
    new_droplets = deepcopy(droplets.select(d1))
    droplet1 = droplets.select(d1)
    droplet2 = droplets.select(d2)
    # volume balance
    new_droplets.volume = droplet1.volume + droplet2.volume
    
    # new x, y, z, coordinates as weighted average
    # the water_density in the original code cancels out
    new_droplets.xcoord = (droplet1.volume * droplet1.xcoord + droplet2.volume * droplet2.xcoord) / (droplet1.volume + droplet2.volume)
    new_droplets.ycoord = (droplet1.volume * droplet1.ycoord + droplet2.volume * droplet2.ycoord) / (droplet1.volume + droplet2.volume)
    new_droplets.zcoord = (droplet1.volume * droplet1.zcoord + droplet2.volume * droplet2.zcoord) / (droplet1.volume + droplet2.volume)

    # determine new state
    new_droplets.state = np.maximum(droplet1.state, droplet2.state)

    # determine new radii
    new_droplets.radius = np.maximum(droplet1.radius, droplet2.radius)
    new_droplets.contact_radius = np.maximum(droplet1.contact_radius, droplet2.contact_radius)
    new_droplets.radius_pore = radius_pore * np.ones_like(new_droplets.radius_pore)

    # update velocity of droplet by weighted average
    new_droplets.velocity_droplets = (droplet1.volume * droplet1.velocity_droplets + droplet2.volume * droplet2.velocity_droplets) / (droplet1.volume + droplet2.volume)

    new_droplets.medial_axis = 0.5 * channel_height * np.ones_like(new_droplets.medial_axis)
    new_droplets.temperature_droplet = np.maximum(droplet1.temperature_droplet, droplet2.temperature_droplet)

    return new_droplets


    # 1) copy droplets of d1
    # 2) calculate new x,y,z coordinates

    # 3) compute maximum of state, radius and contact radius and poresize
    # 4) set height to half of channel height
    # 5) 



