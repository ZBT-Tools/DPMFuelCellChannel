import numpy as np
from scipy.sparse import coo_matrix, triu
from Droplet import Droplets
from channel import Channel
from copy import deepcopy

# module for marking collission pairs and collide droplets

# wrappper
def mark_coalescence_pairs_droplets(droplets:Droplets):
    """
    Wrapper that extracts per-droplet arrays from a `Droplets` instance and
    delegates to `mark_coalescence_pairs`.

    Parameters
    ----------
    droplets : Droplets
        Dataclass holding per-droplet arrays and helper methods.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Two 1-D integer arrays `(d1, d2)` of equal length containing the
        indices of droplet pairs (d1[i], d2[i]) that are marked for coalescence.
        If no coalescing pairs are found, both arrays are empty (shape `(0,)`).

    See Also
    --------
    mark_coalescence_pairs : Core routine computing pairwise coalescence.
    """
    return mark_coalescence_pairs(number_droplets=droplets.get_number_droplets(),
                                  xcoord_droplets=droplets.xcoord,
                                  ycoord_droplets=droplets.ycoord,
                                  zcoord_droplets=droplets.zcoord,
                                  radius_droplets=droplets.radius,
                                  state_droplets=droplets.state,
                                  length_droplets=droplets.length)

def mark_coalescence_pairs(number_droplets:int, 
                            xcoord_droplets:np.ndarray,
                            ycoord_droplets:np.ndarray,
                            zcoord_droplets:np.ndarray,
                            radius_droplets:np.ndarray,
                            state_droplets:np.ndarray,
                            length_droplets:np.ndarray):
    """
    Determine which unordered pairs of droplets are candidates for coalescence.

    The function constructs the strict upper-triangular index set of all
    unordered pairs (i < j), computes center-to-center distances `s` for every
    pair, computes the pairwise `sum_radii`, applies a special adjustment for
    film-flow topology (via `adjust_film_length`), and returns the indices of
    pairs for which `sum_radii > s` (i.e., geometric overlap).

    Notes
    -----
    - The pair enumeration is sorted in column-major (Matlab-like) order to
      reproduce behavior compatible with legacy implementations.
    - The special film-flow handling is delegated to `adjust_film_length`.
    - This routine is purely geometric: it only checks whether droplets are in
      contact by comparing distance and effective contact length.

    Parameters
    ----------
    number_droplets : int
        Total number of droplets.
    xcoord_droplets, ycoord_droplets, zcoord_droplets : np.ndarray
        1-D arrays of length `number_droplets` containing droplet center
        coordinates (x, y, z) respectively.
    radius_droplets : np.ndarray
        1-D array of droplet radii (same length).
    state_droplets : np.ndarray
        1-D array of integer state codes for each droplet (same length).
    length_droplets : np.ndarray
        1-D array of droplet length/extent measures (same length).

    Returns
    -------
    d1 : np.ndarray
        1-D integer array of indices for the first droplet in each coalescing pair.
    d2 : np.ndarray
        1-D integer array of indices for the second droplet in each coalescing pair.
        For each `t`, the pair `(d1[t], d2[t])` denotes a coalescing pair with
        `d1[t] < d2[t]`. Arrays have identical shape; may be empty.

    Raises
    ------
    ValueError
        If provided coordinate/radius/state/length arrays are not compatible with
        `number_droplets` (e.g., length mismatch).
    """
     # each droplet tracks all other droplets, build upper triangular matrix, not to self duplicate connection
    connectivity_matrix = np.ones((number_droplets, number_droplets))

    # remove self-connection from upper triangular matrix and make sparse matrix
    connectivity_matrix = triu(connectivity_matrix, k=1)  # k=1 removes the diagonal (self-connections)

    # Convert the upper triangular sparse matrix to coordinate format (coo_matrix)
    connectivity_matrix_sparse = coo_matrix(connectivity_matrix)

    # Access the row (i) and column (j) indices of the non-zero elements in the sparse matrix
    # Matlab has column major ordering, thus we have to adjust the indices according to it,
    # otherwise the connectivity matrix becomes different
    i, j = connectivity_matrix_sparse.row, connectivity_matrix.col
    # Sort indices in column-major order (Matlab-like order)
    sorted_indices = np.lexsort((i, j))  # Sort by column first, then row

    # Extract row indices in Matlab's find order
    row_indices = i[sorted_indices]
    col_indices = j[sorted_indices]
    # Create connectivity matrix
    ij = np.vstack((row_indices, col_indices)).T

    # Generate an array of indices for all potential connections
    k = np.arange(ij.shape[0])

    # The next step would be to determine the distance between centers of all droplets, depending on what your `D` array represents.
    squared_x_distance = (xcoord_droplets[ij[k,0]] - xcoord_droplets[ij[k,1]])**2 
    squared_y_distance = (ycoord_droplets[ij[k,0]] - ycoord_droplets[ij[k,1]])**2 
    squared_z_distance = (zcoord_droplets[ij[k,0]] - zcoord_droplets[ij[k,1]])**2

    s = np.sqrt(squared_x_distance + squared_y_distance + squared_z_distance)
    # np.set_printoptions(floatmode="unique", threshold=np.inf)
    # print(f"s  new: {np.array2string(s.flatten(),  separator=', ')}")
    # determine sum of radii
    sum_radii = radius_droplets[ij[k,0]] + radius_droplets[ij[k,1]]
    # special case for film flow because R is very large

    sum_radii = adjust_film_length(state_droplets=state_droplets,
                                   length_droplets=length_droplets,
                                   sum_radii=sum_radii,
                                   ij=ij,
                                   k=k)
   
    # mark pair for coalescence
    coalescence_pairs = np.argwhere(sum_radii > s)      # find row coordination for coalescing pair
    
    d1 = ij[coalescence_pairs[:, 0], 0]                # colescing pair d1
    d2 = ij[coalescence_pairs[:, 0], 1]                # coaelescing pair d2

    return d1, d2

def adjust_film_length(state_droplets, length_droplets, sum_radii, ij, k):
    """
    Adjust effective contact length for pairs where both droplets are in film-flow topology.

    For droplet pairs that are in the film-flow topology, the effective contact
    length used to determine overlap is replaced by half the sum of their
    `length_droplets` values:
        sum_radii[idx] = 0.5 * (length_i + length_j)

    Parameters
    ----------
    state_droplets : np.ndarray
        1-D integer array of droplet topology/state codes.
    length_droplets : np.ndarray
        1-D array containing droplet length measures (same indexing as `state_droplets`).
    sum_radii : np.ndarray
        1-D array of precomputed pairwise sums of radii (one entry per pair).
        Modified in-place and returned.
    ij : np.ndarray
        2-D integer array of shape (num_pairs, 2) with row/column indices for pairs:
        `ij[:,0]` are first indices, `ij[:,1]` are second indices.
    k : np.ndarray
        1-D integer index array indexing rows of `ij` (typically `np.arange(num_pairs)`).

    Returns
    -------
    np.ndarray
        The adjusted `sum_radii` array (same shape as input). Entries corresponding
        to film-flow pairs are replaced as described; other entries are untouched.

    Notes
    -----
    - The function currently hard-codes the film-flow topology id `TOPOLOGY_FILMFLOW = 6`.
      Consider moving topology constants to a shared module/config.
    - The mask checks whether **both** droplets in a pair are in film-flow.
    """
    # TODO move State to constants
    TOPOLOGY_FILMFLOW = 6
    mask = (state_droplets[ij[k,0]] == TOPOLOGY_FILMFLOW) & (state_droplets[ij[k,0]] == TOPOLOGY_FILMFLOW)
    indices_filmflow = np.where(mask)
    sum_radii[indices_filmflow] = 0.5 * (length_droplets[ij[indices_filmflow, 0]] + length_droplets[ij[indices_filmflow, 1]])

    return sum_radii


def collide_droplets(droplets:Droplets,
                       d1: np.ndarray, # list of indices for first droplet
                       d2: np.ndarray, # list of indices for second droplet
                       radius_pore:float,
                       channel:Channel):
    """
    Merge (collide) corresponding pairs of droplets and return an updated Droplets object.

    For each pair `(d1[i], d2[i])` the function:
      - removes the original droplets from the population,
      - creates a new droplet whose volume is the sum of the two volumes,
      - computes position and velocity as volume-weighted averages,
      - determines the new topological state as the elementwise maximum,
      - selects radii/contact radii as the maximum of the two,
      - sets `radius_pore` for the new droplet(s),
      - sets `medial_axis` to half the channel height,
      - sets `temperature_droplet` to the maximum of the two droplet temperatures,
      - returns a refreshed Droplets container with the new droplets added.

    Parameters
    ----------
    droplets : Droplets
        Original container of droplets.
    d1, d2 : np.ndarray
        1-D integer arrays of equal length specifying matching droplet indices to collide.
        For each `t`, droplets at indices `(d1[t], d2[t])` are merged into a single droplet.
    radius_pore : float
        Pore radius value to assign to the merged droplet(s).
    channel : Channel
        Channel geometry object used to compute `medial_axis` and bounds.

    Returns
    -------
    Droplets
        A new `Droplets` object representing the updated droplet population after
        performing the collisions. The returned object has had `refresh()` called
        (so derived arrays are recomputed) and any droplets located exactly at
        the origin `(xmin, ymin, zmin)` are removed.


    Notes
    -----
    - The function assumes `d1` and `d2` contain valid, non-overlapping indices; 
    if the same index appears multiple times, behavior depends on the 
    implementation of `Droplets.select` and the order of operations.
    - The routine uses `deepcopy` on a selected subset to create the merged 
    droplet; be mindful of memory usage for large numbers of collisions.
    - After collision the function removes any placeholders located exactly
      at `channel.xmin`, `channel.ymin`, `channel.zmin`.
    """

    # TODO Check what happens if there are no droplets to collide and if this can
    # lead to a shortcut

    # TODO Raise Error if indexes are wrong

    # TODO What is the reason for the removal of such droplets? This is inhereted
    # from the Matlab Implementation
    
    idx_droplets = np.arange(droplets.get_number_droplets())
    not_colliding_droplets = np.setdiff1d(idx_droplets, d1)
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

    new_droplets.medial_axis = 0.5 * channel.height * np.ones_like(new_droplets.medial_axis)
    new_droplets.temperature_droplet = np.maximum(droplet1.temperature_droplet, droplet2.temperature_droplet)

    droplets_new = droplets.select(not_colliding_droplets) + new_droplets

    mask = np.all([droplets_new.xcoord == channel.xmin, droplets_new.ycoord == channel.ymin, droplets_new.zcoord == channel.zmin], axis=0)
    mask = np.invert(mask)
    droplets_new = droplets_new.select(mask)
    droplets_new.refresh()

    return droplets_new