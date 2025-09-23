import numpy as np
from scipy.sparse import coo_matrix, triu
from Droplet import Droplets
from channel import Channel
from copy import deepcopy

# module for marking collission pairs and collide droplets

# wrappper
def mark_coalescence_pairs_droplets(droplets:Droplets):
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
    # TODO move State to a global accessible point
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
    
    # return droplets only if no droplets collide
    # if d1.size == 0 or d2.size == 0:
    #     return droplets
    
    idx_droplets = np.arange(droplets.get_number_droplets())
    not_colliding_droplets = np.setdiff1d(idx_droplets, d1)
    new_droplets = deepcopy(droplets.select(d1))
    
    droplet1 = droplets.select(d1)
    droplet2 = droplets.select(d2)
    print(f"droplet2 for collision: {droplet2}")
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