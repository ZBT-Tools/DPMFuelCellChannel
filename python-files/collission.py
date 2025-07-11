import numpy as np
from scipy.sparse import coo_matrix, triu

# module for marking collission pairs and 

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




def collide_droplets(droplets, d1, d2, water_density, poresize, H):
    # Question: Initialising all values?
     # for all colliding droplets

    Dn = np.zeros((d1.shape[0], droplets.shape[1]))  # Preallocate Dn matrix

    for ik in range(d1.shape[0]):
        # Find the largest droplet between d1 and d2
        # try:
        # max_index = np.argmax([droplets[d1[ik], 0], droplets[d2[ik], 0]]) - 1
        # except Exception as e:
            # print(e)

        # Create dvolumes matrix
        dvolumes = np.array([
            [droplets[d1[ik], 2], droplets[d2[ik], 2]],
            [droplets[d1[ik], 3], droplets[d2[ik], 3]],
            [droplets[d1[ik], 4], droplets[d2[ik], 4]]
        ])

        # Initialize new droplet as a copy of the first droplet
        Dn[ik, :] = np.copy(droplets[d1[ik], :])

        # Volume balance
        Dn[ik, 0] = droplets[d1[ik], 0] + droplets[d2[ik], 0]

        # x, y, z position calculations
        Dn[ik, 2] = (droplets[d1[ik], 0] * water_density * droplets[d1[ik], 2] + droplets[d2[ik], 0] * water_density * droplets[d2[ik], 2]) / (Dn[ik, 0] * water_density)
        Dn[ik, 3] = (droplets[d1[ik], 0] * water_density * droplets[d1[ik], 3] + droplets[d2[ik], 0] * water_density * droplets[d2[ik], 3]) / (Dn[ik, 0] * water_density)
        Dn[ik, 4] = (droplets[d1[ik], 0] * water_density * droplets[d1[ik], 4] + droplets[d2[ik], 0] * water_density * droplets[d2[ik], 4]) / (Dn[ik, 0] * water_density)

        # Maximum values for specific columns
        Dn[ik, 5] = max(droplets[d1[ik], 5], droplets[d2[ik], 5])  # Classification
        Dn[ik, 6] = max(droplets[d1[ik], 6], droplets[d2[ik], 6])
        Dn[ik, 7] = max(droplets[d1[ik], 7], droplets[d2[ik], 7])
        # Dn[ik, 8] = max(D[d1[ik], 8], D[d2[ik], 8])  # Changed 16/06/2020
        Dn[ik, 8] = np.max(poresize)
        
        # Column 19 (matlab 20) balance (similar to x, y, z position)
        Dn[ik, 19] = (droplets[d1[ik], 0] * water_density * droplets[d1[ik], 19] + droplets[d2[ik], 0] * water_density * droplets[d2[ik], 19]) / (Dn[ik, 0] * water_density)
        
        # Set height
        Dn[ik, 10] = H / 2
        
        # Maximum value for column 27
        Dn[ik, 26] = max(droplets[d1[ik], 26], droplets[d2[ik], 26])

        # Kill connecting droplets and merge the new droplet
        droplets[d1[ik], :] = np.zeros(droplets.shape[1])  # Droplet 1 = 0
        droplets[d2[ik], :] = np.zeros(droplets.shape[1])  # Droplet 2 = 0

        # Replace any NaN values with 0
        droplets[np.isnan(droplets)] = 0
        # D =D[np.any(D != 0, axis=1), :]

        # Append the new droplet to D
        droplets = np.vstack([droplets, Dn[ik, :]])

    # D now contains the updated droplet data

    # if np.min(ik.shape) == 0:
    #     if ik == 0:
    if "Dn" in locals():
        del Dn
    if "dvolumes" in locals():
        del dvolumes
    if "coal" in locals():
        del coal
    if "d1" in locals() and "d2" in locals():
        del d1, d2
    if "s" in locals() and "G" in locals() and "K" in locals() and "ij" in locals() and "k" in locals():
        del s, G, K, ij, k
    # An der nachfolgenden Zeile vermute ich einen Bug
    mask = np.all([droplets[:,2] == 0.0, droplets[:,3] == 0.0, droplets[:,4] == 0.0], axis = 0)
    droplets[mask, :] = 0.0
    np.nan_to_num(droplets, copy=False)
    mask = np.any(droplets, axis = 1)
    droplets = droplets[mask, :]
    # D = D[D[:,1] != 0, :]

    return droplets