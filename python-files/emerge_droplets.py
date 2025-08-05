import numpy as np
from constants import *
from scipy.sparse import coo_matrix, triu
from scipy.spatial.distance import cdist


def emerge_droplets(droplets, pores_zcoord, pores_xcoord, pores_ycoord, poresize, original_droplets, maxdroplets):
    i_e = 0  # Initialize emergence index

    # Loop through all points in zp
    for i_p in range(pores_zcoord.shape[0]):
        # Calculate the distance between the current point and all droplets
        s2 = np.sqrt((pores_xcoord[i_p] - droplets[:, 2])**2 + (pores_ycoord[i_p] - droplets[:, 3])**2 + (pores_zcoord[i_p] - droplets[:, 4])**2)
        dr2 = droplets[:, 6] + poresize[i_p]
        
        # Set distances to 0 based on conditions
        s2[droplets[:, 5] == 1] = 0  # D(:,6)==1 in MATLAB becomes D[:,5]==1 in NumPy (0-indexing)
        s2[droplets[:, 5] == 0] = 0  # D(:,6)==0 in MATLAB becomes D[:,5]==0 in NumPy

        # Check which pores are covered
        pore_cover = s2 < dr2
        
        # If no droplets are covering the pore, add the droplet to D_emerge
        if np.sum(pore_cover) < 1:
            if i_e == 0:
                D_emerge = np.zeros_like(original_droplets)  # Initialize D_emerge if not initialized
            i_e += 1
            D_emerge = np.vstack([D_emerge, original_droplets[i_p, :]])
            # remove the zero rows
            D_emerge = D_emerge[~np.all(D_emerge == 0, axis=1), : ]
    # Append D_emerge to D if any droplets emerged
    if i_e > 0:
        droplets = np.vstack([droplets, D_emerge])

    # Check for divergence by comparing with maxdroplets
    if droplets.shape[0] > maxdroplets:
        print('Model has diverged, lower time step')
        #break # TODO: programm exit

    # Replace NaNs with 0
    droplets = np.nan_to_num(droplets)
    # TODO why is D an 3 dimensional Array now with only one entry in the first dimension? Fixed already
    #D = D[0, :, :]

    # Remove rows where all elements are zero
    # D = D[~np.all(D == 0, axis=1)]

    mask = np.any(droplets != 0, axis = 1)
    droplets = droplets[mask, :]

    # Record the time for this step
    # timetest[ic, 2] = time.time() - start_time

    # Apply temperature phase change correction for droplets with temperature < 273
    droplets[droplets[:, 26] < 273, 26] = original_droplets[0, 26]  # MATLAB indexing is adjusted for 0-based indexing in NumPy

    # Clear intermediate variables
    if "D_emerge" in globals():
        del D_emerge
    del pore_cover, dr2, s2

    return droplets

def emerge_droplets2(xcoord_droplets:np.ndarray,
                      ycoord_droplets:np.ndarray, 
                      zcoord_droplets:np.ndarray,
                      xcoord_pores:np.ndarray,
                      ycoord_pores:np.ndarray,
                      zcoord_pores:np.ndarray,
                      state:np.ndarray,
                      radius_pore:np.ndarray,
                      radius_droplet:np.ndarray):
    
    coord_pores = np.stack((xcoord_pores, ycoord_pores, zcoord_pores), axis=1)
    coord_droplets = np.stack((xcoord_droplets, ycoord_droplets, zcoord_droplets), axis=1)

    dist_matrix = cdist(coord_pores, coord_droplets, metric='euclidean')
    mask = state < TOPOLOGY_EMERGING # this also includes ghost droplets with state 0 and emerging droplets with state 1
    idx_emerging = np.where(mask)[0]
    dist_matrix[:, idx_emerging] = 0.0 # this is not a bug, the original code does the same! -> Question to Lukas

    # vector replace for dr2
    sum_radii = radius_pore[:, None] + radius_droplet # broadcasted outer sum

    pore_cover = dist_matrix < sum_radii

    # set distance to zero for 
    pass

    # 1) compute distance to pores
    # 2) set distance to zero for emerging
    # 3) check if pores are not covered
    # 4) IF pore is not covered, then copy from original to emerged droplets
    # 5) apply temperature correction

def collision_droplets():
    pass

def mark_coalescence_pairs2(xcoord, ycoord, zcoord, radius, length, state, number_droplets):
     # each droplet tracks all other droplets, build upper triangular matrix, not to self duplicate connection
    connectivity_matrix = np.ones((number_droplets, number_droplets))

    # remove self-connection from upper triangular matrix and make sparse matrix
    connectivity_matrix = triu(connectivity_matrix, k=1)  # k=1 removes the diagonal (self-connections)

    # Convert the upper triangular sparse matrix to coordinate format (coo_matrix)
    connectivity_matrix = coo_matrix(connectivity_matrix)

    # Access the row (i) and column (j) indices of the non-zero elements in the sparse matrix
    # Matlab has column major ordering, thus we have to adjust the indices according to it,
    # otherwise the connectivity matrix becomes different
    i, j = connectivity_matrix.row, connectivity_matrix.col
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

    s = np.sqrt((xcoord[ij[k,0]] - xcoord[ij[k,1]])**2 + (ycoord[ij[k,0]] - ycoord[ij[k,1]])**2 + (zcoord[ij[k,0]] - zcoord[ij[k,1]])**2)
    # determine sum of radii
    DR = radius[ij[k,0]] + radius[ij[k,1]]
    # special case for film flow because R is very large
    mask = (state[ij[k,0]] == TOPOLOGY_FILMFLOW ) & (state[ij[k,0]] == TOPOLOGY_FILMFLOW )
    film_index = np.where(mask) # Convert mask to indices
    DR[film_index] = 0.5 * (length[ij[film_index, 0]] + length[ij[film_index, 1]])

    # mark pair for coalescence
    coal = np.argwhere(DR > s)      # find row coordination for coalescing pair
    d1 = ij[coal[:, 0], 0]                # colescing pair d1
    d2 = ij[coal[:, 0], 1]                # coaelescing pair d2

    return d1, d2