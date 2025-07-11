import numpy as np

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