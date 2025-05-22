import numpy as np
import typing
from scipy.sparse import coo_matrix, triu

def calc_timestep(courant, droplet_velocity, dtorig, dz, uin, drag_forces, adhesion_force):

    # adaptive time step
    adapt_t = courant * (0.001) / droplet_velocity  # D[:, 19]
    adapt_t = np.nan_to_num(adapt_t, posinf = dtorig)
    dt = np.asarray([np.min(adapt_t)])
    
    # NR: What does this condition?y
    # np.nanmax is used, since the max function in matlab ignores nan at zero divide exception
    if np.nanmax(drag_forces / adhesion_force) > 0.999: # D[:, 22] / D[:, 23] 
        dt2 = np.asarray([1e-3])

    if "dt2" not in vars():
        dt2 = dtorig

    dt2 = np.asarray([dt2])
    if np.isclose(dt2[0], 0.0):
        dt2[0] = dtorig
    #dt2[dt2 == 0] = dtorig  # This can be a BUG, since it compares directly with 0
    dt3 = 0.5 * dz / uin    # new addition for transport
    
    dt3 = 0.0                 # remove if transport not needed
    dt3 = np.asarray([dt3])
    if dt3 == 0:
        dt3 = dtorig
    # dt3[dt3 == 0] = dtorig
    dt = min(dt, dt2, dt3)
    dt2 = 0.0

    #dt = 1e-3
    #dt = 1e-4  # activate to set timestep
    
    dt = np.reshape(dt, (1,1))

    return dt

def perform_transport(Cw, Co2, V_air, dt, u_a, Dh2o, dz, Do2, W, H, current_density, T, Tin, Cwin, Oin, Ps, Cz, V_air_in, P):
    # This is in the standard set up not used
            # transport of water vapour explicit
            Cwn = Cw
            Tn = T
            Co2n = np.copy(Co2)
            V_airn = V_air # unnecessary variable, can be deleted
            i = np.arange(start=1, stop=Cz.size-1, step=1)
            # Cw[:, i] = Cwn[:, i] + dt * ((u_a[:, i-1] * Cwn[:, i-1] - u_a[:, i] * Cwn[:, i]) / dz) + dt * (Dh2o[:,i] * ((Cwn[:, i-1] - 2*Cwn[:, i] + Cwn[:, i+1]) / dz**2))
            Cw[i] = Cwn[i] + dt * ((u_a[i-1] * Cwn[i-1] - u_a[i] * Cwn[i]) / dz) + dt * (Dh2o[i] * ((Cwn[i-1] - 2*Cwn[i] + Cwn[i+1]) / dz**2))

            # Transport of temperature
            # TODO

            # Transport of Oxygen
            # Co2[:,i] = Co2n[:, i] + dt * ((u_a[:, i-1] * Co2n[:, i-1] - u_a[:, i] * Co2n[:, i] / dz) + dt * (Do2 * (Co2n[:, i-1] - 2 * Co2n[:, i] + Co2n[:, i+1] / dz**2))) - dt * (((current_density * W * dz) / (4 * 96487)) / (H * W *dz))
            Co2[i] = Co2n[i] + dt * ((u_a[i-1] * Co2n[i-1] - u_a[i] * Co2n[i]) / dz) + dt * (Do2 * (Co2n[i-1] - 2 * Co2n[i] + Co2n[i+1]) / dz**2) - dt * (((current_density * W * dz) / (4 * 96487)) / (H * W *dz))

            # Droplet temperatuer update D[:, 27] = Td

            # Boundary condition update
            T[0] = Tin
            # T[:,0] = Tn[:,0] + dt * ((uin * Tin - u_a[:,0] * Tn[:,0]) / dz) - alphag[:,0] * ((Tin - 2*Tn[:,0] + Tn[:, 1]) / dz**2) * dt
            # T[:,-1] = Tn[:, -1] + dt * ((u_a[:, -2] * Tn[:, -2] - u_a[:, -1] * Tn[:, -1]) / dz) - alphag[:, -1] * (( Tn[:, -2] - 2 * Tn[:, -1] + Tn[:, -1]) / dz**2) * dt
            T[-1] = T[-2]

            # water vapour
            Cw[0] = Cwin
            # TODO Insert intended out commented lines which do not make any sense

            Cw[ -1] = Cwn[-2]
            # Cw[:, -1] = Cwn[:, -1] + dt * ((u_a[:, -2] * Cwn[:, -2] - u_a[:, -1] * Cwn[:, -1] / dz) - dt * (Dh2o[:, -1] * ((Cwn[:, -2] - 2* Cwn[:, -1] + Cwn[:, -1]) / dz**2)) 

            # oxygen concentration
            # Co2n[:, 0] + dt * ((uin * oin - u_a[:, 0] * Co2n[:,0] / dz) - dt *(Do2 * ((Oin -2 * Co2n[:,0] + Co2n[:, 1]) / dz**2) - dt * (((current_density * W * dz) / (4 * 96487) / (H * W *dz)) # missing brackets
            Co2[0] = Oin
            # Co2[:, 0] = Co2n[:, 0] + 2 dt * ((uin * Oin - u_a[:, 0] * Co2n[:, 0]) / dz) - dt * Do2 * (( Oin - 2 * Co2n[:, 0] + Co2n[:, 1]) / dz**2) - dt * (((current_density * W * dz) / (4 * 96487)) / (H * W * dz))
            
            Co2[-1] = Co2n[-2]
            # Co2[:, -1] = Co2n[:, -1] + dt * ((u_a[:, -2] * Co2n[:, -2] - u_a[:, -1] * Co2n[:, -1] / dz) - dt * Do2 * ((Co2n[:, -2] - 2 * Co2n[:, -1] + Co2n[:, -1]) / dz**2) - dt * (((current_density * W * dz) / (4 * 96487)) / (H * W *dz)

            # volume balance
            i = np.arange(1, Cz.size-1, step=1)
            V_air[0] = V_air[0] + V_air_in - V_air[1] - dt * (((current_density * W * dz) / (4 * 96387)) * (8.314 * T[0] / P[0]))
            V_air[ i] = V_air[i] + V_air[i-1] - V_air[i+1] - dt * (((current_density * W * dz) / (4 * 96487)) * (8.314 * T[i] / P[i]))

            V_air[-1] = V_air[-1] + V_air[-2] - V_air[-1] - dt * (((current_density * W * dz) / (4 * 96487 )) * (8.314 * T[-1] / P[-1]))

            uaprox = V_air / (H * W)
            # Ps = Psat(T)
            RH = (Cw * 8.314 * T) / Ps

            return RH
        # end of the if condition Transport == 1

def update_water_flow_rate(number_droplets, droplet_radius, droplet_zcoord, droplet_xcoord, droplet_ycoord, zp, xp, yp, poresize, volume_flow_water_pore, flow_rate):
    for i in np.arange(0, number_droplets):
        # improve speed algorithm
        # TODO insert commented lines

        distance_compare = droplet_radius[i] + (poresize) > np.sqrt((droplet_zcoord[i] - zp)**2 + (droplet_xcoord[i] - xp)**2 + (droplet_ycoord[i]- yp)**2)
        flow_rate[i] = np.sum(distance_compare) * volume_flow_water_pore

        if droplet_zcoord[i] == 1:
            flow_rate[i] = volume_flow_water_pore

        if droplet_zcoord[i] == 0:
            flow_rate[i] = volume_flow_water_pore

    return flow_rate

def inject_volume(droplets, dt):
      droplets[:, 0] = droplets[:, 0] + ((droplets[:,1] - droplets[:, 18]) * dt)
      droplets = droplets[ droplets[:, 0] > 0, :]

      return droplets

def balance_momentum(drag_force, adhesion_force, droplet_volume, density_water, dt, droplet_velocity, indices_plugflow, uin, droplets_zcoord):
    # dvdt = np.maximum((D[:, 22] - D[:, 23]) / (D[:, 0] * rhow), 0) 
    # D[:, 19]  droplet velocity
    dvdt = np.maximum((drag_force - adhesion_force) / (droplet_volume * density_water), 0)  # acceleration update
    # move = D[: 19] > 0
    # dcdt[move] = ((D[move, 22], D[move, 23]) / (D[move, 1] * rhow)

    #D[:, 19] = D[:, 19] + (dvdt * dt)                   # velocity update
    droplet_velocity = droplet_velocity + dvdt * dt
    # D[D[:, 19] < 0, 19] = 0                             # ensure no negative velocity
    # droplet_velocity = np.maximum(droplet_velocity, 0)
    droplet_velocity[droplet_velocity < 0] = 0
    # TODO insert commented lines


    droplet_velocity = np.where(indices_plugflow, uin * np.ones_like(droplet_velocity), droplet_velocity)
    # droplet_velocity[indices_plugflow] = uin
    # D[(D[:, 5] == 7), 19] = uin
    droplet_velocity[droplet_velocity > uin] = uin
    # D[D[:, 19] > uin, 19] = uin
    # D[:, 4] = D[:, 4] + D[:, 19] * dt                     # z position update
    droplets_zcoord = droplets_zcoord + droplet_velocity * dt

    return droplet_velocity, droplets_zcoord

def update_classification(droplets, theta_GDL, W, H, L, plug_formation, film_formation):
     ## ========== After water injection, update classifications ==========
    
        # Hier wird eine Fall Unterscheidung gemacht

        # class 0 - ghost      
        # D[D[:, 5] == 0, 6] == Rpmax
        
        # class 1 - emerging
        mask1 = droplets[:, 0] > 0 
        mask2 = droplets[:, 5] == 0
        mask = mask1 & mask2
        droplets[mask, 5] = 1 # finds all droplets with volume and assigns as amerging (1)
        # D[D[:,0] > 0 & D[:, 5]== 0, 5] = 1             

        mask1 = droplets[:, 5] == 2
        mask2 = droplets[:, 24] < theta_GDL
        mask = mask1 & mask2  
        droplets[mask, 5] = 1
        # D[D[:,5] == 2 & D[:, 24] < theta_GDL, 5] = 1
        # D[D[:,5] == 1, 6] = Rpmax

        # class 2 - isolated
        mask1 = droplets[:, 5] == 1
        mask2 = droplets[:, 24] > theta_GDL
        mask = mask1 & mask2
        droplets[mask, 6] = 2       # finds all emerging droplets and assigns isolated if constant angle regime (2)

        # clas 3 - side wall (west)
        mask1 = droplets[:, 5] < 3
        mask2 = (droplets[:, 2] - droplets[:, 6]) < 0
        r3find_minus = mask1 & mask2
        #r3find_minus = np.where((D[:, 5] < 3) & ((D[:, 2] - D[:, 6]) < 0))[0] # finds droplets in class less than 3 and that have a radius that touches the left wall
        droplets[r3find_minus, 5] = 3                   # assign classification 3
        droplets[r3find_minus, 2] = 0                   # x position is left wall
        droplets[r3find_minus, 3] = 0                   # y position is zero

        # class 3 - side wall (east)
        mask1 = droplets[:, 5] < 3
        mask2 = (droplets[:, 2] + droplets[:, 6]) > W
        r3find_plus = mask1 & mask2
        #r3find_plus = np.where(D[:, 5] < 3 & (D[:, 2] + D[:, 6]) > W)   # finds droplets in class less than 3 and that have a radius that touches the right wall
        droplets[r3find_plus, 5] = 3                   # assign classfification 3
        droplets[r3find_plus, 2] = W                   # x position is left wall
        droplets[r3find_plus, 3] = 0                   # y position is zero


        # class 4 - corner droplet (north)
        mask1 = droplets[:, 5] < 4
        mask2 = droplets[:, 9] > H
        r4find = mask1 & mask2
        # r4find = np.where( D[:, 5] < 4 & D[:, 9] > H) # find droplets class less than 4 and also greater than the height of channel
        droplets[r4find, 5] = 4
        droplets[r4find, 3] = H
        droplets[r4find, 1] = 0

        # class 5 - truncated capillary bridge
        mask1 = droplets[:, 5] < 5
        mask2 = droplets[:, 11] > W
        r5find = mask1 & mask2
        # r5find = np.where( D[:, 5] < 5 & D[:, 11] > W) # find droplets class less than 5 and where Lc (length across width) is greater than the channel width
        droplets[r5find, 5] = 5


        if film_formation == 1:
            mask1 = droplets[:, 5] == 5
            mask2 = droplets[:, 9] > droplets[:, 25]
            r6find = mask1 & mask2
            # r6find = np.where(D[:,5] == 5 & D[:, 9] > D[:, 25])
            droplets[r6find, 5] = 6

        if plug_formation == 1:
            # class 6 plug flow
            mask1 = droplets[:, 5] == 6
            mask2 = droplets[:, 9] > 0.99 * H
            r7find = mask1 & mask2
            # r7find = np.where(D[:, 5] == 6 & D[:, 9] > (0.99 * H))
            droplets[r7find, 5] = 7
            mask1 = droplets[:, 5] == 7
            mask2 = droplets[:, 9] < H
            r5find2 = mask1 & mask2
            # r5find2 = np.where(D[:,5] == 7 & D[:, 9] < H)
            droplets[r5find2, 5] = 5

        water_removed = np.where(droplets[:, 4] - droplets[:, 12] > L)
        water_cond = np.sum(droplets[water_removed], 0) # new addition, track water removed
        newmatrix = np.where(droplets[:, 4] - droplets[:, 12] < L)
        droplets = droplets[newmatrix, :]
        droplets = droplets[0, :, :] # Adjust the shape, why does it happen? -> Because np.where returns a tuple of arrays

        return droplets, water_cond

def mark_coalescence_pairs(number_droplets:int, droplets):
     # each droplet tracks all other droplets, build upper triangular matrix, not to self duplicate connection
    G = np.ones((number_droplets, number_droplets))

    # remove self-connection from upper triangular matrix and make sparse matrix
    K = triu(G, k=1)  # k=1 removes the diagonal (self-connections)

    # Convert the upper triangular sparse matrix to coordinate format (coo_matrix)
    K_sparse = coo_matrix(K)

    # Access the row (i) and column (j) indices of the non-zero elements in the sparse matrix
    # Matlab has column major ordering, thus we have to adjust the indices according to it,
    # otherwise the connectivity matrix becomes different
    i, j = K_sparse.row, K_sparse.col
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

    s = np.sqrt((droplets[ij[k,0], 2] - droplets[ij[k,1], 2])**2 + (droplets[ij[k,0], 3] - droplets[ij[k,1], 3])**2 + (droplets[ij[k,0], 4] - droplets[ij[k,1], 4])**2)
    # determine sum of radii
    DR = droplets[ij[k,0], 6] + droplets[ij[k,1], 6]
    # special case for film flow because R is very large
    mask = (droplets[ij[k,0], 5] == 6) & (droplets[ij[k,0], 6] == 6)
    film_index = np.where(mask) # Why is here a double logical?
    DR[film_index] = (droplets[ij[film_index, 0], 12] / 2) + (droplets[ij[film_index, 1], 12]/2)

    # mark pair for coalescence
    coal = np.argwhere(DR > s)      # find row coordination for coalescing pair
    d1 = ij[coal[:, 0], 0]                # colescing pair d1
    d2 = ij[coal[:, 0], 1]                # coaelescing pair d2
    ik = 0

    return d1, d2

def collide_droplets(droplets, d1, d2, water_density, poresize, H):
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

def split_droplets(droplets):
    # create Droplet Classes
    D0 = np.where(droplets[:, 5] == 0)[0]         # Find all droplets that use equation 0
    D1 = np.where(droplets[:, 5] == 1)[0]         # Find all droplets that use stage 1
    D2 = np.where(droplets[:, 5] == 2)[0]         # Find all droplets that use stage 2
    D3 = np.where(droplets[:, 5] == 3)[0]         # Find all droplets that use stage 3
    D4 = np.where(droplets[:, 5] == 4)[0]         # Find all droplets that use stage 4
    D5 = np.where(droplets[:, 5] == 5)[0]         # Find all droplets that use stage 5
    D6 = np.where(droplets[:, 5] == 6)[0]         # Find all droplets that use stage 6
    D7 = np.where(droplets[:, 5] == 7)[0]         # Find all droplets that use stage 7

    # Separate Droplets based on class
    F0 = np.copy(droplets[D0])
    F1 = np.copy(droplets[D1])
    F2 = np.copy(droplets[D2])
    F3 = np.copy(droplets[D3])
    F4 = np.copy(droplets[D4])
    F5 = np.copy(droplets[D5])
    F6 = np.copy(droplets[D6])
    F7 = np.copy(droplets[D7])

    return F0, F1, F2, F3, F4, F5, F6, F7