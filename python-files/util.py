import numpy as np
import typing
from scipy.sparse import coo_matrix, triu
import matplotlib.pyplot as plt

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

def update_emerging_droplets(F1, D1, H, theta_GDL):
    # Equation V = np.pi * h / 6 * (3 *rc**2 + h**2) ... We know rc and V -> h and theta
    # height [:, 9]
    # radius of curvature [:, 7]
    # radius of pore [:, 8]
    # theta_app [:, 24]
    # droplet radius [:, 6] used for coalescence

    holde = F1[:, 9] # h
    h1 = F1[:, 9] # h
    hnew = holde + 10000

    f1_error = 1e-9
    F1_1 = lambda rpore, h, Vd: h**3 + 3 * (rpore**2) * h - 6 * Vd / np.pi # Equation stage 1
    F1_J = lambda rpore, h: 3*h**2 + 3 * rpore**2 # Jacobian for stage 1
    F1_R = lambda Vd, h: (((3*Vd) / (np.pi * h**2)) + h) / 3 # radius as a function of height
    F1_Ac = lambda R, theta_1c: (R**2 / 2) * (theta_1c - np.sin(theta_1c)) # cross section area
    F1_As = lambda R, h: 2 * np.pi * R * h              # surface area
    F1_Ac_90 = lambda R, theta_app: np.pi * R**2 - ((R**2 / 2) * ((2 * (np.pi - theta_app)) - np.sin(2 * (np.pi - theta_app))))

    while np.sqrt(np.abs(np.transpose(holde-hnew) @ (holde-hnew))) > 1e-9:
        # solving the height equation using the newton method
        hnew = h1 - np.linalg.solve(F1_J(F1[:, 8], h1) * np.eye(D1.size), F1_1(F1[:, 8], h1, F1[:, 0]))
        holde = h1
        h1 = hnew
    # end of while loop

    F1[:, 9] = hnew                     # update height
    F1[:, 7] = F1_R(F1[:, 0], F1[:, 9])  # update radius of curvature


    # Find the indices where the radius is greater than the height
    b90 = np.where(F1[:, 9] - F1[:, 7] < 0)[0]  # Indexing adjusted for 0-based index (MATLAB uses 1-based indexing)
    a90 = np.where(F1[:, 9] - F1[:, 7] > 0)[0]

    # Compute the apparent contact angle
    F1[b90, 24] = np.real(np.arcsin(F1[b90, 8] / F1[b90, 7]))

    # Compute the cross-section area using the function F1_Ac
    F1[b90, 14] = F1_Ac(F1[b90, 7], 2 * F1[b90, 24])

    # Compute the surface area using the function F1_As
    F1[b90, 13] = F1_As(F1[b90, 7], F1[b90, 9])

    # Set the radius of curvature equal to rpore for plotting
    F1[b90, 6] = F1[b90, 8]

    F1[a90, 24] = np.pi - np.real(np.arcsin(F1[a90, 8] / F1[a90, 7]))  # apparent contact angle
    F1[a90, 14] = F1_Ac_90(F1[a90, 7], F1[a90, 24])                    # cross section area
    F1[a90, 13] = F1_As(F1[a90, 7], F1[a90, 9])                        # surface area
    F1[a90, 6] = F1[a90, 7]                                            # radius of curvature used for plotting

    r2find = np.where(F1[:, 24] > theta_GDL)[0]                        # find indices where F1(:,25) > theta_GDL
    F1[r2find, 5] = 2                                                  # set F1(:,6) to 2 at these indices
    # Outcommented line
    # F[:, 3] = F1[:, 9] - F1[:, 6]
    # Update y position (new method, updating radius)
    F1[:, 3] = F1[:, 9] - F1[:, 7]                                     

    # Medial axis y location update
    F1[:, 10] = (H - F1[:, 9]) / 2                                    

    # Length of droplet in z direction
    F1[:, 12] = 2 * F1[:, 6]                                          

    # Surface area GDL coverage
    F1[:, 16] = np.pi * (F1[:, 6])**2                                 

    # Adhesion length
    F1[:, 15] = F1[:, 8]                                              

    # Liquid-solid shear area
    F1[:, 17] = np.pi * F1[:, 8]**2                                    
    # end of the loop

    return F1

def update_F2(F2, theta_GDL, H):
     # Analytical Geometry equation for R as function of V
    # (V = 4/3 * np.pi * R**3 + (2 + np.cos(theta)(1-np.cos(theta))**2
    # Finding Radius of Curvature

    F1_As = lambda R, h: 2 * np.pi * R * h              # surface area
    F1_Ac_90 = lambda R, theta_app: np.pi * R**2 - ((R**2 / 2) * ((2 * (np.pi - theta_app)) - np.sin(2 * (np.pi - theta_app))))

    # New radius of curvature found by analytical geometric equation 2
    Rnew = (F2[:, 0] / ((4/3) * np.pi - (np.pi/3) * ((2 + np.cos(np.pi - theta_GDL)) * ((1 - np.cos(np.pi - theta_GDL))**2))))**(1/3)

    F2[:, 7] = Rnew                                 # Radius of Curvature
    F2[:, 8] = F2[:, 7] * np.sin(np.pi - theta_GDL) # Rpore (also known as Rcontact)
    F2[:, 9] = F2[:, 7] * (1 - np.cos(theta_GDL))   # Height of droplet
    F2[:, 14] = F1_Ac_90(F2[:, 7], F2[:, 24])       # Cross-sectional area of droplet
    F2[:, 13] = F1_As(F2[:, 7], F2[:, 9])           # Surface area
    F2[:, 6] = F2[:, 7]                             # R for plotting and coalescence
    F2[:, 3] = F2[:, 9] - F2[:, 6]                  # y position
    F2[:, 10] = (H - F2[:, 9]) / 2                  # Medial axis b
    F2[:, 12] = 2 * F2[:, 6]                        # Length of droplet along channel z
    F2[:, 16] = (F2[:, 8])**2 * np.pi               # Area coverage of droplet (need to update this)
    F2[:, 15] = F2[:, 8]                            # Adhesion length
    F2[:, 17] = np.pi * F2[:, 8]**2                 # Liquid-solid shear area

    # Conditional update based on theta_GDL
    if theta_GDL < (np.pi / 2):
        F2[:, 6] = F2[:, 8]
# end of if condition

    if "Rnew" in globals():
        del Rnew

    return F2

def update_F3(F3, theta_wall, theta_GDL, W, xmin, xmax, ymin):
    alpha_wall = (np.pi / 2) - theta_wall
    alpha_GDL = theta_GDL - np.pi / 2
    theta_c = 2 * (np.pi - theta_GDL)

    if theta_GDL < np.pi / 2:
        theta_c = theta_GDL

    theta_c_total = theta_wall + alpha_GDL
    a3 = 2 - (3 * np.sin(alpha_wall)) + np.sin(alpha_wall)**3
    #a3 = 2 - (3 * np.sin(theta_wall)) + np.sin(theta_wall)**3
    #b3 = 1 - (theta_c - np.sin(theta_c))/2
    b3 = 1 - (theta_c - np.sin(theta_c)) / (2 * np.pi)
    #c3 = a3 * b3
    c3 = np.pi * (a3 * b3)

    # New Radius of curvature
    Rnew3 = (3 * F3[:,0] / c3)**(1/3)

    x31 = Rnew3 * np.sin(alpha_wall)
    x32 = Rnew3 - x31
    x33 = Rnew3 * np.sin(alpha_GDL)
    x34 = (Rnew3**2 - x31**2)**(0.5)
    x35 = (((x33 / np.tan(alpha_GDL)) - x31) / (1 - np.cos(theta_wall)))

    # Define anonymous functions
    F3_Ac = lambda R, theta_c_total, x5, x3, x4: ((R**2) / 2) * (theta_c_total - np.sin(theta_c_total)) + (x5 * (x3 + x4) / 2)
    F3_As = lambda R, theta_c, x2: 2 * np.pi * R * x2 * (1 - (theta_c - np.sin(theta_c)) / 2)

    # Update matrix F3 using the functions and other operations
    F3[:, 7] = Rnew3                                         # Radius of Curvature
    F3[:, 8] = x34                                           # Rpore (also known as Rcontact)
    F3[:, 15] = x34 + x33 + (F3[:, 7] - x31)                 # Adhesion length
    F3[:, 9] = x33 + x34                                     # Height of droplet
    F3[:, 14] = F3_Ac(Rnew3, theta_c_total, x35, x33, x34)   # Cross-sectional area of droplet
    F3[:, 13] = F3_As(Rnew3, theta_c, x32)                   # Surface area
    F3[:, 6] = F3[:, 7]                                      # R for coalescence and plotting
    F3[:, 10] = (W - x32) / 2                                # Medial axis b
    F3[:, 12] = F3[:, 7]                                     # Length along channel z

    # Ratio of contact angles to determine the bottom length
    F3[:, 16] = ((((x33 / np.tan(alpha_GDL)) - x31) / (1 - np.cos(theta_wall)))**2 / 2) * (2 * theta_wall - np.sin(2 * theta_wall))
    F3[:, 17] = np.pi * (x34**2)                             # Liquid solid shear area

    # Determine x and y location of droplets
    x3min = np.where(F3[:, 2] < (W / 2))[0]                  # For droplets at xmin wall
    x3max = np.where(F3[:, 2] > (W / 2))[0]                  # For droplets at xmax wall

    # Update x positions based on the conditions
    F3[x3min, 2] = xmin - x31[x3min]
    F3[x3max, 2] = xmax + x31[x3max]

    # Update y positions
    y3min = np.where(F3[:, 3] == ymin)[0]                   # Floating Point Ar. BUG possible due to ==
    F3[y3min, 3] = ymin + x33[y3min]
    F3[:, 3] = F3[:, 9] - x34                                # Update y position

    return F3

def update_F4(F4, theta_wall, W, ymax, xmin, xmax):
    alpha_4 = 0.5 * np.pi - theta_wall
    alpha_42 = theta_wall - 0.25 * np.pi                    # used to calculate cross section
    a4 = 2 - 3 * np.sin(alpha_4) + np.sin(alpha_4)**3
    b4 = 2 * theta_wall - np.sin(2 * theta_wall)
    c4 = 2 * b4

    # Define anonymous functions
    F4_As = lambda R, alpha, theta_wall: 2 * np.pi * (R**2) * (1 - np.sin(alpha)) * (2 * theta_wall - np.sin(2 * theta_wall)) # surface area
    # need to fix this cross section equation
    # NR: WHY??? Where's the error? Why does it say on the next line to be fixed?
    F4_Ac = lambda R, x42: (x42**2) / 2 + (R**2) / 2 * (2 * alpha_42 - np.sin(2 * alpha_42))

    # Calculations
    Rnew4 = (6 * F4[:, 0] / (a4 * b4))**(1/3)
    x41 = Rnew4 * np.sin(alpha_4)
    x42 = Rnew4 - x41

    # Update F4 array
    F4[:, 7] = Rnew4                                       # Radius of Curvature
    F4[:, 8] = F4[:, 7] * (1 - np.sin(alpha_4))            # Rpore (also known as Rcontact)
    F4[:, 14] = F4_Ac(F4[:, 7], x42)                       # Cross section area
    F4[:, 13] = F4_As(F4[:, 7], alpha_4, theta_wall)       # Surface area
    F4[:, 6] = Rnew4                                       # R for coalescence and plotting
    F4[:, 11] = x42                                        # Length in x direction Lc
    F4[:, 10] = (W - x42) / 2                              # Medial axis b (updated)
    F4[:, 12] = 2 * Rnew4 * np.sin(theta_wall)             # Length in channel z direction
    F4[:, 16] = 0                                          # No GDL surface coverage for corner droplets
    F4[:, 3] = ymax + x41                                  # New y position
    F4[:, 15] = x42 * 2                                    # Adhesion length
    F4[:, 17] = 2 * np.pi * (F4[:, 7]**2) * (theta_wall / np.pi)  # May need to change

    # Logical indexing for x-position update
    x4min = np.where(F4[:, 2] < (W / 2))[0]
    x4max = np.where(F4[:, 2] > (W / 2))[0]

    # Update x positions
    F4[x4min, 2] = xmin - x41[x4min]
    F4[x4max, 2] = xmax + x41[x4max]

    return F4

def update_F5(F5, W, theta_wall, H):
    #  del z51
    # Calculations
    V5 = F5[:, 0]
    z51 = (W / 2) / np.cos(theta_wall) * (1 - np.cos((np.pi / 2) - theta_wall))
    R51 = (W / 2) / np.cos(theta_wall)  # Equivalent to sec(theta_wall)
    theta_51 = np.pi - (2 * theta_wall)
    theta_52 = theta_wall * 2

    phi_51 = (R51**2) * (theta_51 - np.sin(theta_51)) / (2 * z51 * W)
    phi_52 = (theta_52 - np.sin(theta_52)) / (2 * np.pi)

    a5 = phi_52 * W * np.pi
    b5 = -2 * phi_52 * W * np.pi * phi_51 * z51
    c5 = phi_52 * W * np.pi * phi_51 * (z51**2) - V5

    R52 = (b5 + np.sqrt(b5**2 - 4 * a5 * c5)) / (2 * a5)
    R53 = R52 - z51
    h5 = R52 * (1 - np.cos(theta_wall))
    h53 = R53 * (1 - np.cos(theta_wall))

    # New section
    h5b = h53 - H
    h5b[h5b < 0] = 0
    c5b = 2 * R52 * np.sin(np.arccos(1 - (h5b / R52)))
    c5b[c5b < 0] = 0

    # Update F5 array
    F5[:, 7] = R52                            # Radius of Curvature
    F5[:, 6] = R52                            # R for plotting/coalescence
    F5[:, 12] = 2 * R52 * np.sin(theta_wall)  # Length along channel LD
    F5[:, 14] = R53 * (1 - np.cos(theta_wall)) * W  # Cross-sectional area
    F5[:, 14] = h5 * W                        # May affect 25/06/2020
    F5[F5[:, 14] > H * W, 14] = H * W
    F5[:, 13] = np.pi * R52 * phi_52 * W      # Surface area
    F5[:, 10] = (H - h5) / 2                  # Medial axis b
    F5[:, 16] = 0                             # GDL surface coverage
    F5[:, 16] = c5b * W                       # New estimation 11/06/2020
    F5[:, 2] = W / 2                          # x position
    F5[:, 3] = H + (R52 - h5)                 # y position
    F5[:, 8] = W + 2 * (R52 * (1 - np.cos(theta_wall)))  # Rpore
    F5[:, 15] = W                             # LAD
    F5[:, 17] = F5[:, 12] * W                 # Liquid solid area
    F5[:, 11] = h5
    F5[:, 9] = h53                            # New droplet height
    # end of if condition

    # if "h5" in globals():
    #     del h5
    return F5

def update_F6(F6, uin, mug, sigma, rhoa, theta_wall, H, W):
    # New addition 16/07/2020 Inertial, viscous, capillary balance relvelocity
    rel_v6 = uin - F6[:, 19]  # Adjusted for 0-based indexing

    Ca6 = rel_v6 * mug[0] / sigma
    A6 = (rhoa * (rel_v6**2)) / (4 * sigma * (1 - np.cos(theta_wall)))

    # Coefficients for equation
    a6 = A6
    b6 = 1 + (3 * Ca6 * H / (1 - np.cos(theta_wall))) - (2 * A6 * H)
    c6 = -(3 * Ca6 * H / (1 - np.cos(theta_wall))) - (2 * H)
    d6 = H**2

    # Anonymous functions for f6 and df6
    f6 = lambda h6: a6 * (h6**3) + b6 * (h6**2) + (c6 * h6) + d6
    df6 = lambda h6: 3 * a6 * (h6**2) + 2 * b6 * h6 + c6

    # Initializations
    h6 = np.zeros_like(uin)
    holde6 = h6.copy()
    h16 = h6.copy()
    hnew6 = holde6 + 10000

    f1_error6 = 1e-9
    iter6 = 0
    w6 = 0.7

    # Newton-Raphson iterations to solve for h6
    while np.sqrt(np.abs(np.dot(holde6 - hnew6, holde6 - hnew6.T))) > 1e-12:
        hnew6 = h16 - np.linalg.solve(w6 * f6(h16) / df6(h16))
        holde6 = h16
        h16 = hnew6
        iter6 += 1

    # Post-processing: ensuring h16 remains within bounds
    h16 = np.clip(h16, 0, H)

    # Assign maximum height before deformation in capillary bridge
    F6[:, 25] = h16  # Adjusted for 0-based indexing
                
    # Start of geometry section

    F6[:, 14] = H * W  # Cross-section area, equivalent to F6(:,15) in MATLAB (adjusted for 0-based indexing)
    h6 = F6[:, 25]     # Equivalent to F6(:,26), as MATLAB is 1-based

    theta_61 = np.pi - (2 * theta_wall)
    theta_62 = 2 * (theta_wall - (np.pi / 4))
    R61 = (W / 2) * (1 / np.cos(theta_61))
    x61 = np.tan(np.pi / 4) * h6
    x62 = x61 / np.tan(theta_62)
    R62 = F6[:, 7]     # Equivalent to F6(:,8)
    y6 = H + x62

    # Calculate L6 using the given equation
    L6 = (F6[:, 0] - (2 * h6 * x61 * W) - ((R62**2) * (theta_62 - np.sin(theta_62)) * W)) / \
        ((h6 * W) - ((R61**2) / 2) * (theta_61 - np.sin(theta_61)))

    L6[L6 < 0] = 0  # Replace any negative values with 0
    L6 += 2 * R62

    R6plot = (L6**2) / (8 * h6) + (h6 / 2)
    y6plot = H + R6plot - h6

    # Update F6 array with calculated values
    F6[:, 7] = R62         # Radius of Curvature
    F6[:, 6] = R6plot      # R for plotting/coalescence
    F6[:, 12] = L6         # Length along channel LD

    # Cross-section area
    F6[:, 14] = np.minimum(h6 * W, H * W)  # Ensure values do not exceed H * W

    # Surface area
    F6[:, 13] = W * L6

    # Medial axis b (height)
    F6[:, 10] = (H - h6) / 2

    # x position
    F6[:, 2] = W / 2

    # y position
    F6[:, 3] = y6plot

    # Rpore
    F6[:, 8] = W + 2 * (R62 * (1 - np.cos(theta_wall)))

    # LAD
    F6[:, 15] = F6[:, 8]

    # Liquid-solid area
    F6[:, 17] = (L6 * W) + (2 * h6 * L6)

    # Other assignments
    F6[:, 11] = W
    F6[:, 9] = h6
    
    # if "h6" in globals():
    #     del h6
    # if "R6plot" in globals():
    #     del R6plot
    # if  "y6plot" in globals():
    #     del y6plot
    
    # if "L6" in globals():
    #     del L6

    # if "R62" in globals():
    #     del R62
    # # end of if condition

    return F6

def update_F7(F7, W, H, theta_wall,):
    # is the same algorithm as the capillary bridge rgime
    # NR: Noted for the refactoring, but the lines below changed too.

    V7 = F7[:, 0]
    # Start of calculations
    z71 = ((W / 2) / np.cos(theta_wall)) * (1 - np.cos((np.pi / 2) - theta_wall))
    R71 = (W / 2) * (1 / np.cos(theta_wall))
    theta_71 = np.pi - (2 * theta_wall)
    theta_72 = 2 * theta_wall

    phi_71 = (R71**2) * (theta_71 - np.sin(theta_71)) / (2 * z71 * W)
    phi_72 = (theta_72 - np.sin(theta_72)) / (2 * np.pi)

    a7 = phi_72 * W * np.pi
    b7 = -2 * phi_72 * W * np.pi * phi_71 * z71
    c7 = phi_72 * W * np.pi * phi_71 * (z71**2) - F7[:, 0]

    # Solve the quadratic equation for R72
    R72 = (b7 + np.sqrt(b7**2 - 4 * a7 * c7)) / (2 * a7)
    R73 = R72 - z71
    h7 = R72 * (1 - np.cos(theta_wall))
    h73 = R73 * (1 - np.cos(theta_wall))

    # New section added on 11/06/2020
    h7b = h73 - H
    h7b[h7b < 0] = 0

    c7b = 2 * R72 * np.sin(np.arccos(1 - (h7b / R72)))
    if theta_wall > (np.pi / 2):
        c7b = 2 * R73 * np.sin(np.arccos(1 - (h7b / R73)))
    c7b[c7b < 0] = 0

    # New derivation October 2020
    L7 = F7[:, 0] / (H * W)

    # Update F7 array with the calculated values
    F7[:, 7] = R72  # Radius of Curvature for plotting
    F7[:, 6] = R72  # Radius for plotting/coalescence
    F7[:, 12] = 2 * R72 * np.sin(theta_wall)  # Length along channel LD

    # Cross-sectional area
    F7[:, 14] = np.minimum(h73 * W, H * W)  # Ensures values do not exceed H * W

    # Surface area
    F7[:, 13] = np.pi * R72 * phi_72 * W

    # Medial axis b
    F7[:, 10] = (H - h7) / 2
    F7[:, 16] = 0       # GDL surface Coverage
    # GDL surface coverage
    F7[:, 7] = L7 / 2  # Radius of Curvature
    F7[:, 6] = L7 / 2  # Radius for plotting/coalescence
    F7[:, 12] = L7  # Length along channel LD

    # x and y positions
    F7[:, 2] = W / 2  # x position
    F7[:, 3] = H / 2  # y position

    # Rpore and LAD
    F7[:, 8] = W + 2 * (R72 * (1 - np.cos(theta_wall)))  # Rpore
    F7[:, 15] = F7[:, 8]  # LAD

    # Liquid-solid area
    F7[:, 17] = F7[:, 12] * W  # Liquid-solid area

    # New droplet height
    F7[:, 11] = h7
    F7[:, 9] = h73  # New droplet height

    return F7

def combine_droplets(no_dropletproperties, F1, F2, F3, F4, F5, F6, F7, F0):
    if F1.size == 0:
        F1 = np.zeros((1, no_dropletproperties))

    if F2.size == 0:
        F2 = np.zeros((1, no_dropletproperties))

    if F3.size == 0:
        F3 = np.zeros((1, no_dropletproperties))

    if F4.size == 0:
        F4 = np.zeros((1, no_dropletproperties))

    if F5.size == 0:
        F5 = np.zeros((1, no_dropletproperties))

    if F6.size == 0:
        F6 = np.zeros((1, no_dropletproperties))

    if F7.size == 0:
        F7 = np.zeros((1, no_dropletproperties))

    if F0.size == 0:
        F0 = np.zeros((1, no_dropletproperties))
    else:
        pass
        # F0 = F0[0, :, :]  # BUG FIX, since the shape of 0 becomes 3 dimensional

    # Combine all matrices
    droplets = np.vstack([F1, F2, F3, F4, F5, F6, F7, F0])

    # Remove rows where all elements are zero
    droplets = droplets[np.any(droplets, axis=1)]

    return droplets

def balance_force(droplets, H, W, u_a, rhoa, mug, muw, uin, theta_GDL, theta_wall, theta_hyst, sigma):
    # First find projected cross sectional area defined from classes
    # Update values where condition D(:,15) > (H*W)
    droplets[droplets[:, 14] > (H * W), 14] = (H * W)  

    # Assign P_A with column 14
    P_A = droplets[:, 14]

    # Set the air velocity in column 21 
    droplets[:, 21] = u_a[0]  # Assuming u_a is a single value or first entry is used

    # Update D(:,20) where it's greater than D(:,22)
    droplets[droplets[:, 19] > droplets[:, 21], 19] = droplets[droplets[:, 19] > droplets[:, 21], 21]

    # Use mass balance (continuity equation) to find velocity of air
    U_I = (droplets[:, 21] * H * W) / ((H * W) - P_A)

    # Determine pressure force from Bernoulli's equation (pressure to kinetic)
    DP_p = (rhoa / 2) * (((U_I - droplets[:, 19]) ** 2) - (droplets[:, 21] ** 2))

    # Pressure Force = Pressure Difference * Cross section area
    FPressure = DP_p * P_A
    FPressure = np.nan_to_num(FPressure)  # Remove NaNs, replacing with 0

    # Determine Shear Force gas-liquid on each droplet (parallel plate with b)
    DP_v = (3 * mug[0] * (U_I - droplets[:, 19])) / droplets[:, 10]
    FShear = DP_v * droplets[:, 13]
    FShear = np.nan_to_num(FShear)  # Remove NaNs, replacing with 0

    # Shear Force liquid-solid
    FShear_ls = ((muw * droplets[:, 19]) / (droplets[:, 6] / 2)) * droplets[:, 17]

    # Special case for condition D(:,6) == 6
    mask = droplets[:, 5] == 6
    FShear_ls[mask] = (6 * (muw * droplets[mask, 19]) / droplets[mask, 9]) * droplets[mask, 17]
    FShear_ls = np.nan_to_num(FShear_ls)  # Remove NaNs, replacing with 0

    # Total Drag Force
    droplets[:, 22] = FShear + FPressure - FShear_ls

    # Set any negative total drag forces to 0
    droplets[droplets[:, 22] < 0, 22] = 0

    # for plug flow
    mask1 = droplets[:, 5] == 7
    mask2 = droplets[:, 0] > 0
    index = mask1 & mask2
    #index = np.where(D[:, 5] == 7 & D[:, 0] > 0)
    Fshearplug = (( 6 * muw * uin ) / H) * (2 * ( H * droplets[index, 12]) + 2 * ( W * droplets[index, 12])) # N
    DPplug = Fshearplug / (H * W)
    DP3 = DPplug # this is not used anymore afterwards
    #DP3[index, 0] = DPplug

    # new oct 2020
    bp = W / 2
    cp = H / 2
    betap = (( 1/3) - (64 / (np.pi**5)) * ((cp / bp) * np.tanh(np.pi * bp / (2 * cp))))
    DPplug = (uin * muw * droplets[index, 12]) / (cp**2 * betap)
    DPplug = np.nan_to_num(DPplug, nan = 0.0, posinf = 0.0, neginf = 0.0)

    # Adhesion Force based on contact line normal to flow and contact angle

    # Adhesion Force based on contact line normal to flow and contact angle

    ADV = np.ones((droplets.shape[0],)) * theta_GDL

    ADV[droplets[:, 5] == 1] = theta_GDL     # emerging
    ADV[droplets[:, 5] == 2] = theta_GDL     # isolated
    ADV[droplets[:, 5] == 3] = theta_wall    # side wall
    ADV[droplets[:, 5] == 4] = theta_wall    # corner droplet
    ADV[droplets[:, 5] == 5] = theta_wall    # truncated capillary bridge
    ADV[droplets[:, 5] == 6] = theta_wall    # plug
    ADV[droplets[:, 5] == 7] = theta_wall    # plug

    # Receding angle based on constant CAH (contact angle hysteresis)
    REC = ADV - theta_hyst

    REC[droplets[:, 5] == 5] = theta_wall - 1  # hysteresis when not attached to GDL
    REC[droplets[:, 5] == 6] = theta_wall - 1
    REC[droplets[:, 5] == 7] = theta_wall - 1
    REC[droplets[:, 5] == 3] = theta_wall - 1

    # Adhesion force calculation
    droplets[:, 23] = sigma * droplets[:, 15] * (np.cos(REC) - np.cos(ADV))  # new adhesion

    # Special case for plug
    droplets[droplets[:, 5] == 6, 23] = sigma * droplets[droplets[:, 5] == 6, 15] * (np.cos(REC[droplets[:, 5] == 6]) - np.cos(ADV[droplets[:, 5] == 6]))

    # Record Pressure Drop from Droplets Alone
    DP = DP_v + DP_p
    DP[droplets[:, 5] == 7] = DPplug

    return droplets, DP, DPplug

def determine_pressure_drop(W, H, uin, mug, dz, DP):
    bp = W / 2
    cp = H / 2
    betap = ((1/3) - (64 / (np.pi**5)) * (cp / bp) * np.tanh((np.pi * bp) / (2 * cp)))
    DPsinglephase = (uin * mug * dz) / (cp**2 * betap)
    DP = np.nan_to_num(DP, nan=0.0, posinf=0.0, neginf=0.0) # this should be moved to another part
    DP = np.abs(DP)

    TotalP = np.sum(DPsinglephase) + np.sum(DP)

    Rel_perm = uin * mug[0] / TotalP
    perm = uin * mug[0] / np.sum(DPsinglephase)

    return TotalP, Rel_perm, perm, DP

def evaporation(droplets, Cz, Cw, T, Psat, sigma, rhoa, rhow, U_I, dt, dz, H, W, w_c, Pin):
    # export_namespace_to_json("python-14-evaporation-1.json", globals())
    # Find where the location is less than the channel points
    Location_Evap = np.transpose(np.reshape(droplets[:, 4], (1, np.size(droplets[:,4]))) > np.reshape(Cz, (11,1)))
    # Location_Evap = D[:, 4] > Cz  

    # Find the first True value in each row (i_evap)
    i_evap = np.argmax(Location_Evap, axis=1)

    # Get Cbulk and Tbulk
    Cbulk = Cw[i_evap]  # Converting to column array for droplet evaporation assessment
    Tbulk = T[i_evap]

    # Surface is at saturated conditions of temperature of the droplet
    Psurf = Psat(droplets[:, 26])  # Update Td every timestep

    # Kelvin equation
    Psurf = np.exp(2 * sigma * (18 / 1000) / (droplets[:, 6] * 8.314 * droplets[:, 26])) * Psurf

    # Concentration at surface in mol/m³ by the ideal gas law
    Csurf = Psurf / (8.314 * droplets[:, 26])

    # Update physical properties for boundary layer properties
    mean_temp = (droplets[:, 26] + Tbulk) / 2

    kgS = (1.97 * 10**-4) * (mean_temp**0.858)

    mugS = (1.691 * 10**-5) + (4.984 * 10**-8 * (mean_temp - 273)) - \
        (3.187 * 10**-11 * (mean_temp - 273)**2) + \
        (1.319 * 10**-14 * (mean_temp - 273)**3)

    Dh2oS = 21.6 * 10**-6 * (1 + (0.0071 * (mean_temp - 273)))

    # Dh2oS = Dh2o(1) -- Commented out as in the original code

    # Sherwood number calculation
    Sh = 2 + 0.6 * (mugS / (rhoa * Dh2oS))**(1/3) * ((2 * droplets[:, 6] * (U_I - droplets[:, 19]) * rhoa) / mugS)**(1/2)

    # Set Sh to 2 where D[:,5] == 1
    Sh[droplets[:, 5] == 1] = 2

    # Mass transfer coefficient
    km = Sh * Dh2oS / (2 * droplets[:, 6])

    # Set km to 0 where V_evap is inf or NaN
    km[np.isinf(V_evap) | np.isnan(V_evap)] = 0

    # Volume evaporation rate
    V_evap = 0.018 * km * droplets[:, 13] * (Csurf - Cbulk) / rhow

    # Set V_evap to 0 where it is inf or NaN
    V_evap[np.isinf(V_evap) | np.isnan(V_evap)] = 0

    # Assign the evaporation rate to column 19 of D
    droplets[:, 18] = V_evap

    # Latent heat of vaporization/condensation
    hlv = ((-2.5464 * droplets[:, 26]) + 2503.6) * 1000

    # Temperature difference factor
    BT = (Cpg[0] * (Tbulk - droplets[:, 26])) / hlv

    # Nusselt number calculation
    Nu = (2 + 0.6 * (Cpg[0] * mugS / kgS)**(1/3) * ((2 * droplets[:, 6] * (U_I - droplets[:, 19]) * rhoa) / mugS)**(1/2)) / (1 + BT)**0.7

    # Set Nu to 2 where D[:,5] == 1
    Nu[droplets[:, 5] == 1] = 2

    # Convective heat transfer coefficient
    h_conv = Nu * kgS / (2 * droplets[:, 6])

    # Set h_conv to 0 where it is inf or NaN
    h_conv[np.isinf(h_conv) | np.isnan(h_conv)] = 0
    
    # Find which segments the droplet is adding mass to
    w_c.fill(0)  # Reset w_c array to zeros but it is alredy 0 ???

    for ie in range(len(i_evap)):
        Cw[i_evap[ie]] = Cw[i_evap[ie]] + ((V_evap[ie] * rhow / 0.018) * dt) / (dz * H * W)
        # T[i_evap[ie]] = T[i_evap[ie]] - (h_conv[ie] * D[ie, 14] * (Tbulk[ie] - D[ie, 27]) * dt)
        # +(hlv[ie] * (D[ie, 19] * rhow) / (rhog[i_evap[ie]] * Cpg[i_evap[ie]]) * (H * W * dz)) * dt

        w_c[i_evap[ie]] = w_c[i_evap[ie]] + droplets[ie, 18]

    # Sw_c = w_c / (dz * W)

    # Update physical properties
    Dh2o = 21.6e-6 * (1 + (0.0071 * (T - 273)))  # Diffusion coefficient of water vapor
    Cpg = (1.00926e3) - (4.0403e-2 * (T - 273)) + (6.1759e-4 * (T - 273) ** 2) - \
            (4.097e-7 * (T - 273) ** 3)  # Heat capacity of air
    rhog = Pin / (287.058 * T)  # Density of air
    kg = (1.97e-4) * (T ** 0.858)  # Thermal conductivity of air
    alphag = kg / (Cpg * rhog)  # Thermal diffusivity of air
    mug = (1.691e-5) + (4.984e-8 * (T - 273)) - (3.187e-11 * (T - 273) ** 2) + (1.319e-14 * (T - 273) ** 3)

    hlv = ((-2.5464 * droplets[:, 26]) + 2503.6) * 1000  # Latent heat of vaporization/condensation

    # AverageRH[ic, :] = RH  # Update average relative humidity

def condensation(RH, Psat, T, rhow, Cz, Dorig, H, W):
    # Calculation of Cc and Vcond
    Cc = (RH - 1) * Psat(T) / (8.314 * T)
    Vcond = ((RH - 1) * Psat(T) * 0.018) / (8.314 * T * rhow)
    Vcond[Vcond < 0] = 0

    if np.any(Vcond > 0): # this can be a BUG, since the condition in matlab (1426) is ambigious
        icond = np.arange(Cz.shape[1])
        Di = np.zeros_like(Dorig)  # Initialize Di with the same shape as Dorig
        
        Di[icond, :] = Dorig[0, :]  # Copy the first row of Dorig into Di
        Di[icond, 0] = Vcond[icond]  # Assign Vcond values to the second column (index 1)
        Di[icond, 2] = np.round(np.random.rand(len(icond)) * W, 2)  # Random values in the third column (index 3)
        Di[icond, 3] = H  # Assign height (H) to the fourth column (index 4)
        Di[icond, 4] = Cz[icond]  # Assign Cz values to the fifth column (index 5)
        
        # Calculate the seventh column (index 7)
        Di[icond, 6] = ((3 * Di[icond, 1]) / (4 * np.pi)) ** (1/3)
        
        Di[:, 5] = 4  # Set sixth column (index 6) to 4
        D = np.vstack([D, Di])  # Append Di to D
    # timetest(ic, 4) = toc

def save(ic, tt, t, TotalP, V_evap, droplets, Snew, L, W, H, water_cond, Rel_perm, perm):
    # Store values in S matrix. BUG WARNING: Is S already declared?
    # BUG ic is not working
    S = np.zeros((ic, 4))
    S[ic-1, 0] = t
    S[ic-1, 1] = TotalP
    S[ic-1, 2] = np.sum(V_evap)
    S[ic-1, 3] = np.mean(droplets[droplets[:, 0] > 0, 19]) # index shift right?

    Snew[tt, 0] = t
    Snew[tt, 1] = TotalP
    Snew[tt, 2] = np.sum(V_evap)
    Snew[tt, 3] = np.mean(droplets[droplets[:, 0] > 0, 19])

    # Store values in Time matrix
    Time = np.zeros((ic, 4))
    Time[ic-1, 0] = 0 # toc() elapsed time measuring
    Time[ic-1, 1] = droplets.shape[0]
    Time[ic-1, 2] = np.sum(droplets[:, 0]) / (L * W * H)
    Time[ic-1, 3] = np.sum(droplets[:, 16]) / (L * W)

    # Save condensation data
    Water = np.zeros((ic, 1)) # not necessary since
    Water = water_cond

    E_data = np.zeros((ic, 2))
    # Save evaporation data
    E_data[ic-1, 0] = droplets[0, 0]
    E_data[ic-1, 1] = droplets[0, 26]


    # Save relative permeability estimation
    permsave = np.zeros((ic, 1))
    permsave[ic-1, 0] = Rel_perm / perm

    # Increment visualisation droplet counter
    # visualiseDropletCounter += 1


def timeplot():
    # Create a figure for saturation
    plt.figure(1)
    plt.clf()  # Clear the current figure

    # Plot Channel Saturation (Time[:,3]) and Channel Water Coverage Ratio (Time[:,4])
    plt.plot(S[:, 0], Time[:, 2], 'k', label='Channel Saturation')  # 'k' for black
    plt.plot(S[:, 0], Time[:, 3], 'b', label='Channel Water Coverage Ratio')  # 'b' for blue

    # Label y-axis (left)
    plt.ylabel('Saturation/Water coverage ratio')
    
    # Enable secondary y-axis for pressure
    ax2 = plt.gca().twinx()
    ax2.plot(S[:, 0], S[:, 1], 'r', label='Channel Air Pressure (Pa)')  # 'r' for red
    ax2.set_yscale('log')  # Log scale for pressure
    ax2.set_ylabel('Channel Pressure (Pa)')

    # Label x-axis
    plt.xlabel('Time (s)')

    # Set font size for the plot
    plt.gca().tick_params(axis='both', labelsize=16)

    # Add legend
    plt.legend(loc='upper left')
    ax2.legend(loc='upper right')

    # Show the plot
    plt.show()

    # TODO: Check if plot is correct
    # TODO: There are several plots from here on which are commented out in the original code. Insert them

def post_processing(droplets, L, W, H, nz, ct, time_value, avregime_new, segment, Dseg, nseg):
    # Calculate the regime volume
    RegimeVolume = np.array([np.sum(droplets[droplets[:, 5] == i, 0]) for i in range(1, 8)])

    # Calculate regime saturation
    RegimeSaturation = RegimeVolume / np.sum(RegimeVolume)

    # Save the regime saturation for the current iteration
    #RegimeSatSave[ic, :] = RegimeSaturation
    RegimeSatSave = RegimeSaturation

    # ==========  Determine Regimes Along the Channel (in progress) ========== 
    # ct += dt

    # if ct > write_precision:
    #     nseg = nz / 2           # number of channel segments
    #     nseg = 20
    #     Dseg = L / nseg

    #     segment = np.arange(0, L + Dseg, Dseg).transpose()
    #     segment = np.vstack(8 * [segment]).transpose()

    #     if time_value == 0:
    #         avregime_new = np.zeros((segment.shape[0], 8))
    #         plottimer = 0
    #         av_vol_frac_i = np.zeros((1, segment.shape[0]))

    # save previous timestep average 
    # TODO: Fix the bug, need to copy the value
    avregime_i = avregime_new


    # Iterate through each segment to determine the fraction of each regime
    for is_idx in range(len(segment)):
        segment_start = segment[is_idx, 0] - Dseg
        segment_end = segment[is_idx, 0] + Dseg
        
        # Calculate for each regime (1 to 7)
        for regime in range(1, 8):
            segment[is_idx, regime] = np.sum(
                (droplets[:, 4] < segment_end) & 
                (droplets[:, 4] > segment_start) & 
                (droplets[:, 5] == regime) & 
                (droplets[:, 0] > 0)
            )

    segmentRegime = segment
    segmentRegime[:, 1:] = segment[:, 1:] / np.reshape(np.sum(segment[:, 1:], 1), (segment.shape[0], 1))

    time_value += 1

    # ========== Tracking average without saving all timesteps ========== 
    segmentRegime = np.nan_to_num(segmentRegime)
    avregime_new = (((avregime_i) * (time_value -1)) + segmentRegime) / time_value
    # use new average procedure

    # TODO Plot visualisation in the original file commented out

    # ========== calculate volume fraction over length ========== 

    Vp = droplets[:, 0]            # volume of droplets
    zdrop = droplets[:, 4]         # z position of droplets
    Ap = droplets[:, 14]           # projected area of droplet
    Lp = droplets[:, 12]
    Regime_vol = droplets[:, 5]

    # zp +- LD/2 will find the maximum range of droplet in z direction
    zdrop_min = droplets[:, 4] - droplets[:, 12] / 2      # minimum z position of droplets
    zdrop_max = droplets[:, 4] - droplets[:, 12] / 2      # maximum z posistion of droplets

    # assume constant variation of volume over its length in the channel
    NZ = nseg + 1
    DZ = L / NZ

    # Define new grid for cell centers of the channel
    Z = np.arange(DZ/2, L, DZ) # TODO check if ends are the same

    # Distance from particle p and cell k
    Spk = np.sqrt((np.reshape(Z, (1, Z.shape[0])) - np.reshape(zdrop, (zdrop.shape[0],1)))**2)

    # Overlap length
    Lpk = (Lp/2) + (DZ/2)
    Lpk = np.reshape(Lpk, (Lpk.shape[0], 1))
    overlap = Lpk - Spk

    # Set non-positive values to zero
    overlap[overlap < 0] = 0

    # Set values greater than cell length to cell length
    overlap[overlap > DZ] = DZ

    # Divide overlap by the length of the droplet in the length direction
    Lp = np.reshape(Lp, (Lp.shape[0], 1))
    overlap = overlap / Lp

    # Replace NaN or Inf values with 0
    overlap[np.isnan(overlap) | np.isinf(overlap)] = 0

    # Cap overlap at 1
    overlap[overlap > 1] = 1

    # Calculate water cell volume
    Vp = np.reshape(Vp, (Vp.shape[0], 1))
    water_cell_volume = overlap * Vp

    # Calculate regime cell volume (modify if needed)
    Regime_vol = np.reshape(Regime_vol, (Regime_vol.shape[0], 1))
    regime_cell_volume = overlap * Regime_vol

    # Calculate volume fraction
    vol_fraction = np.sum(water_cell_volume) / (DZ * W * H)
    
    # this can't work, since the initial value is zero
    # av_vol_frac = ((av_vol_frac_i) * (time_value - 1)) * vol_fraction / (time_value)
    # TODO BUG, fix it by copying
    # av_vol_frac_i = av_vol_frac

    # TODO Matlab Plot code

    ct = 0

    return ct, time_value, avregime_new