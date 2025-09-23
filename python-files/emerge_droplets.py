import numpy as np
from constants import *
from scipy.sparse import coo_matrix, triu
from scipy.spatial.distance import cdist
from pores import Pores
from Droplet import Droplets
from copy import deepcopy


# def emerge_droplets(droplets, pores_zcoord, pores_xcoord, pores_ycoord, poresize, original_droplets, maxdroplets):
#     i_e = 0  # Initialize emergence index

#     # Loop through all points in zp
#     for i_p in range(pores_zcoord.shape[0]):
#         # Calculate the distance between the current point and all droplets
#         s2 = np.sqrt((pores_xcoord[i_p] - droplets[:, 2])**2 + (pores_ycoord[i_p] - droplets[:, 3])**2 + (pores_zcoord[i_p] - droplets[:, 4])**2)
#         dr2 = droplets[:, 6] + poresize[i_p]
        
#         # Set distances to 0 based on conditions
#         s2[droplets[:, 5] == 1] = 0  # D(:,6)==1 in MATLAB becomes D[:,5]==1 in NumPy (0-indexing)
#         s2[droplets[:, 5] == 0] = 0  # D(:,6)==0 in MATLAB becomes D[:,5]==0 in NumPy

#         # Check which pores are covered
#         pore_cover = s2 < dr2
        
#         # If no droplets are covering the pore, add the droplet to D_emerge
#         if np.sum(pore_cover) < 1:
#             if i_e == 0:
#                 D_emerge = np.zeros_like(original_droplets)  # Initialize D_emerge if not initialized
#             i_e += 1
#             D_emerge = np.vstack([D_emerge, original_droplets[i_p, :]])
#             # remove the zero rows
#             D_emerge = D_emerge[~np.all(D_emerge == 0, axis=1), : ]
#     # Append D_emerge to D if any droplets emerged
#     if i_e > 0:
#         droplets = np.vstack([droplets, D_emerge])

#     # Check for divergence by comparing with maxdroplets
#     if droplets.shape[0] > maxdroplets:
#         print('Model has diverged, lower time step')
#         #break # TODO: programm exit

#     # Replace NaNs with 0
#     droplets = np.nan_to_num(droplets)
#     # TODO why is D an 3 dimensional Array now with only one entry in the first dimension? Fixed already
#     #D = D[0, :, :]

#     # Remove rows where all elements are zero
#     # D = D[~np.all(D == 0, axis=1)]

#     mask = np.any(droplets != 0, axis = 1)
#     droplets = droplets[mask, :]

#     # Record the time for this step
#     # timetest[ic, 2] = time.time() - start_time

#     # Apply temperature phase change correction for droplets with temperature < 273
#     droplets[droplets[:, 26] < 273, 26] = original_droplets[0, 26]  # MATLAB indexing is adjusted for 0-based indexing in NumPy

#     # Clear intermediate variables
#     if "D_emerge" in globals():
#         del D_emerge
#     del pore_cover, dr2, s2

#     return droplets


def emerge_droplets(droplets:Droplets, pores:Pores, radius_emerging_droplet:float, initial_height_droplets:float, h_limit:float):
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
    
    coord_pores = np.stack((pores.xcoord, pores.ycoord, pores.zcoord), axis=1)
    coord_droplets = np.stack((xcoord_droplets, ycoord_droplets, zcoord_droplets), axis=1)
    print(f"Shape coord_droplets: {coord_droplets.shape}")
    dist_matrix = cdist(coord_pores, coord_droplets, metric='euclidean')
    mask = state < TOPOLOGY_EMERGING # this also includes ghost droplets with state 0 and emerging droplets with state 1
    idx_emerging = np.where(mask)[0]
    dist_matrix[:, idx_emerging] = 0.0 # this is not a bug, the original code does the same! -> Question to Lukas

    # vector replace for dr2
    sum_radii = radius_pore[:, None] + radius_droplet # broadcasted outer sum

    pore_cover = dist_matrix < sum_radii # with < we have the case, that emerging droplets cover the pore
    print(f" Shape pore cover: {pore_cover.shape}")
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
    # TODO remove old droplets


    # 1) copy droplets of d1
    # 2) calculate new x,y,z coordinates

    # 3) compute maximum of state, radius and contact radius and poresize
    # 4) set height to half of channel height
    # 5) 



