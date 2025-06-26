import numpy as np

TOPOLOGY_GHOST_DROPLET = 0  # used for droplets with no volume yet
TOPOLOGY_EMERGING = 1
TOPOLOGY_ISOLATED = 2
TOPOLOGY_SIDE_WALL = 3
TOPOLOGY_CORNER = 4
TOPOLOGY_CAPILLARY_BRIDGE = 5
TOPOLOGY_FILMFLOW = 6
TOPOLOGY_PLUGFLOW = 7


def update_emerging_droplets(volume_droplets, state_droplets, contact_angle_GDL, apparent_contact_angle):
    new_states = np.copy(state_droplets)
    # contact_angle_GDL was theta_GDL in the old code
    # in the paper it is theta_s

    # transition from the ghost cells to the emerging droplets
    mask_positive_volume = volume_droplets > 0
    mask_ghost_droplets = state_droplets == TOPOLOGY_GHOST_DROPLET
    mask_selection = mask_positive_volume & mask_ghost_droplets
    new_states[mask_selection] = TOPOLOGY_EMERGING

    # transition from the isolated droplets to the emerging droplets
    mask_isolated_droplets = state_droplets == TOPOLOGY_ISOLATED
    mask_smaller_angle = apparent_contact_angle < contact_angle_GDL
    mask_selection = mask_smaller_angle & mask_isolated_droplets

    new_states[mask_selection] = TOPOLOGY_EMERGING    

    return new_states

def update_isolated_droplets(state_droplets, contact_angle_GDL, apparent_contact_angle):
    new_states = np.copy(state_droplets)

    mask_emering_droplets = state_droplets == TOPOLOGY_EMERGING
    mask_angle = apparent_contact_angle < contact_angle_GDL
    mask_selection = mask_angle & mask_emering_droplets

    new_states[mask_selection] = TOPOLOGY_ISOLATED

    return new_states

def update_sidewall_droplets(state_droplets, xcoord_droplets, radii_droplets, xmax):
    # no updating of the x coordinate and the y coordinate
    # TODO add the update of the coordinates
    new_states = np.copy(state_droplets)

    # finds droplets in class less than 3 and that have a radius that touches the left wall
    mask_states = state_droplets < TOPOLOGY_SIDE_WALL # this condition is true, iff the droplet is emerging or isolated or a ghost droplet
    mask_touching_west_wall = xcoord_droplets - radii_droplets < 0 # this condition is true, iff the droplet is touching the eastern wall, i.e. center of the droplet - radius of droplet < 0
    mask_selection_west_wall = mask_states & mask_touching_west_wall
    #r3find_minus = np.where((D[:, 5] < 3) & ((D[:, 2] - D[:, 6]) < 0))[0] # finds droplets in class less than 3 and that have a radius that touches the left wall
    new_states[mask_selection_west_wall] = TOPOLOGY_SIDE_WALL                   # assign classification 3

    mask_touching_east_wall = xcoord_droplets + radii_droplets > xmax # this condition  is true, iff the droplet touches the eastern wall
    mask_selection_east_wall = mask_states & mask_touching_east_wall
    new_states[mask_selection_east_wall] = TOPOLOGY_SIDE_WALL

    return new_states

def update_corner_droplets(state_droplets, height_droplets, ymax):
    new_states = np.copy(state_droplets)
    # class 4 - corner droplet (north)
    # find droplets class less than 4 and also greater than the height of channel
    mask_states = state_droplets < TOPOLOGY_CORNER
    mask_height = height_droplets > ymax 
    mask_selection = mask_states & mask_height

    new_states[mask_selection] = TOPOLOGY_CORNER
    # TODO update position

    return new_states

def update_capillary_bridge(state_droplets, characteristic_length_droplet, xmax):
    # class 5 - truncated capillary bridge
    # question: what is the characteristic length?
    new_states = np.copy(state_droplets)
    mask_states = state_droplets < TOPOLOGY_CAPILLARY_BRIDGE
    mask_length = characteristic_length_droplet> xmax
    mask_selection = mask_states & mask_length
    # r5find = np.where( D[:, 5] < 5 & D[:, 11] > W) # find droplets class less than 5 and where Lc (length across width) is greater than the channel width
    new_states[mask_selection] = TOPOLOGY_CAPILLARY_BRIDGE

    return new_states

def update_filmflow(states_droplets, height_droplets, height_limit_slug):
        new_states = np.copy(states_droplets)

        mask_state = states_droplets == TOPOLOGY_CAPILLARY_BRIDGE
        mask_height= height_droplets > height_limit_slug
        mask_selection = mask_state & mask_height
        new_states[mask_selection] = TOPOLOGY_FILMFLOW

        return new_states

def update_plugflow(states_droplets, height_droplets, ymax):
    # class 6 plug flow
    new_states = np.copy(states_droplets)
    mask_filmflow = states_droplets == TOPOLOGY_FILMFLOW
    mask_height = height_droplets > 0.99 * ymax
    mask_selection = mask_filmflow & mask_height

    new_states[mask_selection] = TOPOLOGY_PLUGFLOW
    
    # transition from plug flow to capillary bridge
    mask_state = states_droplets == TOPOLOGY_PLUGFLOW
    mask_height = height_droplets < ymax
    mask_selection = mask_state & mask_height

    new_states[mask_selection] = TOPOLOGY_CAPILLARY_BRIDGE

    return new_states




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