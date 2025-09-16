import numpy as np
from store_hdf5 import save_data_to_hdf5

import time_functions
from channel import Channel
from pores import Pores
from Droplet import Droplets
import copy
import initalisation
import water_flow_rate as wfr
import volume_injection
import momentum
import classification_update
import collission
import emerge_droplets
import property_update
import force
from constants import *
from copy import deepcopy
import pyperclip
# store and read droplets
from store_hdf5 import read_droplet_array, store_droplet_array

# control parameters
transport = False
coalescence = True
film_formation = True
plug_formation = True


# specification of the channel
channel = Channel(length=0.01, width=0.001, height=0.001)
# channel = Channel(0.001, 0.001, 0.01) # TODO add to config parameters

theta_GDL = np.deg2rad(120)     # GDL contact angle (radians), parameter
theta_wall = np.deg2rad(70)     # wall contact anlge (radians), parameter
theta_hyst = np.deg2rad(25)     # contact angle hysteresis (radians), parameter

number_pores = np.round(7 * channel.width * channel.length * 1e6) # this should be a parameter
number_pores = int(number_pores)

pore_radius = 2.5e-5            # constant radius of the pores
initial_height = 1e-9           # initial height of the droplets, parameter
temperature = 70.0 + 273.0      # temperature in Kelvin, parameter
velocity_air_inlet = 10.0       # (m/s), parameter
courant_number = 0.1            # parameter
velocity_water = 0.1            # velocity of the water from the pore (m/s), parameter
number_cell_nods = 10           # number of cells into which the channel is divided


np.set_printoptions(floatmode="unique", threshold=np.inf) # debugging

# mini calculations
time_step_fallback = min(1, 0.5 * channel.height / velocity_water)
dz = channel.length / number_cell_nods
viscosity_air = initalisation.calc_dynamic_viscosity_air(temperature - 273.0)

# control parameters
time_passed = 0.0
iteration = 0
max_iteration = 2

pores = Pores(number_pores, pore_radius)
print(f"Number pores: {pores.number_pores}")
pores.create_evenly_spaces_pores(channel)

droplets = Droplets.create_new_droplets(pores, radius=pore_radius, 
                                        initial_height=initial_height, 
                                        theta_GDL=theta_GDL, theta_hyst=theta_hyst)


h_limit = initalisation.calc_h_limit(temperature=temperature,
                        theta_wall=theta_wall, channel_height=channel.height,
                        velocity_air_inlet=velocity_air_inlet)

droplets.height_limit_slug = np.full_like(droplets.height_limit_slug, h_limit)
droplets.refresh()


for iteration in range(max_iteration):
    print(f"+++ Start Iteration {iteration} +++")
   
    time_step = time_functions.calc_time_step(courant_number, droplets.velocity_droplets, time_step_fallback,
                                              uin = velocity_air_inlet, dz=dz, drag_forces=droplets.force_drag, adhesion_force=droplets.force_adhesion)
    
    time_passed += time_step

    if transport:
        pass
        # insert transport

    # calculate the water flow rate of the droplets
    # TODO: Check if the condition if-condition is still valid for a single droplet
    if droplets.get_number_droplets() > 1:
        droplets = wfr.update_water_flow_rate_droplets(droplets, pores, velocity_water)
    
    # store_droplet_array("test_droplets", droplets.to_array(), f"new-{iteration}")
    # old_droplets =read_droplet_array("test_droplets", f"old-{iteration}")
    # new_droplets = read_droplet_array("test_droplets", f"new-{iteration}")

    # print(f"Result at {iteration}: {np.allclose(new_droplets, old_droplets)}")    

    # water volume injection into the droplet
    droplets = volume_injection.inject_volume_droplets(droplets, time_step)
    
    
    # update the coordinates in z direction and the velocities
    # using the momentum balance
    droplets = momentum.balance_momentum_droplets(droplets, time_step, velocity_air_inlet)
   

    droplets = classification_update.update_classification_droplets(droplets, theta_GDL, channel, film_formation, plug_formation)
    
    droplets = classification_update.remove_droplets_from_channel(droplets, channel)
    print(f"Iteratoin:{iteration} -- Number droplets: {droplets.get_number_droplets()}")
    

    if coalescence:
        if droplets.get_number_droplets() > 1:
            d1, d2 = collission.mark_coalescence_pairs_droplets(droplets)
            # pyperclip.copy(np.array2string(d2.flatten(), separator=', '))
            print(f"Numer colliding droplets: {d1.shape}")
            droplets = collission.collide_droplets(droplets, d1, d2, pores.radius_max, channel)
            print(f"Shape of droplets after collision {droplets.to_array().shape}")
            pyperclip.copy(np.array2string(droplets.to_array().flatten(),  separator=', '))
        droplets = emerge_droplets.emerge_droplets(droplets, pores, radius_emerging_droplet=pore_radius, initial_height_droplets=initial_height)

        
        # split the droplets
        droplets_emerging = deepcopy(droplets.select(droplets.state == TOPOLOGY_EMERGING))
        droplets_isolated = deepcopy(droplets.select(droplets.state == TOPOLOGY_ISOLATED))
        droplets_sidewall = deepcopy(droplets.select(droplets.state == TOPOLOGY_SIDE_WALL))
        droplets_corner = deepcopy(droplets.select(droplets.state == TOPOLOGY_CORNER))
        droplets_capillary_bridge = deepcopy(droplets.select(droplets.state == TOPOLOGY_CAPILLARY_BRIDGE))
        droplets_film_flow = deepcopy(droplets.select(droplets.state == TOPOLOGY_FILMFLOW))
        droplets_plug_flow = deepcopy(droplets.select(droplets.state == TOPOLOGY_PLUGFLOW))


        if droplets_emerging.get_number_droplets() > 0:
            droplets_emerging = property_update.update_emerging_droplets(droplets_emerging, channel, theta_GDL)
        
        if droplets_isolated.get_number_droplets() > 0:
            droplets_isolated = property_update.update_isolated_droplets(droplets_isolated, channel, theta_GDL)

        if droplets_sidewall.get_number_droplets() > 0:
            droplets_sidewall = property_update.update_side_wall_droplets(droplets_sidewall, channel, theta_GDL, theta_wall)
        # store_droplet_array("test_droplets", droplets_emerging.to_array(), "new")
        
        if droplets_corner.get_number_droplets() > 0:
            droplets_corner = property_update.update_corner_droplets(droplets, channel, theta_wall)

        if droplets_capillary_bridge.get_number_droplets() > 0:
            droplets_capillary_bridge = property_update.update_capillary_bridge_droplets(droplets, channel, theta_wall)

        if droplets_film_flow.get_number_droplets() > 0 and film_formation:
            droplets_film_flow = property_update.update_filmflow_droplets(droplets, channel, theta_wall, velocity_air_inlet, viscosity_air)

        if droplets_plug_flow.get_number_droplets() > 0 and plug_formation:
            droplets_plug_flow = property_update.update_plugflow_droplets(droplets, channel, theta_wall)

        # concatenate all droplets
        droplets = droplets_emerging + droplets_isolated + droplets_sidewall + droplets_corner + droplets_capillary_bridge + droplets_film_flow + droplets_plug_flow

        droplets, _, _ = force.balance_forces(droplets, channel, velocity_air_inlet, viscosity_air, theta_GDL, theta_wall, theta_hyst)
        # TODO include computation of pressure drop

        
    




