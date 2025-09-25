"""
This is the main file of the project for a discrete particle model for a fuel
cell channel. It is described in the paper [1].

The initial implementation was done in matlab and can be found here:
https://github.com/DNiblett/DPMFuelCellChannel

It was hardly readable and could not be used in production, therefore it
was reimplemented in Python. This is a work in progress implementation and
needs still some debugging.

[1]Daniel Niblett, Stuart Martin Holmes, and Vahid Niasar: Discrete-Particle Model to Optimize Operational Conditions of
Proton-Exchange Membrane Fuel-Cell Gas Channels In: ACS Appl. Energy Mater. 2021, 4, 10514−10533. 
DOI: https://doi.org/10.1021/acsaem.1c01391
"""


# import numpy for numerical calculations
import numpy as np

# the module store_hdf5 is used for debuggin purposes and is not part
# of the actual implementation. It contains functions to store all variables in
# a HDF5 file and compare it.
from store_hdf5 import save_data_to_hdf5, read_droplet_array, store_droplet_array


# import modules which delegate certain tasks to functions
import time_functions
from channel import Channel
from pores import Pores
from Droplet import Droplets
import initalisation
import water_flow_rate as wfr
import volume_injection
import momentum
import classification_update
import collission
import emerge_droplets
import property_update
import force

# import physical constants and also constants in the programm. 
# These are written in capital letters according to PEP8
from constants import *

# standard module
from copy import deepcopy

# library for copying strings directly to the clipboard
# just for debugging purposes
import pyperclip


# control parameters for the programm
transport = False           # enable gas and air transport 
coalescence = True          # enables the coalescens of two droplets
film_formation = True       # enables the film flow of droplets inside the channel
plug_formation = True       # enables the plug flow of droplets inside the channel

# control parameters
time_passed = 0.0       # simulation time
iteration = 0           # iteration counter of the main loop
max_iteration = 2       # maximum number of iterations

# specification of the channel
channel = Channel(length=0.01, width=0.001, height=0.001)
# channel = Channel(0.001, 0.001, 0.01) # TODO add to config parameters

# specification of angles
theta_GDL = np.deg2rad(120)     # GDL contact angle (radians), parameter
theta_wall = np.deg2rad(70)     # wall contact anlge (radians), parameter
theta_hyst = np.deg2rad(25)     # contact angle hysteresis (radians), parameter

# specification of the number of pores in the channel
number_pores = np.round(7 * channel.width * channel.length * 1e6) # this should be a parameter
number_pores = int(number_pores)

# physical parameters
pore_radius = 2.5e-5            # constant radius of the pores
initial_height = 1e-9           # initial height of the droplets, parameter
temperature = 70.0 + 273.0      # temperature in Kelvin, parameter
velocity_air_inlet = 10.0       # (m/s), parameter
courant_number = 0.1            # parameter
velocity_water = 0.1            # velocity of the water from the pore (m/s), parameter
number_cell_nods = 10           # number of cells into which the channel is divided


# debugging options. If numpy arrays are printed, then the complete array
# is printed and the precision of the floating point numbers is complete
np.set_printoptions(floatmode="unique", threshold=np.inf) # debugging

# mini calculations for the initialisation
time_step_fallback = min(1, 0.5 * channel.height / velocity_water)
dz = channel.length / number_cell_nods
viscosity_air = initalisation.calc_dynamic_viscosity_air(temperature - 273.0)


# this creates an object of the Pores class. It contains all information on
# the pores. It is necessary to call an additional method to create the pores
# which can be randomly spaced or evenly spaced (as in this example)
pores = Pores(number_pores, pore_radius)
pores.create_evenly_spaces_pores(channel)


# create an object with all droplets
droplets = Droplets.create_new_droplets(pores, radius=pore_radius, 
                                        initial_height=initial_height, 
                                        theta_GDL=theta_GDL, theta_hyst=theta_hyst)


# additional calculations for initializing the the droplets
# TODO Move this part to the constructor of the Droplets
h_limit = initalisation.calc_h_limit(temperature=temperature,
                        theta_wall=theta_wall, channel_height=channel.height,
                        velocity_air_inlet=velocity_air_inlet)

droplets.height_limit_slug = np.full_like(droplets.height_limit_slug, h_limit)
droplets.refresh() # this method is necessary to allow droplet selection



# this is the main loop of the programm. Each iteration is a time step
# and the time step is calculated adaptively
for iteration in range(max_iteration):
    print(f"+++ Start Iteration {iteration} +++")
   
   # This function computes the time step in an adaptive manner
   # BUG: It throws an error, if droplets.velocity_droplets is an empty array
    time_step = time_functions.calc_time_step(courant_number, droplets.velocity_droplets, time_step_fallback,
                                              uin = velocity_air_inlet, dz=dz, drag_forces=droplets.force_drag, adhesion_force=droplets.force_adhesion)
    
    time_passed += time_step

    if transport:
        pass
        # insert transport, can be done using already implemented modules
        # The current implementation uses an explicit time stepping scheme for
        # the diffusion equation. Currently it is a work in progress and not finished.

    # calculate the water flow rate of the droplets
    # TODO: Check if the condition if-condition is still valid for a single droplet
    # More in general, see what happens if no droplet is in the channel.
    if droplets.get_number_droplets() > 1:
        droplets = wfr.update_water_flow_rate_droplets(droplets, pores, velocity_water)
      

    # water volume injection into the droplet
    droplets = volume_injection.inject_volume_droplets(droplets, time_step)
    
    
    # update the coordinates in z direction and the velocities
    # using the momentum balance
    droplets = momentum.balance_momentum_droplets(droplets, time_step, velocity_air_inlet)
   

    droplets = classification_update.update_classification_droplets(droplets, theta_GDL, channel, film_formation, plug_formation)
    
    droplets = classification_update.remove_droplets_from_channel(droplets, channel)
    print(f"Iteratoin:{iteration} -- Number droplets: {droplets.get_number_droplets()}")
    

    # This is the coalescence part of the algorithm. It consists of four parts
    # 1) It collides the droplets if they are close enough.
    # 2) New droplets are emerging on pores which are not covered by a droplet
    # 3) update the properties of the droplets for each droplet topology
    # 4) calculate the 
    if coalescence:
        if droplets.get_number_droplets() > 1:
            d1, d2 = collission.mark_coalescence_pairs_droplets(droplets)
            
            droplets = collission.collide_droplets(droplets, d1, d2, pores.radius_max, channel)
            
        droplets = emerge_droplets.emerge_droplets(droplets, pores, radius_emerging_droplet=pore_radius, initial_height_droplets=initial_height, h_limit=h_limit)

        # The following commented code line is an example how to use pyperclip
        # for debugging. It flattens the array and copies a string to the clipboard.
        # This can be pasted into an IPython shell and compared to previous'
        # or other implementation's value of the variable. The droplets can be converted
        # to an arry with droplets.to_array()
        #
        # pyperclip.copy(np.array2string(d2.flatten(), separator=', '))

        # split the droplets
        # Currently we use deepcopy to create an hard copy as it is unknown how these
        # functions behave if we only use a shallow copy (reference to the memory segement)
        # TODO Test shallow copies. It can improve the performance
        droplets_emerging = deepcopy(droplets.select(droplets.state == TOPOLOGY_EMERGING))
        droplets_isolated = deepcopy(droplets.select(droplets.state == TOPOLOGY_ISOLATED))
        droplets_sidewall = deepcopy(droplets.select(droplets.state == TOPOLOGY_SIDE_WALL))
        droplets_corner = deepcopy(droplets.select(droplets.state == TOPOLOGY_CORNER))
        droplets_capillary_bridge = deepcopy(droplets.select(droplets.state == TOPOLOGY_CAPILLARY_BRIDGE))
        droplets_film_flow = deepcopy(droplets.select(droplets.state == TOPOLOGY_FILMFLOW))
        droplets_plug_flow = deepcopy(droplets.select(droplets.state == TOPOLOGY_PLUGFLOW))


        # This is the main part for the coalescence algorithm. 
        # It updates the properties of each droplet by its topology according to
        # the annex of the paper [1]. We used the variable names from the annex
        # so it is easier to understand their meaning. 
        # BUG
        # Currently it does not yield the same results as the reference implementation
        # in the file DPM-FuellCellChannel.py. It starts diverging in iteration
        #  `iteration == 1` It seems there are MULTIPLE Bugs as in mutliple topologies
        # show a different behaviour.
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
        droplets =  droplets_emerging + droplets_isolated + droplets_sidewall + droplets_corner + droplets_capillary_bridge + droplets_film_flow + droplets_plug_flow
        # pyperclip.copy(np.array2string(droplets.to_array().flatten(),  separator=', '))
        # TODO Test this function for balancing the force
        droplets, _, _ = force.balance_forces(droplets, channel, velocity_air_inlet, viscosity_air, theta_GDL, theta_wall, theta_hyst)
        # TODO include computation of pressure drop

        
    




