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



# mini calculations
time_step_fallback = min(1, 0.5 * channel.height / velocity_water)
dz = channel.length / number_cell_nods

# control parameters
time_passed = 0.0
iteration = 0
max_iteration = 1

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

    # water volume injection into the droplet
    droplets = volume_injection.inject_volume_droplets(droplets, time_step)

    # update the coordinates in z direction and the velocities
    # using the momentum balance
    droplets = momentum.balance_momentum_droplets(droplets, time_step, velocity_air_inlet)

    # TODO classification update
    droplets = classification_update.update_classification_droplets(droplets, theta_GDL, channel, film_formation, plug_formation)
    droplets = classification_update.remove_droplets_from_channel(droplets, channel)

    
    store_droplet_array("test_droplets", droplets.to_array(), "new")





old_droplets =read_droplet_array("test_droplets", "old")
new_droplets = read_droplet_array("test_droplets", "new")


print(np.allclose(droplets.to_array(), old_droplets))
