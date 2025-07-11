import numpy as np
from channel import Channel
from pores import Pores

MOLAR_MASS_H2O = 0.018  # kg / mol
FARRADAY_CONSTANT = 96487 # Farraday constant 
DENSITY_WATER = 1e3 # kg / m3
TENSION_SURFACE_WATER = 0.072


def calc_flow_rate(channel: Channel, current_density: float, pores: Pores):
    mass_flow_water = current_density * channel.area_GDL * MOLAR_MASS_H2O / (2 * FARRADAY_CONSTANT)
    volume_flow_water = mass_flow_water / DENSITY_WATER

    volume_flow_water_pore = volume_flow_water / pores.number_pores

    return volume_flow_water, volume_flow_water_pore

def calc_velocity_water(volume_flow_water_pore, pores:Pores):
    return volume_flow_water_pore / pores.pore_area

def calc_flow_rate_from_velocity(velocity_water:float, pores:Pores):
    volume_flow_water_pore = velocity_water / pores.pore_area

    volume_flow_water = volume_flow_water_pore * pores.number_pores

    return volume_flow_water, volume_flow_water_pore
    

def calc_initial_ahesion_force(GDL_contact_angle, wall_contact_angle, hyteresis_contact_angle, pore_radius, surface_tension):
    advancing_contact_angle = GDL_contact_angle
    receding_contact_angle = GDL_contact_angle - hyteresis_contact_angle
    force_adhesion = (24/(np.pi**3)) * surface_tension * 4 * pore_radius * \
          (np.cos(receding_contact_angle) - np.cos(advancing_contact_angle)) # adhesion force (N)
    
    return force_adhesion
