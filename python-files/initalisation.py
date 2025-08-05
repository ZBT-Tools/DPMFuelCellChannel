import numpy as np
from channel import Channel
from pores import Pores
from constants import *

# MOLAR_MASS_H2O = 0.018  # kg / mol
# FARRADAY_CONSTANT = 96487 # Farraday constant 
# DENSITY_WATER = 1e3 # kg / m3
# TENSION_SURFACE_WATER = 0.072


def calc_flow_rate(channel: Channel, current_density: float, pores: Pores):
    """
    Calculate the total and per-pore volume flow rate of water based on current density.

    Parameters:
        channel (Channel): Object representing the channel with area_GDL attribute.
        current_density (float): The current density in A/m^2.
        pores (Pores): Object representing the porous structure, with number_pores attribute.

    Returns:
        tuple:
            volume_flow_water (float): Total volume flow rate of water (m^3/s).
            volume_flow_water_pore (float): Volume flow rate of water per pore (m^3/s).
    """
    mass_flow_water = current_density * channel.area_GDL * MOLAR_MASS_H2O / (2 * FARRADAY_CONSTANT)
    volume_flow_water = mass_flow_water / DENSITY_WATER

    volume_flow_water_pore = volume_flow_water / pores.number_pores

    return volume_flow_water, volume_flow_water_pore

def calc_velocity_water(volume_flow_water_pore, pores:Pores):
    """
    Calculate the velocity of water through a single pore.

    Parameters:
        volume_flow_water_pore (float): Volume flow rate through a single pore (m^3/s).
        pores (Pores): Object representing the porous structure, with pore_area attribute.

    Returns:
        float: Water velocity in the pore (m/s).
    """
    return volume_flow_water_pore / pores.pore_area

def calc_flow_rate_from_velocity(velocity_water:float, pores:Pores):
    """
    Calculate the total and per-pore volume flow rate of water based on velocity.

    Parameters:
        velocity_water (float): Water velocity through a pore (m/s).
        pores (Pores): Object representing the porous structure, with
                       pore_area and number_pores attributes.

    Returns:
        tuple:
            volume_flow_water (float): Total volume flow rate of water (m^3/s).
            volume_flow_water_pore (float): Volume flow rate through a single pore (m^3/s).
    """
    volume_flow_water_pore = velocity_water / pores.pore_area

    volume_flow_water = volume_flow_water_pore * pores.number_pores

    return volume_flow_water, volume_flow_water_pore
    

def calc_initial_ahesion_force(GDL_contact_angle:float,
                               hyteresis_contact_angle:float,
                               pore_radius:float,
                               surface_tension:float):
    """
    Calculate the initial adhesion force between the pore wall and water.

    Parameters:
        GDL_contact_angle (float): Advancing contact angle (in radians).
        hyteresis_contact_angle (float): Contact angle hysteresis (in radians).
        pore_radius (float): Radius of the pore (in meters).
        surface_tension (float): Surface tension of water (N/m).

    Returns:
        float: Adhesion force in newtons (N).

    Raises:
        ValueError: If the calculated adhesion force is NaN.
    """
    advancing_contact_angle = GDL_contact_angle
    receding_contact_angle = GDL_contact_angle - hyteresis_contact_angle
    force_adhesion = (24/(np.pi**3)) * surface_tension * 4 * pore_radius * \
          (np.cos(receding_contact_angle) - np.cos(advancing_contact_angle)) # adhesion force (N)
    
    if np.isnan(force_adhesion):
        raise ValueError("NaN values in force adhesion")
    return force_adhesion
