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
    volume_flow_water_pore = velocity_water * pores.pore_area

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

def calc_thermal_conductivity(temperature:float):
    # temperature in (K)
    return (1.97*10**(-4)) * (temperature**0.858) 

def calc_dynamic_viscosity_air(temp_celsius:float):
    return  (1.691 * 10**(-5)) + (4.984*10**-8 * (temp_celsius)) - (3.187*10**(-11) * (temp_celsius)**2) + (1.319*10**-14 * (temp_celsius)**3) # kg m-2 s-1


# not used in the final code
def calc_nusselt_number(temperature:float, radius:float, velocity_droplets:np.ndarray, velocity_air_inlet:float=10.0, density_air=DENSITY_AIR):
    temp_celsius = temperature - 273.0

    # these are fits of an empirical polynomial
    heat_capacity_air = (1.00926*10**3)-(4.0403*10**(-2) * (temp_celsius)) + (6.1759*(10**(-4)) * (temp_celsius)**2) - (4.097*10**(-7) * (temp_celsius)**3)
    dynamic_viscosity_air =  (1.691 * 10**(-5)) + (4.984*10**-8 * (temp_celsius)) - (3.187*10**(-11) * (temp_celsius)**2) + (1.319*10**-14 * (temp_celsius)**3) # kg m-2 s-1
    thermal_conductivity_air = calc_thermal_conductivity(temperature)  
    return 2 + 0.6 * (heat_capacity_air * dynamic_viscosity_air / thermal_conductivity_air)**(1/3) * ((2 * radius * (velocity_air_inlet - velocity_droplets)* density_air) / (dynamic_viscosity_air))**0.5     # nusselt number




# not used in the final code
def compute_h_conv(temperature:float, radius:float, velocity_droplets:np.ndarray, contact_radius:np.ndarray, velocity_air_inlet:float=10.0):
    """
    Initial value
    """
    Nu = calc_nusselt_number(temperature, radius, velocity_droplets, velocity_air_inlet)
    thermal_conductivity_air = calc_thermal_conductivity(temperature)
    h = 0.5 *  Nu * thermal_conductivity_air /  contact_radius
    # replace ±inf and NaN with zero
    return np.nan_to_num(h, posinf=0.0, neginf=0.0, nan=0.0)


def calc_h_limit(temperature:float, theta_wall:float, channel_height:float,
                    tol:float=1e-12, max_iter:float=100, relax:float=0.7, velocity_air_inlet:float=10.0):
    """
    Solve for film height h (vectorized Newton’s method) and return
    h_lim clipped to [0, channel_height].
    """
    # dimensionless groups
    temperature_celsius = temperature - 273.0
    dynamic_viscosity_air = calc_dynamic_viscosity_air(temperature_celsius)
    Ca = velocity_air_inlet * dynamic_viscosity_air / TENSION_WATER
    A  = DENSITY_AIR * velocity_air_inlet**2 / (4 * TENSION_WATER * (1 - np.cos(theta_wall)))

    # polynomial coefficients (ax^3 + bx^2 + cx + d = 0)
    a = A
    b = 1 + (3 * Ca * channel_height) / (1 - np.cos(theta_wall)) - 2 * A * channel_height
    c = - (3 * Ca * channel_height) / (1 - np.cos(theta_wall)) - 2 * channel_height
    d = channel_height**2

    # define vectorized f and f'
    def f(h):  return a * h**3 + b * h**2 + c * h + d
    def df(h): return 3*a * h**2   + 2*b * h   + c

    # initial guess: small positive
    h = np.zeros_like(velocity_air_inlet)
    # h = np.full_like(velocity_air_inlet, fill_value=channel_height*0.1, dtype=float)
    print(f"h = {h}")
    for i in range(max_iter):
        delta = f(h) / (relax * df(h))
        h_new = h - delta
        if np.all(np.abs(h_new - h) < tol):
            break
        h = h_new

    # clip to [0, channel_height]
    h_clipped = np.clip(h, 0.0, channel_height)
    return h_clipped