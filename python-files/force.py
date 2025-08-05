import numpy as np

from constants import *

def balance_force(channel_height:float,
                  channel_width: float,
                  velocity_air:np.ndarray,  # u_a, same values as uin
                  density_air:float,        # rhoa
                  viscosity_gas:float,      # mug
                  viscosity_water:float,    # muw
                  velocity_inlet:float,     # uin, 
                  theta_GDL:float,
                  theta_wall:float,
                  theta_hyst:float,
                  number_droplets:int,
                  velocity_droplets:np.ndarray,
                  area_cross_section:np.ndarray,
                  velocity_air_channel_section:np.ndarray,
                  medial_axis:np.ndarray,
                  area_surface:np.ndarray,
                  radius:np.ndarray,
                  area_solid_liquid_coverage:np.ndarray,
                  state:np.ndarray,
                  volume:np.ndarray,
                  height:np.ndarray,
                  length:np.ndarray,
                  length_adhesion_contact_line:np.ndarray,
                  force_drag:np.ndarray,
                  force_adhesion:np.ndarray,
                  tension_water:float=0.072, # sigma
                  ):
    area_cross_section = np.clip(area_cross_section, a_max=channel_height * channel_width)
    P_A = np.copy(area_cross_section)   # TODO rename, to what?

    velocity_air_channel_section = velocity_inlet * np.ones_like(velocity_air_channel_section)
    mask = velocity_droplets > velocity_air_channel_section 
    velocity_droplets[mask] = velocity_air_channel_section[mask]

    # Use mass balance (continuity equation) to find velocity of air
    U_I = (velocity_air_channel_section * channel_height * channel_width) / ((channel_height * channel_width) - P_A)
    
    # Determine pressure force from Bernoulli's equation (pressure to kinetic)
    DP_p = (density_air / 2) * (((U_I - velocity_droplets) ** 2) - (velocity_air_channel_section ** 2))
    
    # Pressure Force = Pressure Difference * Cross section area
    pressure_force = DP_p * P_A
    pressure_force = np.nan_to_num(pressure_force)

    # Determine Shear Force gas-liquid on each droplet (parallel plate with b)
    DP_v = (3 * viscosity_gas * (U_I - velocity_droplets)) / medial_axis
    force_shear = DP_v * area_surface
    force_shear = np.nan_to_num(force_shear)  # Remove NaNs, replacing with 0

     # Shear Force liquid-solid
    force_shear_ls = ((viscosity_water * velocity_droplets) / (radius / 2)) * area_solid_liquid_coverage

    # special case for film flow
    mask1 = state == TOPOLOGY_FILMFLOW
    mask2 = volume > 0
    mask = mask1 & mask2
    force_shear_ls[mask] = (6 * (viscosity_water * velocity_droplets[mask]) / height[mask]) * area_solid_liquid_coverage[mask]

    # total drag force
    force_drag = force_shear + pressure_force + force_shear_ls

    # special case for plug flow
    mask1 = state == TOPOLOGY_PLUGFLOW
    mask2 = volume > 0
    mask = mask1 & mask2
    force_shear_plug = (( 6 * viscosity_water * velocity_inlet ) / channel_height) * (2 * ( channel_height * length[mask]) + 2 * ( channel_width * length[mask])) # N

    DPplug = force_shear_plug / (channel_width * channel_height)

    bp = 0.5 * channel_width
    cp = 0.5 * channel_height

    betap = (( 1/3) - (64 / (np.pi**5)) * ((cp / bp) * np.tanh(np.pi * bp / (2 * cp))))
    DPplug = (velocity_inlet * viscosity_water * length[mask]) / (cp**2 * betap)
    DPplug = np.nan_to_num(DPplug, nan = 0.0, posinf = 0.0, neginf = 0.0)

    #  ADV = advancing angle
    # REC = receding angle
    ADV = theta_GDL * np.ones(number_droplets)
    ADV[state == TOPOLOGY_EMERGING] = theta_GDL
    ADV[state == TOPOLOGY_ISOLATED] = theta_GDL
    ADV[state == TOPOLOGY_SIDE_WALL] = theta_wall
    ADV[state == TOPOLOGY_CORNER] = theta_wall
    ADV[state == TOPOLOGY_CAPILLARY_BRIDGE] = theta_wall
    ADV[state == TOPOLOGY_FILMFLOW] = theta_wall
    ADV[state == TOPOLOGY_PLUGFLOW] = theta_wall

    REC = ADV - theta_hyst
    REC[state == TOPOLOGY_SIDE_WALL] = theta_wall - 1       # hysteresis when not attached to GDL
    REC[state == TOPOLOGY_CAPILLARY_BRIDGE] = theta_wall - 1
    REC[state == TOPOLOGY_FILMFLOW] = theta_wall - 1
    REC[state == TOPOLOGY_PLUGFLOW] = theta_wall - 1

    force_adhesion = tension_water * length_adhesion_contact_line * (np.cos(REC) - np.cos(ADV))

    # special case for film flow
    mask = state == TOPOLOGY_FILMFLOW
    force_adhesion[mask] = tension_water * length_adhesion_contact_line[mask] * (np.cos(REC[mask]) - np.cos(ADV[mask]))

    DP = DP_v + DP_p
    DP[state == TOPOLOGY_PLUGFLOW] = DPplug

    return DP, DPplug


def calc_pressure_drop(channel_width:float,
                        channel_height:float,
                        velocity_inlet:float,
                        viscosity_gas:float,
                        dz:float,
                        DP:np.ndarray):
    bp = 0.5 * channel_width
    cp = 0.5 * channel_height

    betap = ((1/3) - (64 / (np.pi**5)) * (cp / bp) * np.tanh((np.pi * bp) / (2 * cp)))
    DPsinglephase = (velocity_inlet * viscosity_gas * dz) / (cp**2 * betap)
    DP = np.nan_to_num(DP, nan=0.0, posinf=0.0, neginf=0.0) # this should be moved to another part
    DP = np.abs(DP)

    TotalP = np.sum(DPsinglephase) + np.sum(DP)

    Rel_perm = velocity_inlet * viscosity_gas / TotalP
    perm = velocity_inlet * viscosity_gas / np.sum(DPsinglephase)

    return TotalP, Rel_perm, perm, DP


