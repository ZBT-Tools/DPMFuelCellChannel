import numpy as np

def perform_transport(concentration_water, Co2, V_air, dt, u_a, Dh2o, dz, Do2, W, H, current_density, T, Tin, concentration_waterin, Oin, Ps, Cz, V_air_in, P):
    # This is in the standard set up not used
    # transport of water vapour explicit
    concentration_water_old = np.copy(concentration_water)
    Co2n = np.copy(Co2)
    i = np.arange(start=1, stop=Cz.size-1, step=1)
    # concentration_water[:, i] = concentration_watern[:, i] + dt * ((u_a[:, i-1] * concentration_watern[:, i-1] - u_a[:, i] * concentration_watern[:, i]) / dz) + dt * (Dh2o[:,i] * ((concentration_watern[:, i-1] - 2*concentration_watern[:, i] + concentration_watern[:, i+1]) / dz**2))
    concentration_water[i] = concentration_water_old[i] + dt * ((u_a[i-1] * concentration_water_old[i-1] - u_a[i] * concentration_water_old[i]) / dz) + dt * (Dh2o[i] * ((concentration_water_old[i-1] - 2*concentration_water_old[i] + concentration_water_old[i+1]) / dz**2))

    # Transport of Oxygen
    Co2[i] = Co2n[i] + dt * ((u_a[i-1] * Co2n[i-1] - u_a[i] * Co2n[i]) / dz) + dt * (Do2 * (Co2n[i-1] - 2 * Co2n[i] + Co2n[i+1]) / dz**2) - dt * (((current_density * W * dz) / (4 * 96487)) / (H * W *dz))

    # Boundary condition update
    # TODO: What does it? It does not make any sense
    # von Neumann Boundary Condition set to zero
    # Transport rauslassen, da es in einem anderen Modul schon implementiert
    # ist. Priorisiere es auf niedrig, nur drin behalten für einen Abgleich
    T[0] = Tin
    T[-1] = T[-2]

    # water vapour
    concentration_water[0] = concentration_waterin
    concentration_water[ -1] = concentration_water_old[-2]

    # oxygen concentration
    Co2[0] = Oin            
    Co2[-1] = Co2n[-2]

    # volume balance
    i = np.arange(1, Cz.size-1, step=1)
    V_air[0] = V_air[0] + V_air_in - V_air[1] - dt * (((current_density * W * dz) / (4 * 96387)) * (8.314 * T[0] / P[0]))
    V_air[ i] = V_air[i] + V_air[i-1] - V_air[i+1] - dt * (((current_density * W * dz) / (4 * 96487)) * (8.314 * T[i] / P[i]))

    V_air[-1] = V_air[-1] + V_air[-2] - V_air[-1] - dt * (((current_density * W * dz) / (4 * 96487 )) * (8.314 * T[-1] / P[-1]))

    uaprox = V_air / (H * W)
    # Ps = Psat(T)
    RH = (concentration_water * 8.314 * T) / Ps

    return RH, V_air, concentration_water

def transport_water(concentration_water, number_cells, time_step, velocity_air, dz, diffusion_coeff_water, concentration_waterin):
    concentration_water_old = np.copy(concentration_water)

    # index set for the interior
    i = np.arange(start=1, stop=number_cells, step=1)
    # compute advection term
    advection_term =  ((velocity_air[i-1] * concentration_water_old[i-1] - velocity_air[i] * concentration_water_old[i]) / dz)
    # compute diffusion term
    diffusion_term = (diffusion_coeff_water[i] * ((concentration_water_old[i-1] - 2*concentration_water_old[i] + concentration_water_old[i+1]) / dz**2))

    # perform the an explicit time step
    concentration_water[i] = concentration_water_old[i] + time_step * advection_term + time_step * diffusion_term

    # apply boundary conditions
    concentration_water[0] = concentration_waterin
    concentration_water[ -1] = concentration_water_old[-2]

    return concentration_water

def transport_oxygen(number_cells, channel_width, channel_height, dz, concentration_oxygen, time_step, velocity_air, current_density, diffusion_coef_oxygen, oxygen_inlet):
    # Transport of Oxygen
    i = np.arange(start=1, stop=number_cells, step=1)
    area_cell = channel_width * dz
    volume_cell = channel_height * channel_width * dz
    concentration_oxygen_old = np.copy(concentration_oxygen)
    # velocity_air = u_a
    advection_term = ((velocity_air[i-1] * concentration_oxygen_old[i-1] - velocity_air[i] * concentration_oxygen_old[i]) / dz)
    diffusion_term = diffusion_coef_oxygen[i] * (concentration_oxygen_old[i-1] - 2 * concentration_oxygen_old[i] + concentration_oxygen_old[i+1]) / dz**2
    forcing_term =  ((current_density * area_cell) / (4 * 96487)) / volume_cell

    concentration_oxygen[i] = concentration_oxygen_old[i] + time_step * advection_term + time_step * diffusion_term + time_step * forcing_term

    # what is the reason for this boundary conditions?
    concentration_oxygen[0] = oxygen_inlet         
    concentration_oxygen[-1] = concentration_oxygen_old[-2]

    return concentration_oxygen


# The volume air flow is not used in the original code
# it was just dead code. I included the refactored, if it is
# necessary to add it once more.
def update_volume_flow_air(current_density, number_cells, temperature, pressure, volume_air_flow, volume_air_flow_inlet, time_step, channel_width, dz):
    # volume balance
    i =np.arange(start=1, stop=number_cells, step=1)
    current = current_density * channel_width * dz
    forcing_term = current / (4 * 96487 ) * (8.314 * temperature / pressure)
    volume_air_flow[0] = volume_air_flow[0] + volume_air_flow_inlet - volume_air_flow[1] - time_step * forcing_term[0]
    volume_air_flow[ i] = volume_air_flow[i] + volume_air_flow[i-1] - volume_air_flow[i+1] - time_step * forcing_term[i]

    volume_air_flow[-1] = volume_air_flow[-2] - time_step * forcing_term[-1]

    return volume_air_flow

def transport_aerosol(concentration_water,
                      concentration_oxygen,
                    time_step,
                    velocity_air,
                    diffusion_coef_water,
                    dz,
                    diffusion_coef_oxygen,
                    channel_width,
                    channel_height,
                    current_density,
                    concentration_water_inlet,
                    oxygen_inlet,
                    number_cells,
                    temperature,
                    pressure_saturated_vapor):
    
    concentration_water_updated = transport_water(concentration_water, number_cells, time_step, velocity_air, dz, diffusion_coef_water, concentration_water_inlet)
    concentration_oxygen_updated = transport_oxygen(number_cells, channel_width, channel_height, dz, concentration_oxygen, time_step, velocity_air, current_density, diffusion_coef_oxygen, oxygen_inlet)
    RH = (concentration_water * 8.314 * temperature) / pressure_saturated_vapor

    return RH, concentration_oxygen_updated, concentration_water_updated