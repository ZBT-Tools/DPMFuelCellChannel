import numpy as np
import typing

def calc_timestep(courant, droplet_velocity, dtorig, dz, uin, drag_forces, adhesion_force):

    # adaptive time step
    adapt_t = courant * (0.001) / droplet_velocity  # D[:, 19]
    adapt_t = np.nan_to_num(adapt_t, posinf = dtorig)
    dt = np.asarray([np.min(adapt_t)])
    
    # NR: What does this condition?y
    # np.nanmax is used, since the max function in matlab ignores nan at zero divide exception
    if np.nanmax(drag_forces / adhesion_force) > 0.999: # D[:, 22] / D[:, 23] 
        dt2 = np.asarray([1e-3])

    if "dt2" not in vars():
        dt2 = dtorig

    dt2 = np.asarray([dt2])
    if np.isclose(dt2[0], 0.0):
        dt2[0] = dtorig
    #dt2[dt2 == 0] = dtorig  # This can be a BUG, since it compares directly with 0
    dt3 = 0.5 * dz / uin    # new addition for transport
    
    dt3 = 0.0                 # remove if transport not needed
    dt3 = np.asarray([dt3])
    if dt3 == 0:
        dt3 = dtorig
    # dt3[dt3 == 0] = dtorig
    dt = min(dt, dt2, dt3)
    dt2 = 0.0

    #dt = 1e-3
    #dt = 1e-4  # activate to set timestep
    
    dt = np.reshape(dt, (1,1))

    return dt

def perform_transport(Cw, Co2, V_air, dt, u_a, Dh2o, dz, Do2, W, H, current_density, T, Tin, Cwin, Oin, Ps, Cz, V_air_in, P):
    # This is in the standard set up not used
            # transport of water vapour explicit
            Cwn = Cw
            Tn = T
            Co2n = np.copy(Co2)
            V_airn = V_air # unnecessary variable, can be deleted
            i = np.arange(start=1, stop=Cz.size-1, step=1)
            # Cw[:, i] = Cwn[:, i] + dt * ((u_a[:, i-1] * Cwn[:, i-1] - u_a[:, i] * Cwn[:, i]) / dz) + dt * (Dh2o[:,i] * ((Cwn[:, i-1] - 2*Cwn[:, i] + Cwn[:, i+1]) / dz**2))
            Cw[i] = Cwn[i] + dt * ((u_a[i-1] * Cwn[i-1] - u_a[i] * Cwn[i]) / dz) + dt * (Dh2o[i] * ((Cwn[i-1] - 2*Cwn[i] + Cwn[i+1]) / dz**2))

            # Transport of temperature
            # TODO

            # Transport of Oxygen
            # Co2[:,i] = Co2n[:, i] + dt * ((u_a[:, i-1] * Co2n[:, i-1] - u_a[:, i] * Co2n[:, i] / dz) + dt * (Do2 * (Co2n[:, i-1] - 2 * Co2n[:, i] + Co2n[:, i+1] / dz**2))) - dt * (((current_density * W * dz) / (4 * 96487)) / (H * W *dz))
            Co2[i] = Co2n[i] + dt * ((u_a[i-1] * Co2n[i-1] - u_a[i] * Co2n[i]) / dz) + dt * (Do2 * (Co2n[i-1] - 2 * Co2n[i] + Co2n[i+1]) / dz**2) - dt * (((current_density * W * dz) / (4 * 96487)) / (H * W *dz))

            # Droplet temperatuer update D[:, 27] = Td

            # Boundary condition update
            T[0] = Tin
            # T[:,0] = Tn[:,0] + dt * ((uin * Tin - u_a[:,0] * Tn[:,0]) / dz) - alphag[:,0] * ((Tin - 2*Tn[:,0] + Tn[:, 1]) / dz**2) * dt
            # T[:,-1] = Tn[:, -1] + dt * ((u_a[:, -2] * Tn[:, -2] - u_a[:, -1] * Tn[:, -1]) / dz) - alphag[:, -1] * (( Tn[:, -2] - 2 * Tn[:, -1] + Tn[:, -1]) / dz**2) * dt
            T[-1] = T[-2]

            # water vapour
            Cw[0] = Cwin
            # TODO Insert intended out commented lines which do not make any sense

            Cw[ -1] = Cwn[-2]
            # Cw[:, -1] = Cwn[:, -1] + dt * ((u_a[:, -2] * Cwn[:, -2] - u_a[:, -1] * Cwn[:, -1] / dz) - dt * (Dh2o[:, -1] * ((Cwn[:, -2] - 2* Cwn[:, -1] + Cwn[:, -1]) / dz**2)) 

            # oxygen concentration
            # Co2n[:, 0] + dt * ((uin * oin - u_a[:, 0] * Co2n[:,0] / dz) - dt *(Do2 * ((Oin -2 * Co2n[:,0] + Co2n[:, 1]) / dz**2) - dt * (((current_density * W * dz) / (4 * 96487) / (H * W *dz)) # missing brackets
            Co2[0] = Oin
            # Co2[:, 0] = Co2n[:, 0] + 2 dt * ((uin * Oin - u_a[:, 0] * Co2n[:, 0]) / dz) - dt * Do2 * (( Oin - 2 * Co2n[:, 0] + Co2n[:, 1]) / dz**2) - dt * (((current_density * W * dz) / (4 * 96487)) / (H * W * dz))
            
            Co2[-1] = Co2n[-2]
            # Co2[:, -1] = Co2n[:, -1] + dt * ((u_a[:, -2] * Co2n[:, -2] - u_a[:, -1] * Co2n[:, -1] / dz) - dt * Do2 * ((Co2n[:, -2] - 2 * Co2n[:, -1] + Co2n[:, -1]) / dz**2) - dt * (((current_density * W * dz) / (4 * 96487)) / (H * W *dz)

            # volume balance
            i = np.arange(1, Cz.size-1, step=1)
            V_air[0] = V_air[0] + V_air_in - V_air[1] - dt * (((current_density * W * dz) / (4 * 96387)) * (8.314 * T[0] / P[0]))
            V_air[ i] = V_air[i] + V_air[i-1] - V_air[i+1] - dt * (((current_density * W * dz) / (4 * 96487)) * (8.314 * T[i] / P[i]))

            V_air[-1] = V_air[-1] + V_air[-2] - V_air[-1] - dt * (((current_density * W * dz) / (4 * 96487 )) * (8.314 * T[-1] / P[-1]))

            uaprox = V_air / (H * W)
            # Ps = Psat(T)
            RH = (Cw * 8.314 * T) / Ps

            return RH
        # end of the if condition Transport == 1

def update_water_flow_rate(number_droplets, droplet_radius, droplet_zcoord, droplet_xcoord, droplet_ycoord, zp, xp, yp, poresize, volume_flow_water_pore, flow_rate):
    for i in np.arange(0, number_droplets):
        # improve speed algorithm
        # TODO insert commented lines

        distance_compare = droplet_radius[i] + (poresize) > np.sqrt((droplet_zcoord[i] - zp)**2 + (droplet_xcoord[i] - xp)**2 + (droplet_ycoord[i]- yp)**2)
        flow_rate[i] = np.sum(distance_compare) * volume_flow_water_pore

        if droplet_zcoord[i] == 1:
            flow_rate[i] = volume_flow_water_pore

        if droplet_zcoord[i] == 0:
            flow_rate[i] = volume_flow_water_pore

    return flow_rate