import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix, triu
import matplotlib.pyplot as plt
import csv
from store_hdf5 import save_data_to_hdf5, store_droplet_array
import pyperclip


# from util import calc_timestep, perform_transport, update_water_flow_rate, inject_volume, balance_momentum, update_classification, collide_droplets, mark_coalescence_pairs, emerge_droplets, split_droplets, update_emerging_droplets, update_F2, update_F3, update_F4, update_F5, update_F6
from util import *
from time_functions import calc_time_step as calc_timestep
import water_flow_rate as wfr
import volume_injection
import momentum
import classification_update

# np.seterr(invalid='raise') # raises error instead of warnings for division errors

# Model initialisation
## Model Visualisation and Saving Settings
repeatmax = 1

# ignore zero division in output and Nan
np.seterr(divide='ignore', invalid='ignore')

# insert for loop which repeats the running of the model,
# later it will be extended to use several runs, but at first only one run
for repeat in range(repeatmax):
    sid = repeat
    max_iter = 2
    Snew = np.zeros((max_iter, 4))
    x_positions = np.zeros((70, max_iter))
    y_positions = np.zeros((70, max_iter))
    z_positions = np.zeros((70, max_iter))
    no_droplets = []
    volume_droplets = []
    topologies = []


    print(f"Starting Run Number: {repeat}") # TODO replace the 1 with repeat later. DONE
    # Those variables are used for the control of the program, currently those are only
    # 1/0 values. TODO: Replace it with Boolean values
    # TODO: check clear variables
    vtk = True                    # Vtk plotting of results at each time step
    vtkplot = True                 # how many iterations to skip for vtk saving
    serpentine_plot = False         # Vtk plotting in serpentine arrangement
    coalescence = True             # Droplet colision and merge Algorithm

    transport = True            # Transport Algorithm on (1 for on) (IN PROGRESS) TODO: What is this?
    evaporation = False             # Evaporation Algorithm on (1 for on) (IN PROGRESS) TODO: What is this?
    condensation = False            # Condensation Algorithm (IN PROGRESS) TODO: Does it need to be included?
    film_formation = True          # Film Formation Regime (1 for on)
    plug_formation = True          # Plug Formation Regime (1 for on)
    ct = 0                      # Iteration counter
    saveresults = False             # Turn on to save results in .csv and .vtk of final time step
    Savefilename = "results_"   # template for the file name to save results
    timeplot = False                # If you want to see transient Saturation, WCR, pressure
    vdclimit = 2                # After how many interation to plot the surface
    gridRes = 50                # maximum resolutoin for grid (slow plotting)

    ## Model Initial and Boundary Conditions

    # Channel Dimensions
    channel_height = 0.001                   # channel height (m)
    channel_width = 0.001                   # channel width (m)
    channel_length = 0.01                    # channel length (m)
    # TODO: What means the following line in the original code?
    # L = channel_length(repeat)

    xmin = 0                    # min xaxis
    xmax = channel_width                    # max xaxis
    ymin = 0                    # min yaxis
    ymax = channel_height                    # max yaxis

    # GDL and Channel Wetting Properties
    theta_GDL = 120 * (np.pi / 180)     # GDL contact angle (radians)
    theta_wall = 70 * (np.pi / 180)     # wall contact angle (radians)
    theta_hyst = 25 * (np.pi / 180)     # contact angle hyteresis (radians)

    # Discretise channel points for transport and regime plotting along channel
    nz = 10                     # number of nodes
    dz = channel_length / nz                 # cell size
    Cz = np.arange(0,channel_length + dz,dz)      # location of nodes, endpoints included

    # Electrochemical Operating Parameters
    # TODO: What does the following (commented out) line in the original code:
    # Sto = OPC(repeat, 2) % Stochiometry of o2 reduction reaction (read from file)
    Sto = 2                     # Stochiometry
    Active_Area = channel_length * channel_width * 2     # Active Area (L*W) + 2 half channel ribs = 2 * L * W TODO: What does this mean?
    Active_Area = 1.5125e-05    # Or specify cell cross section
    # current = OPC(repeat, 1) * Active_Area # Specify current externally
    current = 1e4 * Active_Area # Operating current (must change numerical value)
    current_density = current / Active_Area # Current density based on active area

    # Operating Parameters needed for transport algorithm
    xo2 = 0.21                  # fraction of O2
    xN2 = 1 - xo2               # fraction of N2
    RHi = 1                     # Inlet RH TODO: What does this variable
    RHd = 1                     # Domain RH TODO: What does this variable?

    # Temperature are in Kelvin (K) up to 0.15K
    Tin = 70 + 273              # Inlet Air Temperature (K)
    Tdin = 70 + 273             # Droplet temperature (K)
    Tdomain = 70 + 273          # Temperature of Domain (K)
    Pin = 120000                # Inlet Pressure (Pa)
    T = Tdomain * np.ones(Cz.size)    # Nodal temperature of domain
    # define anononymous function, which is later used several times
    # Saturated vapour pressure equation (Pa), TODO: make clear what does it means
    Psat = lambda T: np.exp(34.494 - (4924.99 / ((T-273) + 237.1))) / (((T-273) + 105) ** 1.57)
    Ps = Psat(T)                # Initialising Psat in domain
    Pv = RHd * Ps               # Initialising vapour pressure in domain
    Pvin = RHi * Psat(Tin)      # Calculating water vapor pressure in inlet
    Cwin = Pvin / (8.314 * Tin) # Calculating water concention inlet (mol / m3)
    Cw = Pv / (8.314 * T)       # Determine water concentration in domain (mol / m3)
    xw = Pv / Pin               # Water mol fraction
    # TODO Check the size of the expression, it's confusing if it is a scalar or an array
    u_sto = (Sto / xo2) * ((current_density * channel_width * channel_length) / (4 * 96487)) * ((8.314 * Tin) / (Pin - Pvin)) * (1/(channel_height*channel_width)) # stochiometric air velocity (m/s)
    Oin = ((xo2 * (Pin - Pvin)) / (8.314 * Tin)) # oxygen concentration at inlet
    N2 = (0.79 / 0.21) * Oin    # Nitrogen concentration
    rhow = 1e3                  # density of water (kg / m3)
    rhoa = 1                    # density of air (kg/m3)
    sigma = 0.072               # surface tension of water
    w_c = np.zeros(Cz.size)     # water in channel segments
    Sw_c = w_c                   # Saturation of water in channel segments


    ## Two phase Droplet Injection Parameters
    # Number of Injection points (i.e. number of discrete water clusters in GDL
    # TODO: Insert commented out lines
    npores = np.round(7*(channel_width * channel_length *1000000)) # set number of injection pores (7 clusters / mm2)
    npores = int(npores) # Python expects in integer

    # ========== Specify the pore size and location ========== 
    Rpmax = (50e-6)/2           # maximum pore radius
    #Rpmax = 100e-6             # maximum pore radius (VoF compare) commented out in the orignal
    # create a seed for replication, the original matlab code does not include a seed
    np.random.seed(42)
    # xp = np.random.rand(npores) * (channel_width-2 * Rpmax) + Rpmax # x coord of poores ensures no pore touches wall due to Rpmax
    xp = np.linspace(Rpmax, channel_width - Rpmax, npores) # adjust for debugging
    # xp = np.random.rand(npores) * channel_width   # x coord of pores (random)  - commented out in original file
    # xp = np.ones(npores) * (channel_width / 2)    # x coord of pores (ordered) - commented out in original file
    yp = np.zeros(npores)       # y coord of pores (set to zero)
    #zp = np.random.rand(npores) * (L / 1.0005) # z coord of pores (random along channel)
    zp = np.linspace(0,1, npores) * (channel_length / 1.0005) # adjust for debuggin
    #zp = np.ones(npores) * L / 2   # z coord of pores (ordered)
    # TODO: include the lines for reading the csv


    # ========== Preallocate of droplet data ========== 
    poresize = np.ones(npores) * Rpmax # Assign Rpmax to all the pores
    Vd = np.zeros(poresize.size)            # volume of droplets
    Rc = poresize                           # contact radius
    Rd = poresize                           # radius
    h = np.ones(poresize.size) * 1e-9       # height
    b = np.zeros(poresize.size)             # medial axis
    Lc = np.zeros(poresize.size)            # characteristic length (wall transition)
    Ld = np.zeros(poresize.size)            # length droplet in z direction
    E = np.zeros(poresize.size)             # Equation number
    v_evap = np.zeros(poresize.size)        # evaporation volume
    A_surf = np.zeros(poresize.size)        # area covering GDL surface
    A_sl = np.zeros(poresize.size)          # solid liquid area coverage
    flow_l = np.zeros(poresize.size)        # flow rate into droplet
    u_d = np.zeros(poresize.size)           # velocity of droplets
    u_i = np.zeros(poresize.size)           # velocity of air above droplets
    u_ac = np.zeros(poresize.size)          # velocity of air in channel section
    As = np.zeros(poresize.size)            # surface area of droplets
    Ac = np.zeros(poresize.size)            # cross section area droplet
    Lad = np.zeros(poresize.size)           # length of adhesion contact line
    Fdrag = np.zeros(poresize.size)         # drag force
    Fadhesion = np.zeros(poresize.size)     # adhesion force
    theta_app = np.zeros(poresize.size)     # apparent contact angle
    Rp = np.ones(poresize.size) * poresize  # radius of pore
    hlim = np.ones(poresize.size)           # height limit of slug
    Td = np.ones(poresize.size) * Tdin      # TODO: Temperature of what?


    # Determine initial adhesion force based on advancing receding contact angles
    adv = theta_GDL                         # advancing contact angle
    rec = theta_GDL - theta_hyst            # receding contact angle
    Lad = 2 * Rp                            # contact line normal to flow (adhesion force length)
    Fadhesion = (24/(np.pi**3)) * sigma * 2 * Lad * (np.cos(rec) - np.cos(adv)) # adhesion force (N)

    # ========== Water Flow Rates by current density ========== 

    #mass_flow_water = 1e-6                 # Set water injection rate by mass flow rate (kg/s)
    mass_flow_water = (current_density * channel_width * channel_length * 0.018)/(2*96487) # Set water injection rate by current density (m3/s)
    volume_flow_water = mass_flow_water / rhow # convert mass to volume flow (m3/s)
    #volume_flow_water = ((2400/3600)*10**-6)/1000  # set water injection rate by volume flow rate (m3s/s)
    volume_flow_water_pore = volume_flow_water / npores # volume flow per pore (m3 / s*pore)
    velocity_flow_water = volume_flow_water_pore / (np.pi * poresize**2) # velocity of water in each pore (m/s)
    u_w = velocity_flow_water               # velocity of water  in each pore (m/s)
    u_wav = u_w[0]                          # TODO: What's that?

    # ========== Water Injection by Velocity ==========
    u_wav = 0.1                             # uncomment to set water velocity per pore explicit, original file uncommented

    # Used when flow rate is specified
    volume_flow_water_pore = u_wav * (np.pi * (poresize[0]**2)) # m / s * pore
    volume_flow_water = volume_flow_water_pore * npores

    # Assign a flow rate to each pore
    flow_l = np.ones(poresize.size) * volume_flow_water_pore    # m3/ s* pore

    #========== Preallocate Droplet storage Array ========== 
    # with original pore values saved in Dorig TODO: Make the storage model in Matlab clear
    Dorig = np.asarray([Vd, flow_l, xp, yp, zp, E, Rd, Rc, Rp, h, b, Lc, Ld, As, Ac, Lad, A_surf, A_sl, v_evap, u_d, u_i, u_ac, Fdrag, Fadhesion, theta_app, hlim, Td])
    D = np.copy(Dorig.transpose()) # save pore injection conditions in Dorig

    # save data droplets
    
    Dorig = Dorig.transpose()
    # D is the main 70x27 array. Each Line is one droplet (so 70 lines) and this keep track of the changes
    # while Dorig uses the start values

    # Fuel Cell Dimensions (not used)
    GDLy = 200e-6                           # Thickness of GDL (unused)
    MPLy = 10e-6                            # Thickness of MPL (unused)
    CLy = 10e-6                             # Thickness of CL  (unused)

    # Physical Properties of cell
    Do2 = 2.19e-5                           # Diffusion coefficient of oxygen in nitrogen (m2/s)
    Dh2o = 21.6*10**(-6) * (1 + (0.0071 * (T-273))) # Diffussion coeffficient of water vapour (m2 /s)
    Cpg = (1.00926*10**3)-(4.0403*10**(-2) * (T-273)) + (6.1759*(10**(-4)) * (T-273)**2) - (4.097*10**(-7) * (T-273)**3) # heat capacity of air
    Cpw = 4181                              # heat capacity water (J K-1 g-1) (unused)
    rhog = Pin / (287.058 * T)              # density of air (kg/m3) (unused)
    kg = (1.97*10**(-4)) * (T**0.858)       # thermal conductivity of air (W m-1 K-1)
    alphag = kg / (Cpg * rhog)              # thermal diffusivity of air (W m-1 K-1) (unused)
    mug = (1.691 * 10**(-5)) + (4.984*10**-8 * (T-273)) - (3.187*10**(-11) * (T - 273)**2) + (1.319*10**-14 * (T-273)**3) # kg m-2 s-1
    hlv = ((-2.5464 * D[:, 26]) + 2503.6) * 1000 # latent heat of vaporisation / condensation (KJ / kg) TODO This will result in a bug, since it access D
    muw = 0.0006539                         # viscosity of water (kg m-2 s-1)
    Mw = 0.018                              # molecular mass kg/mol (unused)

    
    # ========== Initialise Species Matrix (Transport) ========== 
    # T, O2, H20

    #Tdin = 60 + 278                        # temperature of Inlet air (K) -- commented out in original
    #Tdomain = Tin                          # Make domain same as inlet 
    Co2 = np.ones(Cz.size) * Oin            # Concentration of O2 (mol/m3)
    # Co2 = np.zeros(Cz.size) * Oin         # zeros (mol/m3)
    # T = np.ones(Cz.size) * Tdomain        # Preallocate domain T
    P = np.ones(Cz.size) * Pin              # Preallocate domain P

    # Droplet Temperature (Evaporation)
    # Td = np.ones(D[:,0].size) *Tdin
    x_o2 = Co2 * (8.314 * T) / P
    Saturation = np.zeros(Cz.size)


    # ========== Set Air Inlet Velocity ========== 
    uin = u_sto                             # air velocity based on stochiometry and current density (m/s)
    uin = 10                                # air velocity based on set value (m/s)
    # IF air velocity (uin = 0), air must flow induced by growth of droplets
    # uin = (volume_flow_water / (H*channel_width) * dt # i.e. injection of droplets must cause air flow

    u_a = np.ones(Cz.size) * uin            # assign velocity to channel points (unused)
    V_air_in = uin * (channel_height * channel_width)               # volume flow of air in (unused)
    V_air = u_a * ( channel_height * channel_width)                  # volume flow of air in each segment (unused)

    # Find where the location is less than the channel points
    Location_Evap = D[:, 4][:, np.newaxis] > Cz  # [:, np.newaxis] reshapes Cz to align with D[:, 5] for broadcasting

    # Find the first occurrence of 1 (True) in each row
    i_evap = np.argmin(Location_Evap, axis=1)

    # Extract corresponding values from Cw and T, converting them to column arrays
    Cbulk = Cw[i_evap]
    Tbulk = T[i_evap]
    # # This is a possible bug since Cz has a different shape than D
    # # After testing: Yes, it is
    # Location_Evap = D[:, 4] > Cz            # find where the location is less than the channel points. This is an array of booleans and not 0-1 like in matlab
    # i_evap = np.argmin(Location_Evap != 1, axis=1) # find the first true value in each row (i_evap) 

    # Cbulk = Cw[i_evap].T                     # converting row to column array for droplet evaportaion assesment
    # Tbulk = T[i_evap].T                     # same ?
    # the following line is definitely a BUG with D
    Nu = 2 + 0.6 * (Cpg[0] * mug[0] / kg[0])**(1/3) * ((2 * D[:, 6] * (u_a[0] -D[:,19])* rhoa) / (mug[0]))**0.5     # nusselt number
    h_conv = Nu * kg[0] / (2 * D[:, 7]) # convective heat transfer coeffficient
    h_conv = np.nan_to_num(h_conv, posinf=0.0, neginf = 0.0) # this does not make sense NR

    ## Balacne Viscous, Intertial and Capilary Shear Forces (Film Formation == 1)

    Ca = uin * mug[0] / sigma
    A = (rhoa * (uin**2)) / (4 * sigma * (1-np.cos(theta_wall)))
    # coefficients for equation
    a = A
    b = 1 + (3 * Ca * channel_height /(1- np.cos(theta_wall))) - (2 * A * channel_height)
    c = - ( 3* Ca * channel_height / (1 - np.cos(theta_wall))) - (2 * channel_height)
    d = channel_height**2

    # Newton iteration to solve
    f  = lambda h: a * (h**3) + b * (h**2) + c * h + d
    df = lambda h: (3 * a * h**2) + 2 * b * h + c

    h = np.ones(np.size(uin)) * 0.0 # = 0 # really?
    holde = h
    h1 = h
    hnew = holde + 10000

    f1_error = 1e-9
    iter_i = 0
    w = 0.7

    # TODO In the Newton Iteration there is a bug, check it
    # while np.sqrt(np.abs(np.transpose(holde-hnew) @ (holde - hnew))) > 1e-12: # solving the height equation (NEwton Method)
    #     hnew = h1 - f(h1) / (w * df(h1))  #  np.linalg.solve(w * df(h1), f(h1)) not working since it is 1d
    #     holde = h1
    #     h1 = hnew
    #     iter_i += 1


    while (np.abs(holde- hnew) > 1e-12):
        hnew = h1 - f(h1) / ( w * df(h1))
        holde = h1
        h1 = hnew
        iter_i += 1

    h1 = np.minimum(h1, channel_height)  # Cap values in h1 to channel_height (if h1 > channel_height, set it to channel_height)
    h1 = np.maximum(h1, 0)  # Cap values in h1 to 0 (if h1 < 0, set it to 0)

    hlim = np.ones(poresize.size) * h1 # maximum height before deformation in capillary brdige
    D[:, 25] = hlim
    Dorig[:, 25] = hlim # height limit for each droplet based on the external forces

    ## ========== Simulation Time Integration Setting ==========
    dt = 1e-7               # timestep (may be unstable for too large flow rate)
    dtorig_i = 1            # original timestep NR: What's that?
    #dtorig_i = 0.5 * channel_height / uin # if air velocity is high (0.5 courant number) - remove for limiting time step
    dt3 = 0.5 * channel_height / u_wav   # if water velocity is high
    dtorig = min(dtorig_i, dt3) # finds the minimum between the two
    dt2 = dtorig

    # dtorig = 1e-3         # alternatively, set the max time step

    Evap = 0                # initialise evaporation
    V_evap = 0              # Initialise evaporation
    ic = 0                  # iteration coutner
    plotlim = 1             # plotting limit (how many timesteps to skip
    vtkploti = 0            # NR: What's that?
    plotlimcounter = 0      # plotting limit coutner
    write_count = 0         # NR: What's that?
    av_vol_fraction = 0
    maxdroplets = 10000     # determine exit condition of divergence of model

    # Determine simulation time defined by 1 Channel volume of water injected
    Channel_Volume = channel_height * channel_width * channel_length                   # Channel Volume (m3) TODO: Check if unit is correct
    endtime = 3 * (Channel_Volume / volume_flow_water) # Simulation will stop at this time (now 3 time longer to be able to get better time average)
    # endtime = 100                             # alterantively, set endtime
    t = 0.0                                       # initial time
    time_value =0                               # time coutner
    nwrite = 2                                  # change number to change write interval
    write_precision = 1 * 10**(-nwrite)
    timer_tic = 0                               # NR: What's that?
    timer_tic_coal = 0
    courant = 0.1
    visualiseDropletCounter = 0
    
    np.set_printoptions(floatmode="unique", threshold=np.inf)
    
    ## Start time Intergration
    for tt in range(max_iter): # maximum time loop
        # Initialise simulation with droplets already present
        print(f"+++ Start Iteration {tt} +++")
        
        
        dt = calc_timestep(courant=courant, droplet_velocity=D[:, 19], time_step_fallback=dtorig, dz=dz, uin=uin, drag_forces=D[:, 22], adhesion_force=D[:,23])
        # t = np.reshape(np.asarray(t, dtype=np.float64), (1,1))
        t += dt
        if t > endtime:
            break
        ic += 1
        plotlimcounter += 1
        
        if transport: # solves trasnport equations if transport == 1
            # TODO update to new function transport_aerosol
            RH, _, _ = perform_transport(Cw, Co2, V_air, dt, u_a, Dh2o, dz, Do2, channel_width, channel_height, current_density, T, Tin, Cwin, Oin, Ps, Cz, V_air_in, P)

        ## Droplet Transport and update
        # Search all injection points to see if droplet is being injected into
        # amend July 2021: (only search those point that are within the search radius, i.e.
        # create new search radius function
        search_radius = 4 * D[:, 6] # i.e. search radius is 4 times the droplet radius

        # timer_tic += 1
        # timer_tic = 1   # NR: Häää???

        # if timer_tic == 1:
        if D.shape[0] > 1:
            D[:, 1] = wfr.update_water_flow_rate(D.shape[0], droplet_radius=D[:, 6], droplet_zcoord=D[:,4], droplet_xcoord=D[:,2], droplet_ycoord=D[:,3],
                                                zp=zp, xp=xp, yp=yp, radius_pores=poresize, volume_flow_water_pore=volume_flow_water_pore)
                
        # store_droplet_array("test_droplets", D, f"old-{tt}")
        # timer_tic = -1
        # end of the if condition timer_tic == 1
        
        ## ========== Injection volume balance ========== 
        D[:, 0], mask_positive_volume = volume_injection.inject_volume(volume_droplets=D[:, 0], volume_evaporation=D[:, 18], water_flow_rate=D[:,1], time_step=dt)
        D = D[mask_positive_volume, :]
       
        # ========== Momentum Balance (Newton Second Law) ========== 
        D[:, 19], D[:, 4] = momentum.balance_momentum(
            force_drag=D[:, 22], force_adhesion=D[:, 23], 
            volume_droplet=D[:, 0], density_water=rhow, 
            time_step=dt, velocity_droplet=D[:, 19], 
            mask_plugflow=D[:, 5] == 7, velocity_inlet=uin, 
            zcoord_droplets=D[:, 4])

        
        ## ========== After water injection, update classifications ==========
    
        # Hier wird eine Fall Unterscheidung gemacht
        new_topologies = classification_update.update_classification(
            state_droplets= D[:, 5], 
            volume_droplets= D[:, 0],
            contact_angle_GDL = theta_GDL,
            apparent_contact_angle = D[:, 24],
            xcoord_droplets= D[:, 2], 
            ycoord_droplets= D[:, 3],
            radius_droplets= D[:, 6],
            height_droplets = D[:, 9],
            characteristic_length_droplets= D[:, 11],
            height_limit_slug= D[:, 25],
            flow_rate_droplets= D[:, 1],
            xmax= xmax,
            ymax=ymax,
            film_formation=film_formation,
            plug_formation=plug_formation)
        
        D[:, 5] = new_topologies
        

        # remove droplets outside of the channel
        mask = classification_update.select_removed_water(zcoord_droplets=D[:, 4],
                                                          length_droplets=D[:, 12],
                                                          length_channel= channel_length)
        
        D = D[np.invert(mask), :]
        water_cond = np.ones(D.shape[0])

        

        # D, water_cond = update_classification(D, theta_GDL, channel_width, channel_height, channel_length, plug_formation, film_formation)
        
        ## ========== Coalescence Algorithm ========== 
        print(f"Iteration: {tt} -- Droplets: {D.shape}")
        if coalescence:
            if D.shape[0] > 1:
                d1, d2 = mark_coalescence_pairs(D.shape[0], D)
                # pyperclip.copy(np.array2string(d2.flatten(), separator=', '))
                
                print(f"Shape of droplets before collision: {D.shape}")
                D = collide_droplets(D, d1, d2, water_density=rhow, poresize=poresize, H=channel_height)
                print(f"Shape of droplets after collision: {D.shape}")
                pyperclip.copy(np.array2string(D.flatten(),  separator=', '))
                

            D = emerge_droplets(droplets=D, pores_zcoord=zp, pores_xcoord=xp,
                                pores_ycoord=yp, poresize=poresize,
                                original_droplets=Dorig, maxdroplets=maxdroplets)
            
            
            # TODO: Fix this issue, that D1 is needed later
            D1 = np.where(D[:, 5] == 1)[0]         # Find all droplets that use stage 1

            F0, F1, F2, F3, F4, F5, F6, F7 = split_droplets(D)
            F1_As = lambda R, h: 2 * np.pi * R * h              # surface area
            F1_Ac_90 = lambda R, theta_app: np.pi * R**2 - ((R**2 / 2) * ((2 * (np.pi - theta_app)) - np.sin(2 * (np.pi - theta_app))))

            ## Update Droplet Geometric Parameters
            # F[:, 16] = np.pi * Rpmax**2       # Surface Area GDL coverage
            ## Emerging (constant contact Radius) (CCR)
            if F1.size != 0:
                F1 = update_emerging_droplets(F1, D1, channel_height, theta_GDL)
               
            if F2.size != 0:
                F2 = update_F2(F2, theta_GDL, channel_height)
            
            ## Side Wall
            if F3.size != 0:
                F3 = update_F3(F3, theta_wall, theta_GDL, channel_width, xmin, xmax, ymin)

            ## Corner
            if F4.size != 0:
                F4 = update_F4(F4, theta_wall, channel_width, ymax, xmin, xmax)

            ## Capillary bridge

            if F5.size != 0:
                F5 = update_F5(F5, channel_width, theta_wall, channel_height)

            ## Plug # empty for now # NR: What does it mean? Is the code dead?
            if F6.size != 0:
                F6 = update_F6(F6, uin, mug, sigma, rhoa, theta_wall, channel_height, channel_width)

            if F7.size != 0:
                F7 = update_F7(F7, channel_width, channel_height, theta_wall)
                
            
            D = combine_droplets(D.shape[1], F1, F2, F3, F4, F5, F6, F7, F0)
            # store_droplet_array("test_droplets", D, "old")
            # ========== Force Balance ========== 
            

            D, DP, DPplug = balance_force(D, channel_height, channel_width, u_a, rhoa, mug, muw, uin, theta_GDL, theta_wall, theta_hyst, sigma)

            
            TotalP, Rel_perm, perm, DP = determine_pressure_drop(channel_width, channel_height, uin, mug, dz, DP)

            # Dec 2020 - Determine pressure drop along the channel
            # commented lines 1296 - 1315

            # ==========  Evaporation ========== 
            
            if evaporation: # not working
                evaporation(D, Cz, Cw, T, Psat, sigma, rhoa, rhow, U_I, dt, dz, channel_height, channel_width, w_c, Pin)
                

            # Initialise simulation with droplets already present
            # here are some lines commented out in the original code
            Ps = Psat(T)
            RH = ( Cw * 8.314 * T ) / Ps
            # export_namespace_to_json("python-12-L1466-transport-1.json", globals())
            # ========== Condensation (in PROGRESS) ========== 
            if condensation:
                condensation(RH, Psat, T, rhow, Cz, Dorig, channel_height, channel_width) # not working, in PROGRESS
            

            # ========== Saving Data ========== 
            save(ic, tt, t, TotalP, V_evap, D, Snew, channel_length, channel_width, channel_height, water_cond, Rel_perm, perm)
            
            
            # ========== Figure Plotting During Simulation ========== 


            if timeplot:
                timeplot(Time, S)
                

            if serpentine_plot == 1:
                pass
                #Serpentine_Plot() # TODO This is a bug, since no such function
            
            vtkploti += 1

            # ========== Vtk Plotting ========== 
            # This requires vtkwrite.m
            # This is skipped, can be added later TODO


            #  ========== Determine Droplet Regimes ========== 
            # ct, time_value, avregime_new = post_processing(D, dt, write_precision, channel_length, channel_width, H, nz, ct, time_value, avregime_new)
            ct += dt
            nseg = nz / 2           # number of channel segments
            nseg = 20
            Dseg = channel_length / nseg

            segment = np.arange(0, channel_length + Dseg, Dseg).transpose()
            segment = np.vstack(8 * [segment]).transpose()

            if time_value == 0:
                avregime_new = np.zeros((segment.shape[0], 8))
                plottimer = 0
                av_vol_frac_i = np.zeros((1, segment.shape[0]))

            if ct > write_precision:
                ct, time_value, avregime_new = post_processing(D, channel_length, channel_width, channel_height, nz, ct, time_value, avregime_new, segment, Dseg, nseg)
                ct = 0.0
            # # Calculate the regime volume
            

            pt = t / endtime * 100
            # no_droplets.append(D.shape[0])
            # volume_droplets.append(np.sum(D[:, 0]))
            # last_index = D.shape[0]
            # x_positions[0:last_index, tt] = D[:, 2]
            # y_positions[0:last_index, tt] = D[:, 3]
            # z_positions[0:last_index, tt] = D[:, 4]
            # unique, counts = np.unique(D[:, 5], return_counts = True)
            # topologies.append(dict(zip(unique, counts)))
            # save_data_to_hdf5(vars(), dict(), f"Modification-13/iteration-{tt}")
            
            print("Loop done")
            
            # end of the time loop for simulation with for i in tt...
        # moving on to saving results for each run it if is turned on
        # repeat() # NR: What does this do?

    if saveresults:
        # Automatic saving of average properties about the run in a .csv file
        # Label file name to correspond to number of run i
        filename = Savefilename + str(sid) + ".csv"

        # create heading titles to identify what is saved
        SaveDataTitles = ["u_air", "u_water", "GDL_angle", "Wall_angle", "npores", "Max_Pore_radius", "channel_length", "channel_height", "channel_width", "Total CPU Time (s)", "endtime", \
                "dt", "Saturation", "ACR", "Pressure Drop", "Ndrops", \
                "mean vol frac emerging", "mean vol frac isolated", "mean vol frac sidewall",
                "mean vol frac corner", \
                        "mean vol frac capillary", "mean vol frac film"]

        # Create list of saved variables to identify operating and average
        # conditions

        
        timetest = 100.0 # just a fake value for timing
        # TODO Check if the output is correct, done by ChatGPT
        #  SaveData array containing various parameters
        dt = dt[0] # unpack array
        SaveData = np.array([uin, u_wav, theta_GDL * (180 / np.pi), theta_wall * (180 / np.pi),
                            npores, Rpmax, channel_length, channel_height, channel_width, np.sum(timetest), S[-1, 0], dt[0], 
                            np.mean(Time[:, 2]), np.mean(Time[:, 3]), np.mean(S[:, 1]), 
                            np.mean(Time[:, 1]), np.mean(RegimeSatSave), current_density, Sto])

        # Write the data and headings to a .csv file
        filename = 'output.csv'
        with open(filename, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(SaveData)

        # Append transient data for the simulation at every timestep
        # Quick fix debug
        RegimeSatSave = np.ones(S.shape[0])
        transient_data = np.column_stack([S[:, 0], Time[:, 2], Time[:, 3], S[:, 1], Time[:, 1], RegimeSatSave, S[:, 3]])
        with open(filename, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerows(transient_data)

        # Save new data for regime distribution along the channel
        if "segmentRegime" in globals(): # BUG not definied variables
            filename2 = f'{Savefilename}{sid}_length.csv'
            LengthData = np.column_stack([segmentRegime, avregime_new, np.asarray(segmentRegime.shape[0] * [vol_fraction]), np.asarray(segmentRegime.shape[0] * [av_vol_fraction])])
            with open(filename2, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerows(LengthData)

            # TODO VTK Plotting in matlab code
        # end of the if condition
        # if tt == 0:
        #     Droplets = np.hstack((D, (tt+1) * np.ones((D.shape[0], 1))))
        # else:
        #     Droplets = np.vstack((Droplets,np.hstack((D, (tt+1) * np.ones((D.shape[0], 1))))))

# np.savetxt("400-rounds-Droplets-python.csv", Droplets, delimiter = ",")
# np.savetxt("400-rounds-S-python.csv", Snew, delimiter = ",")
# end of the main loop for repeat 
# export_namespace_to_json(f"python-dpm-final.json", globals())
# print(Snew)
