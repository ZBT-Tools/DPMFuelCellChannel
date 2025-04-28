import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix, triu
import matplotlib.pyplot as plt
import csv

class DPMFuelCellChannel():

    def __init__(self):
        self.max_iter = 0
        self.Snew = np.zeros((self.max_iter+1, 4))
        self.x_positions = np.zeros((70, self.max_iter))
        self.y_positions = np.zeros((70, self.max_iter))
        self.z_positions = np.zeros((70, self.max_iter))
        self.no_droplets = []
        self.volume_droplets = []
        self.topologies = []
        self.droplets_over_time = dict() # store the droplets 

        # replace config with boolean values and extra object
        self.vtk = 1                     # Vtk plotting of results at each time step
        self.vtkplot = 1                 # how many iterations to skip for vtk saving
        self.serpentine_plot = 0         # Vtk plotting in serpentine arrangement
        self.coalescence = 1             # Droplet colision and merge Algorithm

        self.transport = 1               # Transport Algorithm on (1 for on) (IN PROGRESS) TODO: What is this?
        self.evaporation = 0             # Evaporation Algorithm on (1 for on) (IN PROGRESS) TODO: What is this?
        self.condensation = 0            # Condensation Algorithm (IN PROGRESS) TODO: Does it need to be included?
        self.film_formation = 1          # Film Formation Regime (1 for on)
        self.plug_formation = 1          # Plug Formation Regime (1 for on)
        self.ct = 0                      # Iteration counter
        self.saveresults = 1             # Turn on to save results in .csv and .vtk of final time step
        self.Savefilename = "results_"   # template for the file name to save results
        self.timeplot = 0                # If you want to see transient Saturation, WCR, pressure
        self.vdclimit = 2                # After how many interation to plot the surface
        self.gridRes = 50                # maximum resolutoin for grid (slow plotting)

        ## Model Initial and Boundary Conditions

        # Channel Dimensions
        self.H = 0.001                   # channel height (m)
        self.W = 0.001                   # channel width (m)
        self.L = 0.02                    # channel length (m)
        # TODO: What means the following line in the original code?
        # L = channel_length(repeat)

        self.xmin = 0                    # min xaxis
        self.xmax = self.W                    # max xaxis
        self.ymin = 0                    # min yaxis
        self.ymax = self.H                    # max yaxis

        # GDL and Channel Wetting Properties
        self.theta_GDL = 120 * (np.pi / 180)     # GDL contact angle (radians)
        self.theta_wall = 70 * (np.pi / 180)     # wall contact angle (radians)
        self.theta_hyst = 25 * (np.pi / 180)     # contact angle hyteresis (radians)

        # Discretise channel points for transport and regime plotting along channel
        self.nz = 10                     # number of nodes
        self.dz = self.L / self.nz                 # cell size
        self.Cz = np.arange(0,self.L + self.dz,self.dz)      # location of nodes, endpoints included

        # Electrochemical Operating Parameters
        # TODO: What does the following (commented out) line in the original code:
        # Sto = OPC(repeat, 2) % Stochiometry of o2 reduction reaction (read from file)
        self.Sto = 2                     # Stochiometry
        self.Active_Area = self.L * self.W * 2     # Active Area (L*W) + 2 half channel ribs = 2 * L * W TODO: What does this mean?
        self.Active_Area = 1.5125e-05    # Or specify cell cross section
        # current = OPC(repeat, 1) * Active_Area # Specify current externally
        self.current = 1e4 * self.Active_Area # Operating current (must change numerical value)
        self.current_density = self.current / self.Active_Area # Current density based on active area

        # Operating Parameters needed for transport algorithm
        self.xo2 = 0.21                  # fraction of O2
        self.xN2 = 1 - self.xo2               # fraction of N2
        self.RHi = 1                     # Inlet RH TODO: What does this variable
        self.RHd = 1                     # Domain RH TODO: What does this variable?

        # Temperature are in Kelvin (K) up to 0.15K
        self.Tin = 70 + 273              # Inlet Air Temperature (K)
        self.Tdin = 70 + 273             # Droplet temperature (K)
        self.Tdomain = 70 + 273          # Temperature of Domain (K)
        self.Pin = 120000                # Inlet Pressure (Pa)
        self.T = self.Tdomain * np.ones(self.Cz.size)    # Nodal temperature of domain
        # define anononymous function, which is later used several times
        # Saturated vapour pressure equation (Pa), TODO: make clear what does it means
        self.Psat = lambda T: np.exp(34.494 - (4924.99 / ((T-273) + 237.1))) / (((T-273) + 105) ** 1.57)
        self.Ps = self.Psat(self.T)                # Initialising Psat in domain
        self.Pv = self.RHd * self.Ps               # Initialising vapour pressure in domain
        self.Pvin = self.RHi * self.Psat(self.Tin)      # Calculating water vapor pressure in inlet
        self.Cwin = self.Pvin / (8.314 * self.Tin) # Calculating water concention inlet (mol / m3)
        self.Cw = self.Pv / (8.314 * self.T)       # Determine water concentration in domain (mol / m3)
        self.xw = self.Pv / self.Pin               # Water mol fraction
        # TODO Check the size of the expression, it's confusing if it is a scalar or an array
        self.u_sto = (self.Sto / self.xo2) * ((self.current_density * self.W * self.L) / (4 * 96487)) * ((8.314 * self.Tin) / (self.Pin - self.Pvin)) * (1/(self.H * self.W)) # stochiometric air velocity (m/s)
        self.Oin = ((self.xo2 * (self.Pin - self.Pvin)) / (8.314 * self.Tin)) # oxygen concentration at inlet
        self.N2 = (0.79 / 0.21) * self.Oin    # Nitrogen concentration
        self.rhow = 1e3                  # density of water (kg / m3)
        self.rhoa = 1                    # density of air (kg/m3)
        self.sigma = 0.072               # surface tension of water
        self.w_c = np.zeros(self.Cz.size)     # water in channel segments
        self.Sw_c = self.w_c                   # Saturation of water in channel segments


        ## Two phase Droplet Injection Parameters
        # Number of Injection points (i.e. number of discrete water clusters in GDL
        # TODO: Insert commented out lines
        self.npores = np.round(7*(self.W * self.L * 1000000)) # set number of injection pores (7 clusters / mm2)
        self.npores = int(self.npores) # Python expects in integer

        # ========== Specify the pore size and location ========== 
        self.Rpmax = (50e-6)/2           # maximum pore radius
        #Rpmax = 100e-6             # maximum pore radius (VoF compare) commented out in the orignal
        # create a seed for replication, the original matlab code does not include a seed
        np.random.seed(42)
        # xp = np.random.rand(npores) * (W-2 * Rpmax) + Rpmax # x coord of poores ensures no pore touches wall due to Rpmax
        self.xp = np.linspace(self.Rpmax, self.W - self.Rpmax, self.npores) # adjust for debugging
        # xp = np.random.rand(npores) * W   # x coord of pores (random)  - commented out in original file
        # xp = np.ones(npores) * (W / 2)    # x coord of pores (ordered) - commented out in original file
        self.yp = np.zeros(self.npores)       # y coord of pores (set to zero)
        #zp = np.random.rand(npores) * (L / 1.0005) # z coord of pores (random along channel)
        self.zp = np.linspace(0,1, self.npores) * (self.L / 1.0005) # adjust for debuggin
        #zp = np.ones(npores) * L / 2   # z coord of pores (ordered)
        # TODO: include the lines for reading the csv


        # ========== Preallocate of droplet data ========== 
        self.poresize = np.ones(self.npores) * self.Rpmax # Assign Rpmax to all the pores
        self.Vd = np.zeros(self.poresize.size)            # volume of droplets
        self.Rc = self.poresize                           # contact radius
        self.Rd = self.poresize                           # radius
        self.h = np.ones(self.poresize.size) * 1e-9       # height
        self.b = np.zeros(self.poresize.size)             # medial axis
        self.Lc = np.zeros(self.poresize.size)            # characteristic length (wall transition)
        self.Ld = np.zeros(self.poresize.size)            # length droplet in z direction
        self.E = np.zeros(self.poresize.size)             # Equation number
        self.v_evap = np.zeros(self.poresize.size)        # evaporation volume
        self.A_surf = np.zeros(self.poresize.size)        # area covering GDL surface
        self.A_sl = np.zeros(self.poresize.size)          # solid liquid area coverage
        self.flow_l = np.zeros(self.poresize.size)        # flow rate into droplet
        self.u_d = np.zeros(self.poresize.size)           # velocity of droplets
        self.u_i = np.zeros(self.poresize.size)           # velocity of air above droplets
        self.u_ac = np.zeros(self.poresize.size)          # velocity of air in channel section
        self.As = np.zeros(self.poresize.size)            # surface area of droplets
        self.Ac = np.zeros(self.poresize.size)            # cross section area droplet
        self.Lad = np.zeros(self.poresize.size)           # length of adhesion contact line
        self.Fdrag = np.zeros(self.poresize.size)         # drag force
        self.Fadhesion = np.zeros(self.poresize.size)     # adhesion force
        self.theta_app = np.zeros(self.poresize.size)     # apparent contact angle
        self.Rp = np.ones(self.poresize.size) * self.poresize  # radius of pore
        self.hlim = np.ones(self.poresize.size)           # height limit of slug
        self.Td = np.ones(self.poresize.size) * self.Tdin      # TODO: Temperature of what?


        # Determine initial adhesion force based on advancing receding contact angles
        self.adv = self.theta_GDL                         # advancing contact angle
        self.rec = self.theta_GDL - self.theta_hyst            # receding contact angle
        self.Lad = 2 * self.Rp                            # contact line normal to flow (adhesion force length)
        self.Fadhesion = (24/(np.pi**3)) * self.sigma * 2 * self.Lad * (np.cos(self.rec) - np.cos(self.adv)) # adhesion force (N)

        # ========== Water Flow Rates by current density ========== 

        #mass_flow_water = 1e-6                 # Set water injection rate by mass flow rate (kg/s)
        self.mass_flow_water = (self.current_density * self.W * self.L * 0.018)/(2*96487) # Set water injection rate by current density (m3/s)
        self.volume_flow_water = self.mass_flow_water / self.rhow # convert mass to volume flow (m3/s)
        #volume_flow_water = ((2400/3600)*10**-6)/1000  # set water injection rate by volume flow rate (m3s/s)
        self.volume_flow_water_pore = self.volume_flow_water / self.npores # volume flow per pore (m3 / s*pore)
        self.velocity_flow_water = self.volume_flow_water_pore / (np.pi * self.poresize**2) # velocity of water in each pore (m/s)
        self.u_w = self.velocity_flow_water               # velocity of water  in each pore (m/s)
        self.u_wav = self.u_w[0]                          # TODO: What's that?

        # ========== Water Injection by Velocity ==========
        self.u_wav = 0.1                             # uncomment to set water velocity per pore explicit, original file uncommented

        # Used when flow rate is specified
        self.volume_flow_water_pore = self.u_wav * (np.pi * (self.poresize[0]**2)) # m / s * pore
        self.volume_flow_water = self.volume_flow_water_pore * self.npores

        # Assign a flow rate to each pore
        self.flow_l = np.ones(self.poresize.size) * self.volume_flow_water_pore    # m3/ s* pore

        #========== Preallocate Droplet storage Array ========== 
        # with original pore values saved in Dorig TODO: Make the storage model in Matlab clear
        self.Dorig = np.asarray([self.Vd, self.flow_l, self.xp, self.yp, self.zp, self.E, self.Rd, self.Rc, self.Rp, self.h, self.b, self.Lc, self.Ld, self.As, self.Ac, self.Lad, self.A_surf, self.A_sl, self.v_evap, self.u_d, self.u_i, self.u_ac, self.Fdrag, self.Fadhesion, self.theta_app, self.hlim, self.Td])
        self.D = np.copy(self.Dorig.transpose()) # save pore injection conditions in Dorig

        self.Dorig = self.Dorig.transpose()
        # D is the main 70x27 array. Each Line is one droplet (so 70 lines) and this keep track of the changes
        # while Dorig uses the start values

        # Fuel Cell Dimensions (not used)
        self.GDLy = 200e-6                           # Thickness of GDL (unused)
        self.MPLy = 10e-6                            # Thickness of MPL (unused)
        self.CLy = 10e-6                             # Thickness of CL

        # Physical Properties of cell
        self.Do2 = 2.19e-5                           # Diffusion coefficient of oxygen in nitrogen (m2/s)
        self.Dh2o = 21.6*10**(-6) * (1 + (0.0071 * (self.T-273))) # Diffussion coeffficient of water vapour (m2 /s)
        self.Cpg = (1.00926*10**3)-(4.0403*10**(-2) * (self.T-273)) + (6.1759*(10**(-4)) * (self.T-273)**2) - (4.097*10**(-7) * (self.T-273)**3) # heat capacity of air
        self.Cpw = 4181                              # heat capacity water (J K-1 g-1)
        self.rhog = self.Pin / (287.058 * self.T)              # density of air (kg/m3)
        self.kg = (1.97*10**(-4)) * (self.T**0.858)       # thermal conductivity of air (W m-1 K-1)
        self.alphag = self.kg / (self.Cpg * self.rhog)              # thermal diffusivity of air (W m-1 K-1)
        self.mug = (1.691 * 10**(-5)) + (4.984*10**-8 * (self.T-273)) - (3.187*10**(-11) * (self.T - 273)**2) + (1.319*10**-14 * (self.T-273)**3) # kg m-2 s-1
        self.hlv = ((-2.5464 * self.D[:, 26]) + 2503.6) * 1000 # latent heat of vaporisation / condensation (KJ / kg) TODO This will result in a bug, since it access D
        self.muw = 0.0006539                         # viscosity of water (kg m-2 s-1)
        self.Mw = 0.018                              # molecular mass kg/mol

        
        # ========== Initialise Species Matrix (Transport) ========== 
        # T, O2, H20

        #Tdin = 60 + 278                        # temperature of Inlet air (K) -- commented out in original
        #Tdomain = Tin                          # Make domain same as inlet 
        self.Co2 = np.ones(self.Cz.size) * self.Oin            # Concentration of O2 (mol/m3)
        # Co2 = np.zeros(Cz.size) * Oin         # zeros (mol/m3)
        # T = np.ones(Cz.size) * Tdomain        # Preallocate domain T
        self.P = np.ones(self.Cz.size) * self.Pin              # Preallocate domain P

        # Droplet Temperature (Evaporation)
        # Td = np.ones(D[:,0].size) *Tdin
        self.x_o2 = self.Co2 * (8.314 * self.T) / self.P
        self.Saturation = np.zeros(self.Cz.size)


        # ========== Set Air Inlet Velocity ========== 
        self.uin = self.u_sto                             # air velocity based on stochiometry and current density (m/s)
        self.uin = 10                                # air velocity based on set value (m/s)
        # IF air velocity (uin = 0), air must flow induced by growth of droplets
        # uin = (volume_flow_water / (H*W) * dt # i.e. injection of droplets must cause air flow

        self.u_a = np.ones(self.Cz.size) * self.uin            # assign velocity to channel points (unused)
        self.V_air_in = self.uin * (self.H * self.W)               # volume flow of air in (unused)
        self.V_air = self.u_a * ( self.H * self.W)                  # volume flow of air in each segment (unused)

        # Find where the location is less than the channel points
        self.Location_Evap = self.D[:, 4][:, np.newaxis] > self.Cz  # [:, np.newaxis] reshapes Cz to align with D[:, 5] for broadcasting

        # Find the first occurrence of 1 (True) in each row
        self.i_evap = np.argmin(self.Location_Evap, axis=1)

        # Extract corresponding values from Cw and T, converting them to column arrays
        self.Cbulk = self.Cw[self.i_evap]
        self.Tbulk = self.T[self.i_evap]
        # # This is a possible bug since Cz has a different shape than D
        # # After testing: Yes, it is
        # Location_Evap = D[:, 4] > Cz            # find where the location is less than the channel points. This is an array of booleans and not 0-1 like in matlab
        # i_evap = np.argmin(Location_Evap != 1, axis=1) # find the first true value in each row (i_evap) 

        # Cbulk = Cw[i_evap].T                     # converting row to column array for droplet evaportaion assesment
        # Tbulk = T[i_evap].T                     # same ?
        # the following line is definitely a BUG with D
        self.Nu = 2 + 0.6 * (self.Cpg[0] * self.mug[0] / self.kg[0])**(1/3) * ((2 * self.D[:, 6] * (self.u_a[0] - self.D[:,19])* self.rhoa) / (self.mug[0]))**0.5     # nusselt number
        self.h_conv = self.Nu * self.kg[0] / (2 * self.D[:, 7]) # convective heat transfer coeffficient
        self.h_conv = np.nan_to_num(self.h_conv, posinf=0.0, neginf = 0.0) # this does not make sense NR

        ## Balacne Viscous, Intertial and Capilary Shear Forces (Film Formation == 1)

        self.Ca = self.uin * self.mug[0] / self.sigma
        self.A = (self.rhoa * (self.uin**2)) / (4 * self.sigma * (1-np.cos(self.theta_wall)))
        # coefficients for equation
        a = self.A
        b = 1 + (3 * self.Ca * self.H /(1- np.cos(self.theta_wall))) - (2 * self.A * self.H)
        c = - ( 3* self.Ca * self.H / (1 - np.cos(self.theta_wall))) - (2 * self.H)
        d = self.H**2

        # Newton iteration to solve
        f  = lambda h: a * (h**3) + b * (h**2) + c * h + d
        df = lambda h: (3 * a * h**2) + 2 * b * h + c

        h = np.ones(np.size(self.uin)) * 0.0 # = 0 # really?
        holde = h
        h1 = h
        hnew = holde + 10000

        self.f1_error = 1e-9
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

        self.h1 = np.minimum(h1, self.H)  # Cap values in h1 to H (if h1 > H, set it to H)
        self.h1 = np.maximum(h1, 0)  # Cap values in h1 to 0 (if h1 < 0, set it to 0)

        self.hlim = np.ones(self.poresize.size) * self.h1 # maximum height before deformation in capillary brdige
        self.D[:, 25] = self.hlim
        self.Dorig[:, 25] = self.hlim # height limit for each droplet based on the external forces

        ## ========== Simulation Time Integration Setting ==========
        self.dt = 1e-7               # timestep (may be unstable for too large flow rate)
        self.dtorig_i = 1            # original timestep NR: What's that?
        #dtorig_i = 0.5 * H / uin # if air velocity is high (0.5 courant number) - remove for limiting time step
        self.dt3 = 0.5 * self.H / self.u_wav   # if water velocity is high
        self.dtorig = min(self.dtorig_i, self.dt3) # finds the minimum between the two
        self.dt2 = self.dtorig

        # dtorig = 1e-3         # alternatively, set the max time step

        self.Evap = 0                # initialise evaporation
        self.V_evap = 0              # Initialise evaporation
        self.ic = 0                  # iteration coutner
        self.plotlim = 1             # plotting limit (how many timesteps to skip
        self.vtkploti = 0            # NR: What's that?
        self.plotlimcounter = 0      # plotting limit coutner
        self.write_count = 0         # NR: What's that?
        self.av_vol_fraction = 0
        self.maxdroplets = 10000     # determine exit condition of divergence of model

        # Determine simulation time defined by 1 Channel volume of water injected
        self.Channel_Volume = self.H * self.W * self.L                   # Channel Volume (m3) TODO: Check if unit is correct
        self.endtime = 3 * (self.Channel_Volume / self.volume_flow_water) # Simulation will stop at this time (now 3 time longer to be able to get better time average)
        # endtime = 100                             # alterantively, set endtime
        self.t = 0.0                                       # initial time
        self.time_value =0                               # time coutner
        self.nwrite = 2                                  # change number to change write interval
        self.write_precision = 1 * 10**(-self.nwrite)
        self.timer_tic = 0                               # NR: What's that?
        self.timer_tic_coal = 0
        self.courant = 0.1
        self.visualiseDropletCounter = 0

    def run(self):
        self.tt = 0
        for self.tt in range(self.max_iter+1):
            self.make_step()
        print("Simulation done")

    def make_step(self):
        dt = self.compute_timestep()
        self.t += dt
        if self.t > self.endtime:
            return None
        
        self.ic += 1
        self.plotlimcounter += 1

        if self.transport:
            self.do_transport(dt)
        self.update_droplets()

        self.injection_volume_balance()

        self.update_classification()

        self.coalescence_algorithm()

        self.post_processing()

        self.save_data()

        print(f"Step {self.tt} done")
    
    def do_transport(self, dt):
        Cwn = self.Cw
        Tn = self.T
        Co2n = np.copy(self.Co2)
        V_airn = self.V_air # unnecessary variable, can be deleted
        i = np.arange(start=1, stop=self.Cz.size-1, step=1)
        # Cw[:, i] = Cwn[:, i] + dt * ((u_a[:, i-1] * Cwn[:, i-1] - u_a[:, i] * Cwn[:, i]) / dz) + dt * (Dh2o[:,i] * ((Cwn[:, i-1] - 2*Cwn[:, i] + Cwn[:, i+1]) / dz**2))
        self.Cw[i] = Cwn[i] + dt * ((self.u_a[i-1] * Cwn[i-1] - self.u_a[i] * Cwn[i]) / self.dz) + dt * (self.Dh2o[i] * ((Cwn[i-1] - 2*Cwn[i] + Cwn[i+1]) / self.dz**2))

        # Transport of temperature
        # TODO

        # Transport of Oxygen
        # Co2[:,i] = Co2n[:, i] + dt * ((u_a[:, i-1] * Co2n[:, i-1] - u_a[:, i] * Co2n[:, i] / dz) + dt * (Do2 * (Co2n[:, i-1] - 2 * Co2n[:, i] + Co2n[:, i+1] / dz**2))) - dt * (((current_density * W * dz) / (4 * 96487)) / (H * W *dz))
        self.Co2[i] = Co2n[i] + dt * ((self.u_a[i-1] * Co2n[i-1] - self.u_a[i] * Co2n[i]) / self.dz) + dt * (self.Do2 * (Co2n[i-1] - 2 * Co2n[i] + Co2n[i+1]) / self.dz**2) - dt * (((self.current_density * self.W * self.dz) / (4 * 96487)) / (self.H * self.W *self.dz))

        # Droplet temperatuer update D[:, 27] = Td

        # Boundary condition update
        self.T[0] = self.Tin
        # T[:,0] = Tn[:,0] + dt * ((uin * Tin - u_a[:,0] * Tn[:,0]) / dz) - alphag[:,0] * ((Tin - 2*Tn[:,0] + Tn[:, 1]) / dz**2) * dt
        # T[:,-1] = Tn[:, -1] + dt * ((u_a[:, -2] * Tn[:, -2] - u_a[:, -1] * Tn[:, -1]) / dz) - alphag[:, -1] * (( Tn[:, -2] - 2 * Tn[:, -1] + Tn[:, -1]) / dz**2) * dt
        self.T[-1] = self.T[-2]

        # water vapour
        self.Cw[0] = self.Cwin
        # TODO Insert intended out commented lines which do not make any sense

        self.Cw[ -1] = Cwn[-2]
        # Cw[:, -1] = Cwn[:, -1] + dt * ((u_a[:, -2] * Cwn[:, -2] - u_a[:, -1] * Cwn[:, -1] / dz) - dt * (Dh2o[:, -1] * ((Cwn[:, -2] - 2* Cwn[:, -1] + Cwn[:, -1]) / dz**2)) 

        # oxygen concentration
        # Co2n[:, 0] + dt * ((uin * oin - u_a[:, 0] * Co2n[:,0] / dz) - dt *(Do2 * ((Oin -2 * Co2n[:,0] + Co2n[:, 1]) / dz**2) - dt * (((current_density * W * dz) / (4 * 96487) / (H * W *dz)) # missing brackets
        self.Co2[0] = self.Oin
        # Co2[:, 0] = Co2n[:, 0] + 2 dt * ((uin * Oin - u_a[:, 0] * Co2n[:, 0]) / dz) - dt * Do2 * (( Oin - 2 * Co2n[:, 0] + Co2n[:, 1]) / dz**2) - dt * (((current_density * W * dz) / (4 * 96487)) / (H * W * dz))
        
        self.Co2[-1] = Co2n[-2]
        # Co2[:, -1] = Co2n[:, -1] + dt * ((u_a[:, -2] * Co2n[:, -2] - u_a[:, -1] * Co2n[:, -1] / dz) - dt * Do2 * ((Co2n[:, -2] - 2 * Co2n[:, -1] + Co2n[:, -1]) / dz**2) - dt * (((current_density * W * dz) / (4 * 96487)) / (H * W *dz)

        # volume balance
        i = np.arange(1, self.Cz.size-1, step=1)
        self.V_air[0] = self.V_air[0] + self.V_air_in - self.V_air[1] - dt * (((self.current_density * self.W * self.dz) / (4 * 96387)) * (8.314 * self.T[0] / self.P[0]))
        self.V_air[ i] = self.V_air[i] + self.V_air[i-1] - self.V_air[i+1] - dt * (((self.current_density * self.W * self.dz) / (4 * 96487)) * (8.314 * self.T[i] / self.P[i]))

        self.V_air[-1] = self.V_air[-1] + self.V_air[-2] - self.V_air[-1] - dt * (((self.current_density * self.W * self.dz) / (4 * 96487 )) * (8.314 * self.T[-1] / self.P[-1]))

        self.uaprox = self.V_air / (self.H * self.W)
        # Ps = Psat(T)
        self.RH = (self.Cw * 8.314 * self.T) / self.Ps

    def compute_timestep(self):
        # adaptive time step
        adapt_t = self.courant * (0.001) / self.D[:, 19]
        adapt_t = np.nan_to_num(adapt_t, posinf = self.dtorig)
        dt = np.asarray([np.min(adapt_t)])
        
        # NR: What does this condition?
        # np.nanmax is used, since the max function in matlab ignores nan at zero divide exception
        if np.nanmax(self.D[:, 22] / self.D[:, 23]) > 0.999: 
            dt2 = np.asarray([1e-3])

        if "dt2" in locals():
            dt2 = np.asarray([dt2])
        else:
            dt2 = np.asarray([self.dt2])

        if np.isclose(dt2[0], 0.0):
            dt2[0] = self.dtorig
        #dt2[dt2 == 0] = dtorig  # This can be a BUG, since it compares directly with 0
        dt3 = 0.5 * self.dz / self.uin    # new addition for transport
        
        dt3 = 0.0                 # remove if transport not needed
        dt3 = np.asarray([dt3])
        if dt3 == 0:
            dt3 = self.dtorig
        # dt3[dt3 == 0] = dtorig
        dt = min(dt, dt2, dt3)
        dt2 = 0.0

        #dt = 1e-3
        #dt = 1e-4  # activate to set timestep
        self.t = np.reshape(np.asarray(self.t, dtype=np.float64), (1,1))
        dt = np.reshape(dt, (1,1))

        return dt
    
    def update_droplets(self):
        ## Droplet Transport and update
        # Search all injection points to see if droplet is being injected into
        # amend July 2021: (only search those point that are within the search radius, i.e.
        # create new search radius function
        search_radius = 4 * self.D[:, 6] # i.e. search radius is 4 times the droplet radius

        self.timer_tic += 1
        timer_tic = 1   # NR: Häää???

        if timer_tic == 1:
            if self.D.shape[0] > 1:
                for i in np.arange(0, self.D.shape[0]):
                    # improve speed algorithm
                    # TODO insert commented lines

                    distance_compare = self.D[i, 6] + (self.poresize) > np.sqrt((self.D[i, 4] - self.zp)**2 + (self.D[i, 2] - self.xp)**2 + (self.D[i,3] - self.yp)**2)
                    self.D[i,1] = np.sum(distance_compare) * self.volume_flow_water_pore

                    if self.D[i,5] == 1:
                        self.D[i,1] = self.volume_flow_water_pore

                    if self.D[i,5] == 0:
                        self.D[i, 1] = self.volume_flow_water_pore
            timer_tic = -1
        # end of the if condition timer_tic == 1

    def injection_volume_balance(self):
        self.D[:, 0] = self.D[:, 0] + ((self.D[:,1] - self.D[:, 18]) * self.dt)

        if self.evaporation == 1:
            self.D[:, 26] = self.D[:, 26] + (self.h_conv * self.D[:, 13] * (self.Tbulk - self.D[:, 26])) / (self.rhow * self.D[:, 0] * self.Cpw) * self.dt - (self.hlv * (self.D[:, 18] * self.rhow) / (self.rhow * self.D[:, 0] * self.Cpw)) * self.dt

        # export_namespace_to_json("python-13-evaporation-1.json", globals())
        # TODO insert commented if condition with comments

        # this filters all the rows with positive entries in the first column
        self.D = self.D[ self.D[:, 0] > 0, :] # new addition by OA from 17/06/2020, 'may help for evaporation'

        # NR: What does the following line mean???
        # %D(:,23)=D(:,23)*0; % remove this section for code to work

    def momentum_balance(self):
         # ========== Momentum Balance (Newton Second Law) ========== 
        dvdt = np.maximum((self.D[:, 22] - self.D[:, 23]) / (self.D[:, 0] * self.rhow), 0)  # acceleration update
        # move = D[: 19] > 0
        # dcdt[move] = ((D[move, 22], D[move, 23]) / (D[move, 1] * rhow)

        self.D[:, 19] = self.D[:, 19] + (dvdt * self.dt)                   # velocity update
        self.D[self.D[:, 19] < 0, 19] = 0                             # ensure no negative velocity
        # TODO insert commented lines
        self.D[(self.D[:, 5] == 7), 19] = self.uin
        self.D[self.D[:, 19] > self.uin, 19] = self.uin
        self.D[:, 4] = self.D[:, 4] + self.D[:, 19] * self.dt                     # z position update

    def update_classification(self):
        ## ========== After water injection, update classifications ==========
    
        # Hier wird eine Fall Unterscheidung gemacht

        # class 0 - ghost      
        # D[D[:, 5] == 0, 6] == Rpmax
        
        # class 1 - emerging
        mask1 = self.D[:, 0] > 0 
        mask2 = self.D[:, 5] == 0
        mask = mask1 & mask2
        self.D[mask, 5] = 1 # finds all droplets with volume and assigns as amerging (1)
        # D[D[:,0] > 0 & D[:, 5]== 0, 5] = 1             

        mask1 = self.D[:, 5] == 2
        mask2 = self.D[:, 24] < self.theta_GDL
        mask = mask1 & mask2  
        self.D[mask, 5] = 1
        # D[D[:,5] == 2 & D[:, 24] < theta_GDL, 5] = 1
        # D[D[:,5] == 1, 6] = Rpmax

        # class 2 - isolated
        mask1 = self.D[:, 5] == 1
        mask2 = self.D[:, 24] > self.theta_GDL
        mask = mask1 & mask2
        self.D[mask, 6] = 2       # finds all emerging droplets and assigns isolated if constant angle regime (2)

        # clas 3 - side wall (west)
        mask1 = self.D[:, 5] < 3
        mask2 = (self.D[:, 2] - self.D[:, 6]) < 0
        r3find_minus = mask1 & mask2
        #r3find_minus = np.where((D[:, 5] < 3) & ((D[:, 2] - D[:, 6]) < 0))[0] # finds droplets in class less than 3 and that have a radius that touches the left wall
        self.D[r3find_minus, 5] = 3                   # assign classification 3
        self.D[r3find_minus, 2] = 0                   # x position is left wall
        self.D[r3find_minus, 3] = 0                   # y position is zero

        # class 3 - side wall (east)
        mask1 = self.D[:, 5] < 3
        mask2 = (self.D[:, 2] + self.D[:, 6]) > self.W
        r3find_plus = mask1 & mask2
        #r3find_plus = np.where(D[:, 5] < 3 & (D[:, 2] + D[:, 6]) > W)   # finds droplets in class less than 3 and that have a radius that touches the right wall
        self.D[r3find_plus, 5] = 3                   # assign classfification 3
        self.D[r3find_plus, 2] = self.W                   # x position is left wall
        self.D[r3find_plus, 3] = 0                   # y position is zero


        # class 4 - corner droplet (north)
        mask1 = self.D[:, 5] < 4
        mask2 = self.D[:, 9] > self.H
        r4find = mask1 & mask2
        # r4find = np.where( D[:, 5] < 4 & D[:, 9] > H) # find droplets class less than 4 and also greater than the height of channel
        self.D[r4find, 5] = 4
        self.D[r4find, 3] = self.H
        self.D[r4find, 1] = 0

        # class 5 - truncated capillary bridge
        mask1 = self.D[:, 5] < 5
        mask2 = self.D[:, 11] > self.W
        r5find = mask1 & mask2
        # r5find = np.where( D[:, 5] < 5 & D[:, 11] > W) # find droplets class less than 5 and where Lc (length across width) is greater than the channel width
        self.D[r5find, 5] = 5


        if self.film_formation == 1:
            mask1 = self.D[:, 5] == 5
            mask2 = self.D[:, 9] > self.D[:, 25]
            r6find = mask1 & mask2
            # r6find = np.where(D[:,5] == 5 & D[:, 9] > D[:, 25])
            self.D[r6find, 5] = 6

        if self.plug_formation == 1:
            # class 6 plug flow
            mask1 = self.D[:, 5] == 6
            mask2 = self.D[:, 9] > 0.99 * self.H
            r7find = mask1 & mask2
            # r7find = np.where(D[:, 5] == 6 & D[:, 9] > (0.99 * H))
            self.D[r7find, 5] = 7
            mask1 = self.D[:, 5] == 7
            mask2 = self.D[:, 9] < self.H
            r5find2 = mask1 & mask2
            # r5find2 = np.where(D[:,5] == 7 & D[:, 9] < H)
            self.D[r5find2, 5] = 5

        water_removed = np.where(self.D[:, 4] - self.D[:, 12] > self.L)
        self.water_cond = np.sum(self.D[water_removed], 0) # new addition, track water removed
        newmatrix = np.where(self.D[:, 4] - self.D[:, 12] < self.L)
        self.D = self.D[newmatrix, :]
        self.D = self.D[0, :, :] # Adjust the shape, why does it happen? -> Because np.where returns a tuple of arrays

        # timing in matlab
        # timetest[ic, 1] = toc
        # tic

    def coalescence_algorithm(self):
        self.localise_droplets()
        self.emerge_droplets()

        # create Droplet Classes
        D0 = np.where(self.D[:, 5] == 0)[0]         # Find all droplets that use equation 0
        D1 = np.where(self.D[:, 5] == 1)[0]         # Find all droplets that use stage 1
        D2 = np.where(self.D[:, 5] == 2)[0]         # Find all droplets that use stage 2
        D3 = np.where(self.D[:, 5] == 3)[0]         # Find all droplets that use stage 3
        D4 = np.where(self.D[:, 5] == 4)[0]         # Find all droplets that use stage 4
        D5 = np.where(self.D[:, 5] == 5)[0]         # Find all droplets that use stage 5
        D6 = np.where(self.D[:, 5] == 6)[0]         # Find all droplets that use stage 6
        D7 = np.where(self.D[:, 5] == 7)[0]         # Find all droplets that use stage 7

        # Separate Droplets based on class
        F0 = np.copy(self.D[D0])
        F1 = np.copy(self.D[D1])
        F2 = np.copy(self.D[D2])
        F3 = np.copy(self.D[D3])
        F4 = np.copy(self.D[D4])
        F5 = np.copy(self.D[D5])
        F6 = np.copy(self.D[D6])
        F7 = np.copy(self.D[D7])

        if F1.size != 0:
            F1 = self.update_emerging_droplets(F1, D1)
        else:
            F1 = np.zeros((1, self.D.shape[1]))

        if F2.size != 0:
            F2 = self.update_F2(F2)
        else:
            F2 = np.zeros((1, self.D.shape[1]))
        
        if F3.size != 0:
            F3 = self.update_sidewall(F3)
        else:
            F3 = np.zeros((1, self.D.shape[1]))

        if F4.size != 0:
            F4 = self.update_corner(F4)
        else:
            F4 = np.zeros((1, self.D.shape[1]))

        if F5.size != 0:
            F5 = self.update_capillary_bridge(F5)
        else:
            F5 = np.zeros((1, self.D.shape[1]))

        if F6.size != 0:
            F6 = self.update_plug(F6)
        else:
            F6 = np.zeros((1, self.D.shape[1]))

        if F7.size != 0:
            F7 = self.update_F7(F7)
        else:
            F7 = np.zeros((1, self.D.shape[1]))

        # Combine all matrices
        self.D = np.vstack([F1, F2, F3, F4, F5, F6, F7, F0])

        # Remove rows where all elements are zero
        self.D = self.D[np.any(self.D, axis=1)]

        # Clear variables
        del F1, F2, F3, F4, F5, F6, F7, F0

        self.balance_force()
        

    def localise_droplets(self):
        #timer_tic_coal += 1
        timer_tic_coal = 1       # Das Ergibt keinen Sinn

        if timer_tic_coal == 1:
            if self.D.shape[0] > 1:
                
                # each droplet tracks all other droplets, build upper triangular matrix, not to self duplicate connection
                G = np.ones((self.D.shape[0], self.D.shape[0]))

                # remove self-connection from upper triangular matrix and make sparse matrix
                K = triu(G, k=1)  # k=1 removes the diagonal (self-connections)

                # Convert the upper triangular sparse matrix to coordinate format (coo_matrix)
                K_sparse = coo_matrix(K)

                # Access the row (i) and column (j) indices of the non-zero elements in the sparse matrix
                # Matlab has column major ordering, thus we have to adjust the indices according to it,
                # otherwise the connectivity matrix becomes different
                i, j = K_sparse.row, K_sparse.col
                # Sort indices in column-major order (Matlab-like order)
                sorted_indices = np.lexsort((i, j))  # Sort by column first, then row

                # Extract row indices in Matlab's find order
                row_indices = i[sorted_indices]
                col_indices = j[sorted_indices]
                # Create connectivity matrix
                ij = np.vstack((row_indices, col_indices)).T

                # Generate an array of indices for all potential connections
                k = np.arange(ij.shape[0])

                # The next step would be to determine the distance between centers of all droplets, depending on what your `D` array represents.

                s = np.sqrt((self.D[ij[k,0], 2] - self.D[ij[k,1], 2])**2 + (self.D[ij[k,0], 3] - self.D[ij[k,1], 3])**2 + (self.D[ij[k,0], 4] - self.D[ij[k,1], 4])**2)
                # determine sum of radii
                DR = self.D[ij[k,0], 6] + self.D[ij[k,1], 6]
                # special case for film flow because R is very large
                mask = (self.D[ij[k,0], 5] == 6) & (self.D[ij[k,0], 6] == 6)
                film_index = np.where(mask) # Why is here a double logical?
                DR[film_index] = (self.D[ij[film_index, 0], 12] / 2) + (self.D[ij[film_index, 1], 12]/2)

                # mark pair for coalescence
                coal = np.argwhere(DR > s)      # find row coordination for coalescing pair
                d1 = ij[coal[:, 0], 0]                # colescing pair d1
                d2 = ij[coal[:, 0], 1]                # coaelescing pair d2
                ik = 0

                # for all colliding droplets

                Dn = np.zeros((d1.shape[0], self.D.shape[1]))  # Preallocate Dn matrix

                for ik in range(d1.shape[0]):
                    # Find the largest droplet between d1 and d2
                    # try:
                    max_index = np.argmax([self.D[d1[ik], 0], self.D[d2[ik], 0]]) - 1
                    # except Exception as e:
                        # print(e)

                    # Create dvolumes matrix
                    dvolumes = np.array([
                        [self.D[d1[ik], 2], self.D[d2[ik], 2]],
                        [self.D[d1[ik], 3], self.D[d2[ik], 3]],
                        [self.D[d1[ik], 4], self.D[d2[ik], 4]]
                    ])

                    # Initialize new droplet as a copy of the first droplet
                    Dn[ik, :] = np.copy(self.D[d1[ik], :])

                    # Volume balance
                    Dn[ik, 0] = self.D[d1[ik], 0] + self.D[d2[ik], 0]

                    # x, y, z position calculations
                    Dn[ik, 2] = (self.D[d1[ik], 0] * self.rhow * self.D[d1[ik], 2] + self.D[d2[ik], 0] * self.rhow * self.D[d2[ik], 2]) / (Dn[ik, 0] * self.rhow)
                    Dn[ik, 3] = (self.D[d1[ik], 0] * self.rhow * self.D[d1[ik], 3] + self.D[d2[ik], 0] * self.rhow * self.D[d2[ik], 3]) / (Dn[ik, 0] * self.rhow)
                    Dn[ik, 4] = (self.D[d1[ik], 0] * self.rhow * self.D[d1[ik], 4] + self.D[d2[ik], 0] * self.rhow * self.D[d2[ik], 4]) / (Dn[ik, 0] * self.rhow)

                    # Maximum values for specific columns
                    Dn[ik, 5] = max(self.D[d1[ik], 5], self.D[d2[ik], 5])  # Classification
                    Dn[ik, 6] = max(self.D[d1[ik], 6], self.D[d2[ik], 6])
                    Dn[ik, 7] = max(self.D[d1[ik], 7], self.D[d2[ik], 7])
                    # Dn[ik, 8] = max(D[d1[ik], 8], D[d2[ik], 8])  # Changed 16/06/2020
                    Dn[ik, 8] = np.max(self.poresize)
                    
                    # Column 19 (matlab 20) balance (similar to x, y, z position)
                    Dn[ik, 19] = (self.D[d1[ik], 0] * self.rhow * self.D[d1[ik], 19] + self.D[d2[ik], 0] * self.rhow * self.D[d2[ik], 19]) / (Dn[ik, 0] * self.rhow)
                    
                    # Set height
                    Dn[ik, 10] = self.H / 2
                    
                    # Maximum value for column 27
                    Dn[ik, 26] = max(self.D[d1[ik], 26], self.D[d2[ik], 26])

                    # Kill connecting droplets and merge the new droplet
                    self.D[d1[ik], :] = np.zeros(self.D.shape[1])  # Droplet 1 = 0
                    self.D[d2[ik], :] = np.zeros(self.D.shape[1])  # Droplet 2 = 0

                    # Replace any NaN values with 0
                    self.D[np.isnan(self.D)] = 0
                    # D =D[np.any(D != 0, axis=1), :]

                    # Append the new droplet to D
                    self.D = np.vstack([self.D, Dn[ik, :]])

                # D now contains the updated droplet data

                # if np.min(ik.shape) == 0:
                #     if ik == 0:
                if "Dn" in locals():
                    del Dn
                if "dvolumes" in locals():
                    del dvolumes
                if "coal" in locals():
                    del coal
                if "d1" in locals() and "d2" in locals():
                    del d1, d2
                if "s" in locals() and "G" in locals() and "K" in locals() and "ij" in locals() and "k" in locals():
                    del s, G, K, ij, k
                # An der nachfolgenden Zeile vermute ich einen Bug
                mask = np.all([self.D[:,2] == 0.0, self.D[:,3] == 0.0, self.D[:,4] == 0.0], axis = 0)
                self.D[mask, :] = 0.0
                np.nan_to_num(self.D, copy=False)
                mask = np.any(self.D, axis = 1)
                self.D = self.D[mask, :]
                # D = D[D[:,1] != 0, :]
                timer_tic_coal = -1

    def emerge_droplets(self):
        i_e = 0  # Initialize emergence index

        # Loop through all points in zp
        for i_p in range(self.zp.shape[0]):
            # Calculate the distance between the current point and all droplets
            s2 = np.sqrt((self.xp[i_p] - self.D[:, 2])**2 + (self.yp[i_p] - self.D[:, 3])**2 + (self.zp[i_p] - self.D[:, 4])**2)
            dr2 = self.D[:, 6] + self.poresize[i_p]
            
            # Set distances to 0 based on conditions
            s2[self.D[:, 5] == 1] = 0  # D(:,6)==1 in MATLAB becomes D[:,5]==1 in NumPy (0-indexing)
            s2[self.D[:, 5] == 0] = 0  # D(:,6)==0 in MATLAB becomes D[:,5]==0 in NumPy

            # Check which pores are covered
            pore_cover = s2 < dr2
            
            # If no droplets are covering the pore, add the droplet to D_emerge
            if np.sum(pore_cover) < 1:
                if i_e == 0:
                    D_emerge = np.zeros_like(self.Dorig)  # Initialize D_emerge if not initialized
                i_e += 1
                D_emerge = np.vstack([D_emerge, self.Dorig[i_p, :]])
                # remove the zero rows
                D_emerge = D_emerge[~np.all(D_emerge == 0, axis=1), : ]
        # Append D_emerge to D if any droplets emerged
        if i_e > 0:
            self.D = np.vstack([self.D, D_emerge])

        # Check for divergence by comparing with maxdroplets
        if self.D.shape[0] > self.maxdroplets:
            print('Model has diverged, lower time step')
            # TODO Insert Logger
            return
        
        # Replace NaNs with 0
        self.D = np.nan_to_num(self.D)
        # TODO why is D an 3 dimensional Array now with only one entry in the first dimension? Fixed already
        #D = D[0, :, :]

        # Remove rows where all elements are zero
        # D = D[~np.all(D == 0, axis=1)]
        
        mask = np.any(self.D != 0, axis = 1)
        self.D = self.D[mask, :]

        # Record the time for this step
        # timetest[ic, 2] = time.time() - start_time

        # Apply temperature phase change correction for droplets with temperature < 273
        self.D[self.D[:, 26] < 273, 26] = self.Dorig[0, 26]  # MATLAB indexing is adjusted for 0-based indexing in NumPy

        # Clear intermediate variables
        if "D_emerge" in globals():
            del D_emerge
        del pore_cover, dr2, s2

    ## Update Droplet Geometric Parameters
    # F[:, 16] = np.pi * Rpmax**2       # Surface Area GDL coverage
    ## Emerging (constant contact Radius) (CCR)
    def update_emerging_droplets(self, F1, D1):
        # Equation V = np.pi * h / 6 * (3 *rc**2 + h**2) ... We know rc and V -> h and theta
        # height [:, 9]
        # radius of curvature [:, 7]
        # radius of pore [:, 8]
        # theta_app [:, 24]
        # droplet radius [:, 6] used for coalescence

        holde = F1[:, 9] # h
        h1 = F1[:, 9] # h
        hnew = holde + 10000

        f1_error = 1e-9
        F1_1 = lambda rpore, h, Vd: h**3 + 3 * (rpore**2) * h - 6 * Vd / np.pi # Equation stage 1
        F1_J = lambda rpore, h: 3*h**2 + 3 * rpore**2 # Jacobian for stage 1
        F1_R = lambda Vd, h: (((3*Vd) / (np.pi * h**2)) + h) / 3 # radius as a function of height
        F1_Ac = lambda R, theta_1c: (R**2 / 2) * (theta_1c - np.sin(theta_1c)) # cross section area
        F1_As = lambda R, h: 2 * np.pi * R * h              # surface area
        F1_Ac_90 = lambda R, theta_app: np.pi * R**2 - ((R**2 / 2) * ((2 * (np.pi - theta_app)) - np.sin(2 * (np.pi - theta_app))))

        while np.sqrt(np.abs(np.transpose(holde-hnew) @ (holde-hnew))) > 1e-9:
            # solving the height equation using the newton method
            hnew = h1 - np.linalg.solve(F1_J(F1[:, 8], h1) * np.eye(D1.size), F1_1(F1[:, 8], h1, F1[:, 0]))
            holde = h1
            h1 = hnew
        # end of while loop

        F1[:, 9] = hnew                     # update height
        F1[:, 7] = F1_R(F1[:, 0], F1[:, 9])  # update radius of curvature


        # Find the indices where the radius is greater than the height
        b90 = np.where(F1[:, 9] - F1[:, 7] < 0)[0]  # Indexing adjusted for 0-based index (MATLAB uses 1-based indexing)
        a90 = np.where(F1[:, 9] - F1[:, 7] > 0)[0]

        # Compute the apparent contact angle
        F1[b90, 24] = np.real(np.arcsin(F1[b90, 8] / F1[b90, 7]))

        # Compute the cross-section area using the function F1_Ac
        F1[b90, 14] = F1_Ac(F1[b90, 7], 2 * F1[b90, 24])

        # Compute the surface area using the function F1_As
        F1[b90, 13] = F1_As(F1[b90, 7], F1[b90, 9])

        # Set the radius of curvature equal to rpore for plotting
        F1[b90, 6] = F1[b90, 8]

        F1[a90, 24] = np.pi - np.real(np.arcsin(F1[a90, 8] / F1[a90, 7]))  # apparent contact angle
        F1[a90, 14] = F1_Ac_90(F1[a90, 7], F1[a90, 24])                    # cross section area
        F1[a90, 13] = F1_As(F1[a90, 7], F1[a90, 9])                        # surface area
        F1[a90, 6] = F1[a90, 7]                                            # radius of curvature used for plotting

        r2find = np.where(F1[:, 24] > self.theta_GDL)[0]                        # find indices where F1(:,25) > theta_GDL
        F1[r2find, 5] = 2                                                  # set F1(:,6) to 2 at these indices
        # Outcommented line
        # F[:, 3] = F1[:, 9] - F1[:, 6]
        # Update y position (new method, updating radius)
        F1[:, 3] = F1[:, 9] - F1[:, 7]                                     

        # Medial axis y location update
        F1[:, 10] = (self.H - F1[:, 9]) / 2                                    

        # Length of droplet in z direction
        F1[:, 12] = 2 * F1[:, 6]                                          

        # Surface area GDL coverage
        F1[:, 16] = np.pi * (F1[:, 6])**2                                 

        # Adhesion length
        F1[:, 15] = F1[:, 8]                                              

        # Liquid-solid shear area
        F1[:, 17] = np.pi * F1[:, 8]**2                                    
        # end of the loop
        return F1
        
    def update_F2(self, F2):
        # Analytical Geometry equation for R as function of V
        # (V = 4/3 * np.pi * R**3 + (2 + np.cos(theta)(1-np.cos(theta))**2
        # Finding Radius of Curvature

        F1_As = lambda R, h: 2 * np.pi * R * h              # surface area
        F1_Ac_90 = lambda R, theta_app: np.pi * R**2 - ((R**2 / 2) * ((2 * (np.pi - theta_app)) - np.sin(2 * (np.pi - theta_app))))
        # New radius of curvature found by analytical geometric equation 2
        Rnew = (F2[:, 0] / ((4/3) * np.pi - (np.pi/3) * ((2 + np.cos(np.pi - self.theta_GDL)) * ((1 - np.cos(np.pi - self.theta_GDL))**2))))**(1/3)

        F2[:, 7] = Rnew                                 # Radius of Curvature
        F2[:, 8] = F2[:, 7] * np.sin(np.pi - self.theta_GDL) # Rpore (also known as Rcontact)
        F2[:, 9] = F2[:, 7] * (1 - np.cos(self.theta_GDL))   # Height of droplet
        F2[:, 14] = F1_Ac_90(F2[:, 7], F2[:, 24])       # Cross-sectional area of droplet
        F2[:, 13] = F1_As(F2[:, 7], F2[:, 9])           # Surface area
        F2[:, 6] = F2[:, 7]                             # R for plotting and coalescence
        F2[:, 3] = F2[:, 9] - F2[:, 6]                  # y position
        F2[:, 10] = (self.H - F2[:, 9]) / 2                  # Medial axis b
        F2[:, 12] = 2 * F2[:, 6]                        # Length of droplet along channel z
        F2[:, 16] = (F2[:, 8])**2 * np.pi               # Area coverage of droplet (need to update this)
        F2[:, 15] = F2[:, 8]                            # Adhesion length
        F2[:, 17] = np.pi * F2[:, 8]**2                 # Liquid-solid shear area

        # Conditional update based on theta_GDL
        if self.theta_GDL < (np.pi / 2):
            F2[:, 6] = F2[:, 8]
        # end of if condition

        if "Rnew" in globals():
            del Rnew
        
        return F2
    
    def update_sidewall(self, F3):
        alpha_wall = (np.pi / 2) - self.theta_wall
        alpha_GDL = self.theta_GDL - np.pi / 2
        theta_c = 2 * (np.pi - self.theta_GDL)

        if self.theta_GDL < np.pi / 2:
            theta_c = self.theta_GDL

        theta_c_total = self.theta_wall + alpha_GDL
        a3 = 2 - (3 * np.sin(alpha_wall)) + np.sin(alpha_wall)**3
        #a3 = 2 - (3 * np.sin(theta_wall)) + np.sin(theta_wall)**3
        #b3 = 1 - (theta_c - np.sin(theta_c))/2
        b3 = 1 - (theta_c - np.sin(theta_c)) / (2 * np.pi)
        #c3 = a3 * b3
        c3 = np.pi * (a3 * b3)

        # New Radius of curvature
        Rnew3 = (3 * F3[:,0] / c3)**(1/3)

        x31 = Rnew3 * np.sin(alpha_wall)
        x32 = Rnew3 - x31
        x33 = Rnew3 * np.sin(alpha_GDL)
        x34 = (Rnew3**2 - x31**2)**(0.5)
        x35 = (((x33 / np.tan(alpha_GDL)) - x31) / (1 - np.cos(self.theta_wall)))

        # Define anonymous functions
        F3_Ac = lambda R, theta_c_total, x5, x3, x4: ((R**2) / 2) * (theta_c_total - np.sin(theta_c_total)) + (x5 * (x3 + x4) / 2)
        F3_As = lambda R, theta_c, x2: 2 * np.pi * R * x2 * (1 - (theta_c - np.sin(theta_c)) / 2)

        # Update matrix F3 using the functions and other operations
        F3[:, 7] = Rnew3                                         # Radius of Curvature
        F3[:, 8] = x34                                           # Rpore (also known as Rcontact)
        F3[:, 15] = x34 + x33 + (F3[:, 7] - x31)                 # Adhesion length
        F3[:, 9] = x33 + x34                                     # Height of droplet
        F3[:, 14] = F3_Ac(Rnew3, theta_c_total, x35, x33, x34)   # Cross-sectional area of droplet
        F3[:, 13] = F3_As(Rnew3, theta_c, x32)                   # Surface area
        F3[:, 6] = F3[:, 7]                                      # R for coalescence and plotting
        F3[:, 10] = (self.W - x32) / 2                                # Medial axis b
        F3[:, 12] = F3[:, 7]                                     # Length along channel z

        # Ratio of contact angles to determine the bottom length
        F3[:, 16] = ((((x33 / np.tan(alpha_GDL)) - x31) / (1 - np.cos(self.theta_wall)))**2 / 2) * (2 * self.theta_wall - np.sin(2 * self.theta_wall))
        F3[:, 17] = np.pi * (x34**2)                             # Liquid solid shear area

        # Determine x and y location of droplets
        x3min = np.where(F3[:, 2] < (self.W / 2))[0]                  # For droplets at xmin wall
        x3max = np.where(F3[:, 2] > (self.W / 2))[0]                  # For droplets at xmax wall

        # Update x positions based on the conditions
        F3[x3min, 2] = self.xmin - x31[x3min]
        F3[x3max, 2] = self.xmax + x31[x3max]

        # Update y positions
        y3min = np.where(F3[:, 3] == self.ymin)[0]                   # Floating Point Ar. BUG possible due to ==
        F3[y3min, 3] = self.ymin + x33[y3min]
        F3[:, 3] = F3[:, 9] - x34                                # Update y position

        return F3
    
    def update_corner(self, F4):
        alpha_4 = 0.5 * np.pi - self.theta_wall
        alpha_42 = self.theta_wall - 0.25 * np.pi                    # used to calculate cross section
        a4 = 2 - 3 * np.sin(alpha_4) + np.sin(alpha_4)**3
        b4 = 2 * self.theta_wall - np.sin(2 * self.theta_wall)
        c4 = 2 * b4

        # Define anonymous functions
        F4_As = lambda R, alpha, theta_wall: 2 * np.pi * (R**2) * (1 - np.sin(alpha)) * (2 * theta_wall - np.sin(2 * theta_wall)) # surface area
        # need to fix this cross section equation
        # NR: WHY??? Where's the error? Why does it say on the next line to be fixed?
        F4_Ac = lambda R, x42: (x42**2) / 2 + (R**2) / 2 * (2 * alpha_42 - np.sin(2 * alpha_42))

        # Calculations
        Rnew4 = (6 * F4[:, 0] / (a4 * b4))**(1/3)
        x41 = Rnew4 * np.sin(alpha_4)
        x42 = Rnew4 - x41

        # Update F4 array
        F4[:, 7] = Rnew4                                       # Radius of Curvature
        F4[:, 8] = F4[:, 7] * (1 - np.sin(alpha_4))            # Rpore (also known as Rcontact)
        F4[:, 14] = F4_Ac(F4[:, 7], x42)                       # Cross section area
        F4[:, 13] = F4_As(F4[:, 7], alpha_4, self.theta_wall)       # Surface area
        F4[:, 6] = Rnew4                                       # R for coalescence and plotting
        F4[:, 11] = x42                                        # Length in x direction Lc
        F4[:, 10] = (self.W - x42) / 2                              # Medial axis b (updated)
        F4[:, 12] = 2 * Rnew4 * np.sin(self.theta_wall)             # Length in channel z direction
        F4[:, 16] = 0                                          # No GDL surface coverage for corner droplets
        F4[:, 3] = self.ymax + x41                                  # New y position
        F4[:, 15] = x42 * 2                                    # Adhesion length
        F4[:, 17] = 2 * np.pi * (F4[:, 7]**2) * (self.theta_wall / np.pi)  # May need to change

        # Logical indexing for x-position update
        x4min = np.where(F4[:, 2] < (self.W / 2))[0]
        x4max = np.where(F4[:, 2] > (self.W / 2))[0]

        # Update x positions
        F4[x4min, 2] = self.xmin - x41[x4min]
        F4[x4max, 2] = self.xmax + x41[x4max]

        return F4
    
    def update_capillary_bridge(self, F5):
        if "z51" in globals():
            del z51
        # Calculations
        V5 = F5[:, 0]
        z51 = (self.W / 2) / np.cos(self.theta_wall) * (1 - np.cos((np.pi / 2) - self.theta_wall))
        R51 = (self.W / 2) / np.cos(self.theta_wall)  # Equivalent to sec(theta_wall)
        theta_51 = np.pi - (2 * self.theta_wall)
        theta_52 = self.theta_wall * 2

        phi_51 = (R51**2) * (theta_51 - np.sin(theta_51)) / (2 * z51 * self.W)
        phi_52 = (theta_52 - np.sin(theta_52)) / (2 * np.pi)

        a5 = phi_52 * self.W * np.pi
        b5 = -2 * phi_52 * self.W * np.pi * phi_51 * z51
        c5 = phi_52 * self.W * np.pi * phi_51 * (z51**2) - V5

        R52 = (b5 + np.sqrt(b5**2 - 4 * a5 * c5)) / (2 * a5)
        R53 = R52 - z51
        h5 = R52 * (1 - np.cos(self.theta_wall))
        h53 = R53 * (1 - np.cos(self.theta_wall))

        # New section
        h5b = h53 - self.H
        h5b[h5b < 0] = 0
        c5b = 2 * R52 * np.sin(np.arccos(1 - (h5b / R52)))
        c5b[c5b < 0] = 0

        # Update F5 array
        F5[:, 7] = R52                            # Radius of Curvature
        F5[:, 6] = R52                            # R for plotting/coalescence
        F5[:, 12] = 2 * R52 * np.sin(self.theta_wall)  # Length along channel LD
        F5[:, 14] = R53 * (1 - np.cos(self.theta_wall)) * self.W  # Cross-sectional area
        F5[:, 14] = h5 * self.W                        # May affect 25/06/2020
        F5[F5[:, 14] > self.H * self.W, 14] = self.H * self.W
        F5[:, 13] = np.pi * R52 * phi_52 * self.W      # Surface area
        F5[:, 10] = (self.H - h5) / 2                  # Medial axis b
        F5[:, 16] = 0                             # GDL surface coverage
        F5[:, 16] = c5b * self.W                       # New estimation 11/06/2020
        F5[:, 2] = self.W / 2                          # x position
        F5[:, 3] = self.H + (R52 - h5)                 # y position
        F5[:, 8] = self.W + 2 * (R52 * (1 - np.cos(self.theta_wall)))  # Rpore
        F5[:, 15] = self.W                             # LAD
        F5[:, 17] = F5[:, 12] * self.W                 # Liquid solid area
        F5[:, 11] = h5
        F5[:, 9] = h53                            # New droplet height
        # end of if condition
    
        if "h5" in globals():
            del h5

        return F5
    
    def update_plug(self, F6):
        rel_v6 = self.uin - F6[:, 19]  # Adjusted for 0-based indexing

        Ca6 = rel_v6 * self.mug[0] / self.sigma
        A6 = (self.rhoa * (rel_v6**2)) / (4 * self.sigma * (1 - np.cos(self.theta_wall)))

        # Coefficients for equation
        a6 = A6
        b6 = 1 + (3 * Ca6 * self.H / (1 - np.cos(self.theta_wall))) - (2 * A6 * self.H)
        c6 = -(3 * Ca6 * self.H / (1 - np.cos(self.theta_wall))) - (2 * self.H)
        d6 = self.H**2

        # Anonymous functions for f6 and df6
        f6 = lambda h6: a6 * (h6**3) + b6 * (h6**2) + (c6 * h6) + d6
        df6 = lambda h6: 3 * a6 * (h6**2) + 2 * b6 * h6 + c6

        # Initializations
        h6 = np.zeros_like(self.uin)
        holde6 = h6.copy()
        h16 = h6.copy()
        hnew6 = holde6 + 10000

        f1_error6 = 1e-9
        iter6 = 0
        w6 = 0.7

        # Newton-Raphson iterations to solve for h6
        while np.sqrt(np.abs(np.dot(holde6 - hnew6, holde6 - hnew6.T))) > 1e-12:
            hnew6 = h16 - f6(h16) / (w6 * df6(h16))
            #hnew6 = h16 - np.linalg.solve(w6 * df6(h16), f6(h16))
            holde6 = h16
            h16 = hnew6
            iter6 += 1

        # Post-processing: ensuring h16 remains within bounds
        h16 = np.clip(h16, 0, self.H)

        # Assign maximum height before deformation in capillary bridge
        F6[:, 25] = h16  # Adjusted for 0-based indexing
                    
        # Start of geometry section

        F6[:, 14] = self.H * self.W  # Cross-section area, equivalent to F6(:,15) in MATLAB (adjusted for 0-based indexing)
        h6 = F6[:, 25]     # Equivalent to F6(:,26), as MATLAB is 1-based

        theta_61 = np.pi - (2 * self.theta_wall)
        theta_62 = 2 * (self.theta_wall - (np.pi / 4))
        R61 = (self.W / 2) * (1 / np.cos(theta_61))
        x61 = np.tan(np.pi / 4) * h6
        x62 = x61 / np.tan(theta_62)
        R62 = F6[:, 7]     # Equivalent to F6(:,8)
        y6 = self.H + x62

        # Calculate L6 using the given equation
        L6 = (F6[:, 0] - (2 * h6 * x61 * self.W) - ((R62**2) * (theta_62 - np.sin(theta_62)) * self.W)) / \
            ((h6 * self.W) - ((R61**2) / 2) * (theta_61 - np.sin(theta_61)))

        L6[L6 < 0] = 0  # Replace any negative values with 0
        L6 += 2 * R62

        R6plot = (L6**2) / (8 * h6) + (h6 / 2)
        y6plot = self.H + R6plot - h6

        # Update F6 array with calculated values
        F6[:, 7] = R62         # Radius of Curvature
        F6[:, 6] = R6plot      # R for plotting/coalescence
        F6[:, 12] = L6         # Length along channel LD

        # Cross-section area
        F6[:, 14] = np.minimum(h6 * self.W, self.H * self.W)  # Ensure values do not exceed H * W

        # Surface area
        F6[:, 13] = self.W * L6

        # Medial axis b (height)
        F6[:, 10] = (self.H - h6) / 2

        # x position
        F6[:, 2] = self.W / 2

        # y position
        F6[:, 3] = y6plot

        # Rpore
        F6[:, 8] = self.W + 2 * (R62 * (1 - np.cos(self.theta_wall)))

        # LAD
        F6[:, 15] = F6[:, 8]

        # Liquid-solid area
        F6[:, 17] = (L6 * self.W) + (2 * h6 * L6)

        # Other assignments
        F6[:, 11] = self.W
        F6[:, 9] = h6
        
        if "h6" in globals():
            del h6
        if "R6plot" in globals():
            del R6plot
        if  "y6plot" in globals():
            del y6plot
        
        if "L6" in globals():
            del L6

        if "R62" in globals():
            del R62
        # end of if condition

        return F6
    
    def update_F7(self, F7):
        # Start of calculations
        z71 = ((self.W / 2) / np.cos(self.theta_wall)) * (1 - np.cos((np.pi / 2) - self.theta_wall))
        R71 = (self.W / 2) * (1 / np.cos(self.theta_wall))
        theta_71 = np.pi - (2 * self.theta_wall)
        theta_72 = 2 * self.theta_wall

        phi_71 = (R71**2) * (theta_71 - np.sin(theta_71)) / (2 * z71 * self.W)
        phi_72 = (theta_72 - np.sin(theta_72)) / (2 * np.pi)

        a7 = phi_72 * self.W * np.pi
        b7 = -2 * phi_72 * self.W * np.pi * phi_71 * z71
        c7 = phi_72 * self.W * np.pi * phi_71 * (z71**2) - F7[:, 0]

        # Solve the quadratic equation for R72
        R72 = (b7 + np.sqrt(b7**2 - 4 * a7 * c7)) / (2 * a7)
        R73 = R72 - z71
        h7 = R72 * (1 - np.cos(self.theta_wall))
        h73 = R73 * (1 - np.cos(self.theta_wall))

        # New section added on 11/06/2020
        h7b = h73 - self.H
        h7b[h7b < 0] = 0

        c7b = 2 * R72 * np.sin(np.arccos(1 - (h7b / R72)))
        if self.theta_wall > (np.pi / 2):
            c7b = 2 * R73 * np.sin(np.arccos(1 - (h7b / R73)))
        c7b[c7b < 0] = 0

        # New derivation October 2020
        L7 = F7[:, 0] / (self.H * self.W)

        # Update F7 array with the calculated values
        F7[:, 7] = R72  # Radius of Curvature for plotting
        F7[:, 6] = R72  # Radius for plotting/coalescence
        F7[:, 12] = 2 * R72 * np.sin(self.theta_wall)  # Length along channel LD

        # Cross-sectional area
        F7[:, 14] = np.minimum(h73 * self.W, self.H * self.W)  # Ensures values do not exceed H * W

        # Surface area
        F7[:, 13] = np.pi * R72 * phi_72 * self.W

        # Medial axis b
        F7[:, 10] = (self.H - h7) / 2
        F7[:, 16] = 0       # GDL surface Coverage
        # GDL surface coverage
        F7[:, 7] = L7 / 2  # Radius of Curvature
        F7[:, 6] = L7 / 2  # Radius for plotting/coalescence
        F7[:, 12] = L7  # Length along channel LD

        # x and y positions
        F7[:, 2] = self.W / 2  # x position
        F7[:, 3] = self.H / 2  # y position

        # Rpore and LAD
        F7[:, 8] = self.W + 2 * (R72 * (1 - np.cos(self.theta_wall)))  # Rpore
        F7[:, 15] = F7[:, 8]  # LAD

        # Liquid-solid area
        F7[:, 17] = F7[:, 12] * self.W  # Liquid-solid area

        # New droplet height
        F7[:, 11] = h7
        F7[:, 9] = h73  # New droplet height

    def balance_force(self):
        # First find projected cross sectional area defined from classes
        # Update values where condition D(:,15) > (H*W)
        self.D[self.D[:, 14] > (self.H * self.W), 14] = (self.H * self.W)  

        # Assign P_A with column 14
        P_A = self.D[:, 14]

        # Set the air velocity in column 21 
        self.D[:, 21] = self.u_a[0]  # Assuming u_a is a single value or first entry is used

        # Update D(:,20) where it's greater than D(:,22)
        self.D[self.D[:, 19] > self.D[:, 21], 19] = self.D[self.D[:, 19] > self.D[:, 21], 21]

        # Use mass balance (continuity equation) to find velocity of air
        U_I = (self.D[:, 21] * self.H * self.W) / ((self.H * self.W) - P_A)

        # Determine pressure force from Bernoulli's equation (pressure to kinetic)
        self.DP_p = (self.rhoa / 2) * (((U_I - self.D[:, 19]) ** 2) - (self.D[:, 21] ** 2))

        # Pressure Force = Pressure Difference * Cross section area
        FPressure = self.DP_p * P_A
        FPressure = np.nan_to_num(FPressure)  # Remove NaNs, replacing with 0

        # Determine Shear Force gas-liquid on each droplet (parallel plate with b)
        self.DP_v = (3 * self.mug[0] * (U_I - self.D[:, 19])) / self.D[:, 10]
        FShear = self.DP_v * self.D[:, 13]
        FShear = np.nan_to_num(FShear)  # Remove NaNs, replacing with 0

        # Shear Force liquid-solid
        FShear_ls = ((self.muw * self.D[:, 19]) / (self.D[:, 6] / 2)) * self.D[:, 17]

        # Special case for condition D(:,6) == 6
        mask = self.D[:, 5] == 6
        FShear_ls[mask] = (6 * (self.muw * self.D[mask, 19]) / self.D[mask, 9]) * self.D[mask, 17]
        FShear_ls = np.nan_to_num(FShear_ls)  # Remove NaNs, replacing with 0

        # Total Drag Force
        self.D[:, 22] = FShear + FPressure - FShear_ls

        # Set any negative total drag forces to 0
        self.D[self.D[:, 22] < 0, 22] = 0

        # for plug flow
        mask1 = self.D[:, 5] == 7
        mask2 = self.D[:, 0] > 0
        index = mask1 & mask2
        #index = np.where(D[:, 5] == 7 & D[:, 0] > 0)
        Fshearplug = (( 6 * self.muw * self.uin ) / self.H) * (2 * ( self.H * self.D[index, 12]) + 2 * ( self.W * self.D[index, 12])) # N
        self.DPplug = Fshearplug / (self.H * self.W)
        DP3 = self.DPplug # this is not used anymore afterwards
        #DP3[index, 0] = DPplug

        # new oct 2020
        bp = self.W / 2
        cp = self.H / 2
        betap = (( 1/3) - (64 / (np.pi**5)) * ((cp / bp) * np.tanh(np.pi * bp / (2 * cp))))
        DPplug = (self.uin * self.muw * self.D[index, 12]) / (cp**2 * betap)
        DPplug = np.nan_to_num(DPplug, nan = 0.0, posinf = 0.0, neginf = 0.0)
    
    def adhesion_force(self):
        # Adhesion Force based on contact line normal to flow and contact angle

        ADV = np.ones((self.D.shape[0],)) * self.theta_GDL

        ADV[self.D[:, 5] == 1] = self.theta_GDL     # emerging
        ADV[self.D[:, 5] == 2] = self.theta_GDL     # isolated
        ADV[self.D[:, 5] == 3] = self.theta_wall    # side wall
        ADV[self.D[:, 5] == 4] = self.theta_wall    # corner droplet
        ADV[self.D[:, 5] == 5] = self.theta_wall    # truncated capillary bridge
        ADV[self.D[:, 5] == 6] = self.theta_wall    # plug
        ADV[self.D[:, 5] == 7] = self.theta_wall    # plug

        # Receding angle based on constant CAH (contact angle hysteresis)
        REC = ADV - self.theta_hyst

        REC[self.D[:, 5] == 5] = self.theta_wall - 1  # hysteresis when not attached to GDL
        REC[self.D[:, 5] == 6] = self.theta_wall - 1
        REC[self.D[:, 5] == 7] = self.theta_wall - 1
        REC[self.D[:, 5] == 3] = self.theta_wall - 1

        # Adhesion force calculation
        self.D[:, 23] = self.sigma * self.D[:, 15] * (np.cos(REC) - np.cos(ADV))  # new adhesion

        # Special case for plug
        self.D[self.D[:, 5] == 6, 23] = self.sigma * self.D[self.D[:, 5] == 6, 15] * (np.cos(REC[self.D[:, 5] == 6]) - np.cos(ADV[self.D[:, 5] == 6]))

        # Record Pressure Drop from Droplets Alone
        self.DP = self.DP_v + self.DP_p
        self.DP[self.D[:, 5] == 7] = self.DPplug

    def compute_pressure_drop(self):
        ## Determine Pressure Drop in Channel

        # single phase pressure Drop
        bp = self.W / 2
        cp = self.H / 2
        betap = ((1/3) - (64 / (np.pi**5)) * (cp / bp) * np.tanh((np.pi * bp) / (2 * cp)))
        DPsinglephase = (self.uin * self.mug * self.dz) / (cp**2 * betap)
        DP = np.nan_to_num(DP, nan=0.0, posinf=0.0, neginf=0.0)
        DP = np.abs(DP)

        TotalP = np.sum(DPsinglephase) + np.sum(DP)

        self.Rel_perm = self.uin * self.mug[0] / TotalP
        self.perm = self.uin * self.mug[0] / np.sum(DPsinglephase)

        # Initialise simulation with droplets already present
        # here are some lines commented out in the original code
        self.Ps = self.Psat(self.T)
        self.RH = ( self.Cw * 8.314 * self.T ) / self.Ps

    def post_processing(self):
        # Calculate the regime volume
        RegimeVolume = np.array([np.sum(self.D[self.D[:, 5] == i, 0]) for i in range(0, 8)])

        # Calculate regime saturation
        RegimeSaturation = RegimeVolume / np.sum(RegimeVolume)

        # Save the regime saturation for the current iteration
        #RegimeSatSave[ic, :] = RegimeSaturation
        RegimeSatSave = RegimeSaturation

        # ==========  Determine Regimes Along the Channel (in progress) ========== 
        self.ct += self.dt

        if self.ct > self.write_precision:
            nseg = self.nz / 2           # number of channel segments
            nseg = 20
            Dseg = self.L / nseg

            segment = np.arange(0, self.L + Dseg, Dseg).transpose()
            segment = np.vstack(8 * [segment]).transpose()

            if time_value == 0:
                avregime_new = np.zeros((segment.shape[0], 8))
                plottimer = 0
                av_vol_frac_i = np.zeros((1, segment.shape[0]))

            # save previous timestep average
            avregime_i = avregime_new


            # Iterate through each segment to determine the fraction of each regime
            for is_idx in range(len(segment)):
                segment_start = segment[is_idx, 0] - Dseg
                segment_end = segment[is_idx, 0] + Dseg
                
                # Calculate for each regime (1 to 7)
                for regime in range(1, 8):
                    segment[is_idx, regime] = np.sum(
                        (self.D[:, 4] < segment_end) & 
                        (self.D[:, 4] > segment_start) & 
                        (self.D[:, 5] == regime) & 
                        (self.D[:, 0] > 0)
                    )

            segmentRegime = segment
            segmentRegime[:, 1:] = segment[:, 1:] / np.reshape(np.sum(segment[:, 1:], 1), (segment.shape[0], 1))

            time_value += 1

            # ========== Tracking average without saving all timesteps ========== 
            segmentRegime = np.nan_to_num(segmentRegime)
            avregime_new = (((avregime_i) * (time_value -1)) + segmentRegime) / time_value
            # use new average procedure

            # TODO Plot visualisation in the original file commented out

            # ========== calculate volume fraction over length ========== 

            Vp = self.D[:, 0]            # volume of droplets
            zdrop = self.D[:, 4]         # z position of droplets
            Ap = self.D[:, 14]           # projected area of droplet
            Lp = self.D[:, 12]
            Regime_vol = self.D[:, 5]

            # zp +- LD/2 will find the maximum range of droplet in z direction
            zdrop_min = self.D[:, 4] - self.D[:, 12] / 2      # minimum z position of droplets
            zdrop_max = self.D[:, 4] - self.D[:, 12] / 2      # maximum z posistion of droplets

            # assume constant variation of volume over its length in the channel
            NZ = nseg + 1
            DZ = self.L / NZ

            # Define new grid for cell centers of the channel
            Z = np.arange(DZ/2, self.L, DZ) # TODO check if ends are the same

            # Distance from particle p and cell k
            Spk = np.sqrt((np.reshape(Z, (1, Z.shape[0])) - np.reshape(zdrop, (zdrop.shape[0],1)))**2)

            # Overlap length
            Lpk = (Lp/2) + (DZ/2)
            Lpk = np.reshape(Lpk, (Lpk.shape[0], 1))
            overlap = Lpk - Spk

            # Set non-positive values to zero
            overlap[overlap < 0] = 0

            # Set values greater than cell length to cell length
            overlap[overlap > DZ] = DZ

            # Divide overlap by the length of the droplet in the length direction
            Lp = np.reshape(Lp, (Lp.shape[0], 1))
            overlap = overlap / Lp

            # Replace NaN or Inf values with 0
            overlap[np.isnan(overlap) | np.isinf(overlap)] = 0

            # Cap overlap at 1
            overlap[overlap > 1] = 1

            # Calculate water cell volume
            Vp = np.reshape(Vp, (Vp.shape[0], 1))
            water_cell_volume = overlap * Vp

            # Calculate regime cell volume (modify if needed)
            Regime_vol = np.reshape(Regime_vol, (Regime_vol.shape[0], 1))
            regime_cell_volume = overlap * Regime_vol

            # Calculate volume fraction
            vol_fraction = np.sum(water_cell_volume) / (DZ * self.W * self.H)
            
            av_vol_frac = ((av_vol_frac_i) * (time_value - 1)) * vol_fraction / (time_value)
            av_vol_frac_i = av_vol_frac

            # TODO Matlab Plot code

            ct = 0

    def save_data(self):
        self.droplets_over_time.update({self.tt : self.D})

if __name__ == "__main__":
    test = DPMFuelCellChannel()
    test.run()

    print(1+1)