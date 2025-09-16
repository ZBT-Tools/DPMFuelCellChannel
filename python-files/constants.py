# constants for the state of the droplets
TOPOLOGY_GHOST_DROPLET = 0  # used for droplets with no volume yet
TOPOLOGY_EMERGING = 1
TOPOLOGY_ISOLATED = 2
TOPOLOGY_SIDE_WALL = 3
TOPOLOGY_CORNER = 4
TOPOLOGY_CAPILLARY_BRIDGE = 5
TOPOLOGY_FILMFLOW = 6
TOPOLOGY_PLUGFLOW = 7

# physical constants

DIFFUSION_O2_N = 2.19e-5        # Diffusion coefficient of oxygen in nitrogen, old name Do2
DENSITY_WATER = 1e3             # density of water (kg / m3) old name rhow
DENSITY_AIR = 1                 # density of air (kg/m3) old name: rhoa
TENSION_WATER = 0.072           # surface tension of water, old name: sigma
VISCOSITY_WATER = 0.0006539                 # viscosity of water (kg m-2 s-1), old name: muw
MOLAR_MASS_H2O = 0.018  # kg / mol
FARRADAY_CONSTANT = 96487 # Farraday constant 
