import numpy as np
from dataclasses import dataclass, field
from initalisation import calc_flow_rate_from_velocity
from pores import Pores
from constants import *

@dataclass
class Droplets():
    """
    Container for all per-droplet arrays and batch operations in the fuel‐cell channel.

    Attributes
    ----------
    volume : np.ndarray
        Droplet volumes (m³).
    flow_rate : np.ndarray
        Water flow rates into droplets (m³/s).
    xcoord : np.ndarray
        x‐positions of droplet centers (m).
    ycoord : np.ndarray
        y‐positions of droplet centers (m).
    zcoord : np.ndarray
        z‐positions (heights) of droplet centers (m).
    state : np.ndarray
        Integer state codes for each droplet (emerging, plug flow, etc.).
    radius : np.ndarray
        Spherical‐cap radius of each droplet (m).
    contact_radius : np.ndarray
        Base (contact‐line) radius of each droplet (m).
    radius_pore : np.ndarray
        Corresponding pore radius for each droplet (m).
    height : np.ndarray
        Cap heights of droplets above the surface (m).
    medial_axis : np.ndarray
        Medial‐axis lengths inside each pore (m).
    characteristic_length : np.ndarray
        Characteristic bridge lengths across droplets (m).
    length : np.ndarray
        Generic length array for tracking (m).
    area_surface : np.ndarray
        Wetted surface area of each droplet (m²).
    area_cross_section : np.ndarray
        Cross‐sectional area of each droplet (m²).
    length_adhesion_contact_line : np.ndarray
        Contact‐line length normal to flow for adhesion calculations (m).
    area_GDL : np.ndarray
        Area of gas‐diffusion layer covered by each droplet (m²).
    area_solid_liquid_coverage : np.ndarray
        Solid–liquid interface area coverage (m²).
    volume_evaporation : np.ndarray
        Evaporated volume per droplet (m³).
    velocity_droplets : np.ndarray
        Droplet velocity magnitudes (m/s).
    velocity_air : np.ndarray
        Local air velocity at each droplet (m/s).
    velocity_air_channel_section : np.ndarray
        Average air velocity in the channel cross‐section (m/s).
    force_drag : np.ndarray
        Drag force on each droplet (N).
    force_adhesion : np.ndarray
        Adhesion (capillary) force on each droplet (N).
    angle_apparent_contact : np.ndarray
        Apparent contact angle at the three‐phase line (rad).
    height_limit_slug : np.ndarray
        Maximum height before slug formation for each droplet (m).
    temperature_droplet : np.ndarray
        Temperature of each droplet (K).

    _list_attributes : list[np.ndarray]
        Internal list of all ndarray attributes for bulk operations.
    """
    volume : np.ndarray                         # 0 Column in previous implementation
    flow_rate: np.ndarray                       # 1
    xcoord: np.ndarray                          # 2
    ycoord: np.ndarray                          # 3
    zcoord: np.ndarray                          # 4
    state: np.ndarray                           # 5
    radius: np.ndarray                          # 6
    contact_radius: np.ndarray                  # 7
    radius_pore: np.ndarray                     # 8
    height: np.ndarray                          # 9
    medial_axis: np.ndarray                     # 10
    characteristic_length: np.ndarray           # 11
    length: np.ndarray                          # 12
    area_surface: np.ndarray                    # 13
    area_cross_section: np.ndarray              # 14
    length_adhesion_contact_line: np.ndarray    # 15
    area_GDL: np.ndarray                        # 16
    area_solid_liquid_coverage: np.ndarray      # 17
    volume_evaporation: np.ndarray              # 18
    velocity_droplets: np.ndarray               # 19
    velocity_air: np.ndarray                    # 20
    velocity_air_channel_section: np.ndarray    # 21
    force_drag: np.ndarray                      # 22
    force_adhesion: np.ndarray                  # 23
    angle_apparent_contact: np.ndarray          # 24
    height_limit_slug: np.ndarray               # 25
    temperature_droplet: np.ndarray             # 26

    _list_attributes: list[np.ndarray] =  field(init=False)

    def __post_init__(self):
        """
        Populate `_list_attributes` with all ndarray attributes for vectorized operations.
        """

        # the order of the list ist important, because it is used 
        self._list_attributes = [self.volume, self.flow_rate, self.xcoord,
                                 self.ycoord, self.zcoord, self.state,
                                 self.radius, self.contact_radius,
                                 self.radius_pore, self.height, self.medial_axis,
                                 self.characteristic_length, self.length,
                                 self.area_surface, self.area_cross_section,
                                 self.length_adhesion_contact_line, self.area_GDL,
                                 self.area_solid_liquid_coverage, self.volume_evaporation,
                                 self.velocity_droplets, self.velocity_air, 
                                 self.velocity_air_channel_section, self.force_drag,
                                 self.force_adhesion, self.angle_apparent_contact,
                                 self.height_limit_slug, self.temperature_droplet]
        
    # it seems like, the list _list_attributes does not automatically refreshes
    # this needs to be called in every wrapper
    def refresh(self):
        self.__post_init__()

    @classmethod
    def create_new_droplets(cls, pores:Pores,
                            radius:float,
                            initial_height:float =1e-9,
                            initial_temperature=343,
                            theta_GDL:float=np.deg2rad(120),
                            theta_hyst:float=np.deg2rad(25)):
        """
        Construct a new Droplets instance initialized for each pore.

        Parameters
        ----------
        pores : Pores
            Pore geometry object with attributes `number_pores`, `xcoord`, `ycoord`, `zcoord`.
        radius : float
            Initial droplet and contact‐line radius (m).
        initial_height : float, optional
            Starting cap height for each droplet (m).
        initial_temperature : float, optional
            Initial droplet temperature (K).
        theta_GDL : float, optional
            GDL contact angle (radians)
        theta_hyst : float, optional
            contact angle hysteresis (radians)

        Returns
        -------
        Droplets
            A new instance with arrays sized to `pores.number_pores` and
            zeroed state, volume, velocity, etc.
        """
        number_droplets = pores.number_pores
        
        volume = np.zeros(number_droplets)
        _, flow_rate_pore = calc_flow_rate_from_velocity(velocity_water=0.1, pores=pores)
        flow_rate = flow_rate_pore * np.ones(number_droplets)
        xcoord = np.copy(pores.xcoord)
        ycoord = np.copy(pores.ycoord)
        zcoord = np.copy(pores.zcoord)
        state = np.zeros(number_droplets)
        radius_droplet = radius * np.ones(number_droplets)
        contact_radius = radius * np.ones(number_droplets)
        radius_pore = radius * np.ones(number_droplets)
        height = initial_height * np.ones(number_droplets)
        medial_axis = np.zeros(number_droplets)
        characteristic_length = np.zeros(number_droplets)
        length = np.zeros(number_droplets)
        area_surface = np.zeros(number_droplets)
        area_cross_section = np.zeros(number_droplets)
        length_adhesion_contact_line = 2 * radius * np.ones(number_droplets) # TODO # contact line normal to flow (adhesion force length) NAME?
        area_GDL = np.zeros(number_droplets)
        area_solid_liquid_coverage = np.zeros(number_droplets)
        volume_evaporation = np.zeros(number_droplets)
        velocity_droplets = np.zeros(number_droplets)
        velocity_air = np.zeros(number_droplets)
        velocity_air_channel_section = np.zeros(number_droplets)
        force_drag = np.zeros(number_droplets)
        force_adhesion =  (24/(np.pi**3)) * TENSION_WATER * 2 * length_adhesion_contact_line * (np.cos(theta_GDL - theta_hyst) - np.cos(theta_GDL)) # adhesion force (N) None# TODO
        angle_apparent_contact = np.zeros(number_droplets)
        height_limit_slug = np.ones(number_droplets)
        temperature_droplet = np.ones(number_droplets) * initial_temperature

        return cls(volume, flow_rate, xcoord, ycoord, zcoord, state,
                radius_droplet, contact_radius, radius_pore, height,
                medial_axis, characteristic_length, length, area_surface,
                area_cross_section, length_adhesion_contact_line, area_GDL,
                area_solid_liquid_coverage, volume_evaporation, velocity_droplets,
                velocity_air, velocity_air_channel_section, force_drag,
                force_adhesion, angle_apparent_contact, height_limit_slug, temperature_droplet)


    
    def keep_droplets(self, mask):
        """
        Filter all droplet arrays in place using a boolean mask.

        Parameters
        ----------
        mask : np.ndarray
            Boolean array of shape (n_droplets,) indicating which to keep.
        """
        # selects only the droplets where mask is true
        for i, _ in enumerate(self._list_attributes):
            self._list_attributes[i] = self._list_attributes[i][mask]

    def select(self, mask: np.ndarray) -> "Droplets":
        """
        Return a new Droplets object containing only the rows where `mask` is True.
        """
        # slice every array in the same order
        sliced = [arr[mask] for arr in self._list_attributes]
        # unpack into a new Droplets
        return Droplets(*sliced)

    def concatenate(self, other: "Droplets", axis: int = 0) -> "Droplets":
        """
        Return a new Droplets by concatenating corresponding arrays
        from `self` and `other` along the given axis.
        """
        # sanity check: same number of attributes
        if len(self._list_attributes) != len(other._list_attributes):
            raise ValueError("Cannot concatenate: attribute mismatch")

        # concatenate each pair of arrays
        combined = [
            np.concatenate((a, b), axis=axis)
            for a, b in zip(self._list_attributes, other._list_attributes)
        ]

        # unpack into a new Droplets
        return Droplets(*combined)

    # optional: make + shorthand for concatenate
    __add__ = concatenate

    def to_array(self) -> np.ndarray:
        """
        Return a 2D array where each row is a droplet and each column is one of the attributes.
        
        Returns
        -------
        np.ndarray
            A 2D array of shape (num_droplets, num_attributes).
        """
        return np.column_stack(self._list_attributes)
    
    # TODO this should be improved
    def get_number_droplets(self) -> int:
        return self.volume.shape[0]