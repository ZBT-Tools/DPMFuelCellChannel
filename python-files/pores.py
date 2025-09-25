import numpy as np
from dataclasses import dataclass, field
from channel import Channel

@dataclass
class Pores():
    """
    Representation of pores in a channel for pore-scale simulations.

    Attributes
    ----------
    number_pores : int
        Number of pores in the channel.
    radius_max : float, optional
        Maximum pore radius in meters (default: 0.5 * 50e-6). Currently fixed.
    pore_area : float
        Cross-sectional area of a single pore (m²), computed from `radius_max`.
    xcoord : np.ndarray
        x-coordinates of pore centers (m). Created after pore generation.
    ycoord : np.ndarray
        y-coordinates of pore centers (m). Created after pore generation.
    zcoord : np.ndarray
        z-coordinates of pore centers (m). Created after pore generation.
    """
    number_pores : int
    radius_max : float = field(default= 0.5 * 50e-6)
    
    pore_area: float = field(init=False)

    def __post_init__(self):
        self.pore_area = np.pi * self.radius_max**2

    def create_evenly_spaces_pores(self, channel:Channel):
        """
        Generate pore positions evenly spaced along the channel.

        Parameters
        ----------
        channel : Channel
            Channel object providing geometry information. Must have attributes:
            - `xmax` : float
                Maximum x-coordinate of the channel.
            - `length` : float
                Length of the channel (m).
        """
        self.xcoord = np.linspace(self.radius_max, channel.xmax - self.radius_max, self.number_pores)
        self.ycoord = np.zeros(self.number_pores)
        self.zcoord = np.linspace(0.0, 1.0, self.number_pores) * (channel.length / 1.0005) 

    def create_randomly_spaced_pores(self, channel:Channel):
        """
        Generate pore positions randomly within the channel.

        Parameters
        ----------
        channel : Channel
            Channel object providing geometry information. Must have attributes:
            - `width` : float
                Width of the channel (m).
            - `length` : float
                Length of the channel (m).
        """
        self.xcoord = np.random.rand(self.number_pores) * channel.width
        self.ycoord = np.zeros(self.number_pores)
        self.zcoord = np.random.rand(self.number_pores) * (channel.length / 1.0005) 

    def select(self, mask: np.ndarray) -> "Pores":
        """
        Create a new Pores object containing only the pores that satisfy a mask.

        Parameters
        ----------
        mask : np.ndarray of bool
            Boolean mask of length `number_pores`. Entries set to True select
            the corresponding pore.

        Returns
        -------
        Pores
            A new Pores object containing only the selected pores.

        Raises
        ------
        ValueError
            If the mask does not match the number of pores.
        Return a brand-new Pores object containing only the pores selected by the mask
        where mask[i] is True.
        """

        if mask.shape[0] != self.number_pores:
            raise ValueError("Mask length must match number of pores.")

        # 1. Count how many survive
        n_new = int(np.count_nonzero(mask))
        # 2. Instantiate a fresh object (pore_area is recomputed)
        new = Pores(number_pores=n_new, radius_max=self.radius_max)
        # 3. Copy over filtered coords
        new.xcoord = self.xcoord[mask].copy()
        new.ycoord = self.ycoord[mask].copy()
        new.zcoord = self.zcoord[mask].copy()
        return new   