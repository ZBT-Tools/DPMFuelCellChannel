import numpy as np
from dataclasses import dataclass, field
from channel import Channel

@dataclass
class Pores():
    number_pores : int
    radius_max : float = field(default= 0.5 * 50e-6)
    
    pore_area: float = field(init=False)

    def __post_init__(self):
        self.pore_area = np.pi * self.radius_max**2

    def create_evenly_spaces_pores(self, channel:Channel):
        self.xcoord = np.linspace(self.radius_max, channel.xmax - self.radius_max, self.number_pores)
        self.ycoord = np.zeros(self.number_pores)
        self.zcoord = np.linspace(0.0, 1.0, self.number_pores) * (channel.length / 1.0005) 

    def create_randomly_spaced_pores(self, channel:Channel):
        self.xcoord = np.random.rand(self.number_pores) * channel.width
        self.ycoord = np.zeros(self.number_pores)
        self.zcoord = np.random.rand(self.number_pores) * (channel.length / 1.0005) 

    def select(self, mask: np.ndarray) -> "Pores":
        """
        Return a brand-new Pores object containing only the pores selected by the mask
        where mask[i] is True.
        """
        # 1. Count how many survive
        n_new = int(np.count_nonzero(mask))
        # 2. Instantiate a fresh object (pore_area is recomputed)
        new = Pores(number_pores=n_new, radius_max=self.radius_max)
        # 3. Copy over filtered coords
        new.xcoord = self.xcoord[mask].copy()
        new.ycoord = self.ycoord[mask].copy()
        new.zcoord = self.zcoord[mask].copy()
        return new   