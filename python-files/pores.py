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
        self.zcoord = np.linspace(0.0, 1.0, self.number_pores) * 1.0005 / channel.length

    def create_randomly_spaced_pores(self, channel:Channel):
        self.xcoord = np.random.rand(self.number_pores) * channel.width
        self.ycoord = np.zeros(self.number_pores)
        self.zcoord = np.random.rand(self.number_pores) * 1.0005 / channel.length   