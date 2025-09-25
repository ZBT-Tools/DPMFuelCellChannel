
from dataclasses import dataclass, field

@dataclass()
class Channel():
    """
    Geometric representation of a rectangular channel in a fuel-cell simulation.

    Parameters
    ----------
    length : float
        Length of the channel in the z-direction (m).
    width : float
        Width of the channel in the x-direction (m).
    height : float
        Height of the channel in the y-direction (m).

    Attributes
    ----------
    area_GDL : float
        Projected gas diffusion layer (GDL) area, defined as `length * width` (m²).
    area_cross_section : float
        Cross-sectional area of the channel, defined as `width * height` (m²).
    volume : float
        Volume of the channel, defined as `area_GDL * height` (m³).
    xmax : float
        Maximum x-coordinate (equal to `width`).
    xmin : float
        Minimum x-coordinate (fixed at 0.0).
    ymax : float
        Maximum y-coordinate (equal to `height`).
    ymin : float
        Minimum y-coordinate (fixed at 0.0).
    zmax : float
        Maximum z-coordinate (equal to `length`).
    zmin : float
        Minimum z-coordinate (fixed at 0.0).
    """
    length: float
    width: float
    height: float
    area_GDL: float = field(init=False)
    area_cross_section: float = field(init=False)
    volume: float = field(init=False)
    xmax: float = field(init=False)
    xmin: float = field(init=False)
    ymax: float = field(init=False)
    ymin: float = field(init=False)
    zmin: float = field(init=False)
    zmax: float = field(init=False)

    def __post_init__(self):
        self.area_GDL = self.length * self.width
        self.area_cross_section = self.width * self.height
        self.volume = self.area_GDL * self.height
        self.xmax = self.width
        self.xmin = 0.0
        self.ymax = self.height
        self.ymin = 0.0
        self.zmax = self.length
        self.zmin = 0.0

        
