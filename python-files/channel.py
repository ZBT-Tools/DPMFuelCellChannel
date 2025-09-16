
from dataclasses import dataclass, field

@dataclass()
class Channel():
    """
    Represents a rectangular fluid channel geometry.
    x axis - width of channel
    y axis - height of the channel
    z axis - length

    Attributes:
        length (float): The length of the channel (m).
        width (float): The width of the channel (m).
        height (float): The height of the channel (m).
        area_GDL (float): Area of the gas diffusion layer (m²), computed as length × width.
        volume (float): Volume of the channel (m³), computed as area_GDL × height.
        xmax (float): Maximum x-coordinate (m), equal to width.
        xmin (float): Minimum x-coordinate (m), set to 0.0.
        ymax (float): Maximum y-coordinate (m), equal to height.
        ymin (float): Minimum y-coordinate (m), set to 0.0.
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

        
