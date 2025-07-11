
from dataclasses import dataclass, field

@dataclass()
class Channel():
    length: float
    width: float
    height: float
    area_GDL: float = field(init=False)
    volume: float = field(init=False)
    xmax: float = field(init=False)
    xmin: float = field(init=False)
    ymax: float = field(init=False)
    ymin: float = field(init=False)

    def __post_init__(self):
        self.area_GDL = self.length * self.width
        self.volume = self.area_GDL * self.height
        self.xmax = self.width
        self.xmin = 0.0
        self.ymax = self.height

        
