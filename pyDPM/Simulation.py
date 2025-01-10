import pandas as pd
import numpy as np
from Engines import PhysicsEngine, ChemistryEngine
from Geometry import Channel

class SimulationController():

    def __init__(self):
        self.physics = PhysicsEngine()
        self.chem = ChemistryEngine()
        self.geometry = Channel()