import abc

class DropletState(abc.ABC):
    pass

class EmergingDroplet(DropletState):
    pass

class IsolatedDroplet(DropletState):
    pass

class SideWallDroplet(DropletState):
    pass

class CornerDroplet(DropletState):
    pass

class BridgeDroplet(DropletState):
    pass

class FilmDroplet(DropletState):
    pass

class PlugDroplet(DropletState):
    pass
