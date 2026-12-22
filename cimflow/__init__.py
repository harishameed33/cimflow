"""CiMFlow: CiMNor's 2-D incompressible flow solver for bodies in a channel.

    from cimflow import Simulation, Domain, Square, Heave
    sim = Simulation(Domain(-20, 40, -20, 20, n_per_d=20), Square(), Re=200, dt=0.05,
                     motion=Heave(amplitude=0.1, frequency=0.063))
    sim.run(t_end=100, print_every=200)
"""
from .grid import Domain, StretchedDomain, Boundaries, CHANNEL, CAVITY, SLIP_BOX
from .bodies import Rectangle, Square, Motion, Stationary, Heave, FunctionMotion
from .simulation import Simulation, FORCE_COLUMNS

__version__ = "0.4.0"
__all__ = ["Simulation", "Domain", "StretchedDomain", "Boundaries", "CHANNEL", "CAVITY", "SLIP_BOX", "Rectangle", "Square", "Motion", "Stationary", "Heave", "FunctionMotion",
           "FORCE_COLUMNS", "__version__"]
