"""A tour of the CiMFlow Python API: run, read forces/fields, warm-start new cases, stop early, restart."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from cimflow import Simulation, Domain, Square, Heave, FunctionMotion

dom = Domain(-10, 25, -10, 10, n_per_d=10)          # short domain, D/10: seconds per case

# 1) one case
sim = Simulation(dom, Square(), Re=200, dt=0.05, motion=Heave(amplitude=0.1, frequency=0.063))
sim.run(t_end=60, print_every=400)
F = sim.forces
print("mean CD (t* > 30):", F["CD"][F["t"] > 30].mean())

# 2) warm start a neighbouring case from the developed flow (skips the start-up transient)
state = sim.get_state()
sim2 = Simulation(dom, Square(), Re=180, dt=0.05, motion=Heave(amplitude=0.15, frequency=0.063), verbose=False)
sim2.set_state(state)
sim2.run(t_end=state["t"] + 20)

# 3) stop early when a condition is met (here: 3 lift sign changes)
def enough(s):
    cl = s.forces["CL"]
    return np.count_nonzero(np.diff(np.sign(cl[-400:])) != 0) >= 3
sim2.run(t_end=sim2.t + 100, callback=enough, every=10)

# 4) any prescribed motion, e.g. two-frequency heave
two_f = FunctionMotion(lambda t: 0.1 * np.sin(0.4 * t) + 0.05 * np.sin(1.2 * t),
                       lambda t: 0.04 * np.cos(0.4 * t) + 0.06 * np.cos(1.2 * t))
sim3 = Simulation(dom, Square(), Re=200, dt=0.05, motion=two_f, verbose=False)
sim3.step(100)

# 5) fields and restart files
f = sim.fields()                                    # u, v, p, vorticity at cell centres [y, x]
sim.save("restart.npz")
sim_again = Simulation.load("restart.npz", motion=Heave(0.1, 0.063), verbose=False)
print("restart t* =", sim_again.t, " field shape", f["vorticity"].shape)
