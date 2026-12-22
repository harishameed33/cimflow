"""Stationary square cylinder, 2-D laminar vortex shedding at Re 100, against Sohankar et al.
Domain as in Sohankar et al. (1999): inlet 8.5 D upstream, outlet 12.5 D downstream, H = 18 D (blockage 5.6 %),
free-slip top and bottom. A small initial disturbance in the wake starts the shedding."""
import numpy as np
from cimflow import Simulation, Domain, StretchedDomain, Square, Boundaries
from .references import SQUARE

BOX = Boundaries("inflow", "outflow", "slip", "slip")


def kick(x, y, comp):
    if comp == "u":
        return np.ones_like(x)
    return 0.3 * np.exp(-((x - 1.5) ** 2 + y ** 2))     # asymmetric start of the wake


def shedding_stats(t, cd, cl, t_from):
    m = t >= t_from
    t, cd, cl = t[m], cd[m], cl[m]
    c = cl - cl.mean()
    up = np.flatnonzero((c[:-1] < 0) & (c[1:] >= 0))
    tz = t[up] - c[up] * (t[up + 1] - t[up]) / (c[up + 1] - c[up])       # interpolated upward crossings
    if len(tz) < 3:
        return dict(St=np.nan, CD=cd.mean(), CL_rms=np.sqrt((c ** 2).mean()))
    period = (tz[-1] - tz[0]) / (len(tz) - 1)
    # average over whole periods only
    w = (t >= tz[0]) & (t <= tz[-1])
    return dict(St=1.0 / period, CD=float(cd[w].mean()), CL_rms=float(np.sqrt(((cl[w] - cl[w].mean()) ** 2).mean())))


# stretched grid: uniform core around the body and near wake, 4 % growth outside, cells at most 0.2 D
CORE, RATIO, H_MAX = (-1.5, 4.5, -1.5, 1.5), 1.04, 0.2


def domain(n_per_d, grid="uniform"):
    if grid == "stretched":
        return StretchedDomain(-8.5, 12.5, -9.0, 9.0, n_per_d, core=CORE, ratio=RATIO, h_max=H_MAX)
    return Domain(-8.5, 12.5, -9.0, 9.0, n_per_d)


def run(Re, n_per_d=20, dt=None, t_end=200.0, verbose=True, grid="uniform", scheme=None):
    dt = dt or 0.5 / n_per_d
    sim = Simulation(domain(n_per_d, grid), Square(), Re=Re, dt=dt, bcs=BOX, init=kick, verbose=False,
                     **({"scheme": scheme} if scheme else {}))
    sim.run(t_end=t_end, print_every=int(round(50 / dt)) if verbose else None)
    F = sim.forces
    return shedding_stats(F["t"], F["CD"], F["CL"], t_from=t_end / 2)


def main(res=(100,), cases=((20, 0.025), (20, 0.0125), (40, 0.0125)), t_end=200.0, verbose=False):
    out = {}
    for Re in res:
        St_ref, CD_ref, src = SQUARE[Re]
        for n, dt in cases:
            s = run(Re, n, dt, t_end, verbose)
            s.update(St_err=100 * (s["St"] / St_ref - 1), CD_err=100 * (s["CD"] / CD_ref - 1))
            out[(Re, n, dt)] = s
            print(f"Square Re {Re}, D/{n}, dt {dt}: St {s['St']:.4f} ({s['St_err']:+.1f} %), "
                  f"CD {s['CD']:.3f} ({s['CD_err']:+.1f} %), CL rms {s['CL_rms']:.3f}   ref St {St_ref}, CD {CD_ref}",
                  flush=True)
    return out


if __name__ == "__main__":
    main(verbose=True)
