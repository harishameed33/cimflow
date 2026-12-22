"""Lid-driven cavity (unit square, lid speed 1 at y = 1, no-slip walls) against Ghia, Ghia & Shin (1982).
Runs to a steady state and compares the centreline profiles u(0.5, y) and v(x, 0.5)."""
import numpy as np
from cimflow import Simulation, Domain, CAVITY
from .references import GHIA_Y, GHIA_U, GHIA_X, GHIA_V, GHIA_V_SKIP


def run(Re, n=128, t_max=None, tol=1e-5, verbose=True):
    nu = 1.0 / Re
    h = 1.0 / n
    dt = min(0.5 * h, 0.28 * h * h / nu)                # CFL 0.5 (lid), inside the explicit-diffusion limit
    t_max = t_max or {100: 30.0, 400: 50.0, 1000: 80.0}.get(Re, 80.0)
    sim = Simulation(Domain(0, 1, 0, 1, n_per_d=n), body=None, Re=Re, dt=dt, bcs=CAVITY, verbose=False)
    chunk = max(1, int(round(1.0 / dt)))               # check convergence every time unit
    while sim.t < t_max - 1e-9:
        u0 = sim.u.copy()
        sim.step(chunk)
        change = float(np.abs(sim.u - u0).max())       # change over one time unit
        if verbose:
            print(f"  Re {Re}, N {n}: t = {sim.t:6.1f}, max change per time unit {change:.2e}", flush=True)
        if change < tol:
            break
    return sim, change


def profiles(sim):
    d = sim.domain
    n = d.nx
    i_mid = n // 2 - 1                                 # x-face at x = 0.5 (n even)
    yc = d.y_centres()
    yy = np.concatenate([[0.0], yc, [1.0]])
    uu = np.concatenate([[0.0], sim.u[i_mid], [1.0]])
    vf = np.concatenate([np.zeros((n, 1)), sim.v, np.zeros((n, 1))], axis=1)   # walls v = 0
    yf = np.concatenate([[0.0], d.y_faces(), [1.0]])
    xc = d.x_centres()
    # v(x, 0.5): y = 0.5 is the face index n/2 in yf
    j = int(np.argmin(np.abs(yf - 0.5)))
    xx = np.concatenate([[0.0], xc, [1.0]])
    vv = np.concatenate([[0.0], vf[:, j], [0.0]])
    return yy, uu, xx, vv


def compare(sim, Re):
    yy, uu, xx, vv = profiles(sim)
    gu = np.interp(GHIA_Y[::-1], yy, uu)[::-1]
    gv = np.interp(GHIA_X[::-1], xx, vv)[::-1]
    eu = np.abs(gu - np.array(GHIA_U[Re]))[1:-1]
    keep = [k for k in range(1, len(GHIA_X) - 1) if k not in GHIA_V_SKIP.get(Re, [])]
    ev = np.abs(gv - np.array(GHIA_V[Re]))[keep]
    return dict(u_max=float(eu.max()), u_rms=float(np.sqrt((eu ** 2).mean())),
                v_max=float(ev.max()), v_rms=float(np.sqrt((ev ** 2).mean())), u=gu, v=gv)


def main(res=(100, 400, 1000), n=128, verbose=True):
    out = {}
    for Re in res:
        sim, change = run(Re, n, verbose=verbose)
        c = compare(sim, Re)
        c.update(t=sim.t, change=change, n=n, profiles=profiles(sim))
        out[Re] = c
        print(f"Cavity Re {Re}, {n}x{n}: max |u - Ghia| {c['u_max']:.4f} (rms {c['u_rms']:.4f}), "
              f"max |v - Ghia| {c['v_max']:.4f} (rms {c['v_rms']:.4f}), t = {sim.t:.0f}", flush=True)
    return out


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    main(n=n)
