"""Taylor-Green vortex: decaying exact Navier-Stokes solution, used to measure the order of accuracy.

On the unit box with free-slip walls:
    u =  sin(pi x) cos(pi y) exp(-2 pi^2 nu t),   v = -cos(pi x) sin(pi y) exp(-2 pi^2 nu t).
The walls are exact symmetry lines of the periodic vortex array, so no boundary error is introduced.
"""
import numpy as np
from cimflow import Simulation, Domain, SLIP_BOX


def exact(x, y, t, nu, comp):
    f = np.exp(-2 * np.pi ** 2 * nu * t)
    if comp == "u":
        return np.sin(np.pi * x) * np.cos(np.pi * y) * f
    return -np.cos(np.pi * x) * np.sin(np.pi * y) * f


def run(n, dt, nu=0.01, t_end=1.0, precision="float64", with_pressure=False, scheme=None):
    """Relative L2 velocity error at t_end (and the relative rms pressure error if with_pressure).
    Exact pressure: p = (cos 2 pi x + cos 2 pi y) / 4 exp(-4 pi^2 nu t)."""
    d = Domain(0, 1, 0, 1, n_per_d=n)
    sim = Simulation(d, body=None, Re=1 / nu, dt=dt, bcs=SLIP_BOX, precision=precision, verbose=False,
                     init=lambda x, y, c: exact(x, y, 0.0, nu, c), scheme=scheme)
    sim.run(n_steps=int(round(t_end / dt)))
    xf, yc, xc, yf = d.x_faces(), d.y_centres(), d.x_centres(), d.y_faces()
    eu = sim.u - exact(xf[:, None], yc[None, :], sim.t, nu, "u")
    ev = sim.v - exact(xc[:, None], yf[None, :], sim.t, nu, "v")
    amp = np.exp(-2 * np.pi ** 2 * nu * sim.t)
    l2 = np.sqrt((np.sum(eu[:-1] ** 2) + np.sum(ev ** 2)) / (eu[:-1].size + ev.size)) / amp
    if not with_pressure:
        return l2
    P = sim.p / dt
    Pe = (np.cos(2 * np.pi * xc[:, None]) + np.cos(2 * np.pi * d.y_centres()[None, :])) / 4 * amp ** 2
    ep = (P - P.mean()) - (Pe - Pe.mean())
    return l2, float(np.sqrt((ep ** 2).mean()) / (0.25 * amp ** 2))


def order(ns, errs):
    return [np.log(errs[k] / errs[k + 1]) / np.log(ns[k + 1] / ns[k]) for k in range(len(ns) - 1)]


def main(quick=False, nu=0.01):
    ns = [16, 32, 64] if quick else [16, 32, 64, 128]
    out = {}
    # (a) space and time together, dt proportional to h (CFL 0.25, and inside the diffusion limit)
    e_h = [run(n, min(0.25 / n, 0.2 / (n * n * nu)), nu) for n in ns]   # velocity only
    out["grid"] = dict(n=ns, err=e_h, order=order(ns, e_h))
    # (b) time only: fine grid, dt halved
    nf = 64 if quick else 128
    dts = [0.4 / nf * 2 ** -k for k in range(3)]
    dts = [dt for dt in dts if nu * dt * nf * nf <= 0.24]
    e_t = [run(nf, dt, nu) for dt in dts]
    out["time"] = dict(n=nf, dt=dts, err=e_t)
    print("Taylor-Green, nu = %g, t = 1:" % nu)
    for n, e in zip(ns, e_h):
        print(f"  N = {n:4d}  relative L2 error {e:.3e}")
    print("  observed order (grid + dt ~ h):", ", ".join(f"{p:.2f}" for p in out["grid"]["order"]))
    for dt, e in zip(dts, e_t):
        print(f"  N = {nf}, dt = {dt:.5f}  error {e:.3e}")
    return out


if __name__ == "__main__":
    import sys
    main(quick="--quick" in sys.argv)
