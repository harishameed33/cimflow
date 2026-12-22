"""Case settings: defaults, presets, checks and building a CiMFlow Simulation from a settings dict."""
import copy
import json
import math

import numpy as np

DEFAULT = dict(
    name="case",
    # body (grid-aligned rectangle), in D
    body_width=1.0, body_height=1.0,
    # flow
    Re=200.0,
    # motion
    motion="heave",            # "heave" or "stationary"
    amplitude=0.1, frequency=0.063, phase=0.0,
    # domain in D, grid
    x0=-10.0, x1=25.0, y0=-10.0, y1=10.0, n_per_d=10,
    # time
    dt=0.05, t_end=100.0,
    # output
    snap_every=1.0, snap_start=50.0, monitor_every=5,
    # solver options
    solver="fft", precision="float64", threads=0,
    # analysis
    stats_start=50.0,
)

PRESETS = {
    "Heaving square, Re 200 (short domain, D/10)": dict(
        name="heave_Re200_D10", Re=200.0, motion="heave", amplitude=0.1, frequency=0.063,
        x0=-10.0, x1=25.0, y0=-10.0, y1=10.0, n_per_d=10, dt=0.05, t_end=317.5,
        snap_every=1.0, snap_start=127.0, stats_start=127.0),
    "Heaving square, Re 200 (full domain, D/20)": dict(
        name="heave_Re200_D20_full", Re=200.0, motion="heave", amplitude=0.1, frequency=0.063,
        x0=-20.0, x1=40.0, y0=-20.0, y1=20.0, n_per_d=20, dt=0.05, t_end=317.5,
        snap_every=1.0, snap_start=127.0, stats_start=127.0),
    "Stationary square, Re 100 (vortex shedding)": dict(
        name="square_Re100", Re=100.0, motion="stationary", amplitude=0.0,
        x0=-10.0, x1=25.0, y0=-10.0, y1=10.0, n_per_d=10, dt=0.05, t_end=150.0,
        snap_every=1.0, snap_start=100.0, stats_start=100.0),
    "Quick test: heaving square (a few seconds)": dict(
        name="quick_test", Re=200.0, motion="heave", amplitude=0.1, frequency=0.063,
        x0=-6.0, x1=16.0, y0=-6.0, y1=6.0, n_per_d=10, dt=0.05, t_end=60.0,
        snap_every=1.0, snap_start=20.0, stats_start=30.0),
}

# parameters a sweep can vary: key -> (label, type)
SWEEP_PARAMS = {
    "Re": ("Reynolds number Re", float),
    "amplitude": ("Heave amplitude A/D", float),
    "frequency": ("Heave frequency f* = fD/U", float),
    "n_per_d": ("Cells per D (grid study)", int),
    "dt": ("Time step dt*", float),
    "body_height": ("Body height H/D (aspect ratio)", float),
}


def merged(**over):
    c = copy.deepcopy(DEFAULT)
    c.update(over)
    return c


def grid_info(c):
    h = 1.0 / c["n_per_d"]
    nx = int(round((c["x1"] - c["x0"]) / h))
    ny = int(round((c["y1"] - c["y0"]) / h))
    n_steps = int(round(c["t_end"] / c["dt"]))
    vmax_body = abs(c["amplitude"]) * 2 * 3.141592653589793 * c["frequency"] if c["motion"] == "heave" else 0.0
    cfl = 1.5 * c["dt"] / h             # peak velocity near the body is about 1.5 U
    diff = (1.0 / c["Re"]) * c["dt"] / h ** 2
    return dict(h=h, nx=nx, ny=ny, cells=nx * ny, n_steps=n_steps, cfl=cfl, diffusion_number=diff,
                body_speed=vmax_body)


def check(c):
    """Return a list of (level, message); level is 'error' or 'warning'."""
    out = []
    g = grid_info(c)
    xl, xr = -c["body_width"] / 2, c["body_width"] / 2
    yl, yr = -c["body_height"] / 2, c["body_height"] / 2
    if c["x0"] >= xl - 2 or c["x1"] <= xr + 4 or c["y0"] >= yl - 2 or c["y1"] <= yr + 2:
        out.append(("error", "The domain must leave at least 2 D in front of, above and below the body, "
                             "and 4 D behind it."))
    for k, lab in (("body_width", "Body width"), ("body_height", "Body height")):
        n = c[k] * c["n_per_d"]
        if abs(n - round(n)) > 1e-9 or round(n) < 2:
            out.append(("error", f"{lab} must be a whole number of cells (>= 2). It is {n:g} cells now."))
    for k in ("x0", "x1", "y0", "y1"):
        n = c[k] * c["n_per_d"]
        if abs(n - round(n)) > 1e-9:
            out.append(("warning", f"Domain edge {k} = {c[k]:g} is not on a cell line; it will be rounded."))
    if g["cfl"] > 1.0:
        out.append(("warning", f"Estimated CFL is {g['cfl']:.2f}. Above about 1 the run may lose accuracy or "
                               "diverge; reduce dt."))
    if g["diffusion_number"] > 0.24:
        out.append(("error", f"Diffusion number nu*dt/h^2 = {g['diffusion_number']:.3f} is above 0.25 "
                             "(explicit diffusion limit). Reduce dt or the grid resolution."))
    if c["motion"] == "heave" and c["amplitude"] * c["n_per_d"] > 0 and c["amplitude"] > 0.5 * min(
            c["y1"] - yr, yl - c["y0"]):
        out.append(("warning", "The heave amplitude is large compared with the distance to the far field."))
    if g["cells"] > 3_000_000:
        out.append(("warning", f"{g['cells']/1e6:.1f} million cells: this will be slow and needs a lot of memory."))
    if c["snap_every"] < c["dt"]:
        out.append(("warning", "Snapshot interval is shorter than dt; every step will be saved."))
    if c["t_end"] <= c["dt"]:
        out.append(("error", "Run time must be longer than one time step."))
    return out


def build_simulation(c, verbose=False):
    from .env import ensure_cimflow
    ensure_cimflow()
    from cimflow import Simulation, Domain, Rectangle, Heave, Stationary
    x_kick = c["body_width"] / 2 + 1.0

    def kick(x, y, comp):       # a stationary body needs a small asymmetry, or the wake stays symmetric
        return np.ones_like(x) if comp == "u" else 0.3 * np.exp(-((x - x_kick) ** 2 + y ** 2))

    motion = (Heave(amplitude=c["amplitude"], frequency=c["frequency"], phase=c["phase"])
              if c["motion"] == "heave" else Stationary())
    return Simulation(Domain(c["x0"], c["x1"], c["y0"], c["y1"], int(c["n_per_d"])),
                      Rectangle(c["body_width"], c["body_height"]), Re=c["Re"], dt=c["dt"], motion=motion,
                      solver=c["solver"], precision=c["precision"], threads=int(c["threads"]), verbose=verbose,
                      init=kick if c["motion"] == "stationary" else None)


def save(c, path):
    with open(path, "w") as f:
        json.dump(c, f, indent=2)


def load(path):
    with open(path) as f:
        c = json.load(f)
    return merged(**c)


CHOICES = dict(motion=("heave", "stationary"), solver=("fft", "lu"), precision=("float64", "float32"),
               n_per_d=(4, 5, 8, 10, 16, 20, 25, 30, 40, 50, 64, 80))
# same bounds as the input boxes of the set-up page
BOUNDS = dict(body_width=(0.1, 10), body_height=(0.1, 10), Re=(1, 2000), amplitude=(0, 5), frequency=(0, 5),
              phase=(-6.3, 6.3), x0=(-200, -1), x1=(2, 400), y0=(-200, -1), y1=(1, 200), dt=(0.001, 1),
              t_end=(0.1, 1e5), snap_every=(0.01, 1e4), snap_start=(0, 1e5), stats_start=(0, 1e5),
              monitor_every=(1, 1000), threads=(0, 1024))


def from_upload(d):
    """Case settings from an uploaded case.json: known keys only, checked. Raises ValueError."""
    if not isinstance(d, dict):
        raise ValueError("this is not a case file")
    out = {}
    for key, default in DEFAULT.items():
        if key not in d:
            continue
        v = d[key]
        if key == "name":
            out[key] = str(v)[:80]
        elif key in CHOICES:
            if v not in CHOICES[key]:
                raise ValueError(f"{key} must be one of {', '.join(map(str, CHOICES[key]))}")
            out[key] = v
        else:
            lo, hi = BOUNDS[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
                raise ValueError(f"{key} must be a number from {lo:g} to {hi:g}")
            out[key] = type(default)(v)
    return merged(**out)
