"""Uniform staggered (MAC) grid for a rectangular channel domain.

Layout (same as the earlier PhiFlow-based scripts, so outputs are interchangeable):
  pressure p[i, j]  at cell centres  x = x0 + h(i + 1/2),  y = y0 + h(j + 1/2),   shape (NX, NY)
  u[i, j]           on x-faces       x = x0 + h(i + 1),    y = y0 + h(j + 1/2),   shape (NX, NY)
                    (the inlet face x = x0 is not stored: u = U_inf there; u[NX-1] is the outlet face)
  v[i, j]           on interior y-faces  x = x0 + h(i + 1/2), y = y0 + h(j + 1),  shape (NX, NY-1)
                    (the far-field faces y = y0, y1 are not stored: v = 0 there)
Lengths are in body sizes D, velocities in the free-stream speed U.
"""
from dataclasses import dataclass
from functools import cached_property
import numpy as np


@dataclass(frozen=True)
class Domain:
    x0: float = -20.0
    x1: float = 40.0
    y0: float = -20.0
    y1: float = 20.0
    n_per_d: int = 20          # cells per body size D

    @property
    def h(self) -> float:
        return 1.0 / self.n_per_d

    @property
    def nx(self) -> int:
        return int(round((self.x1 - self.x0) / self.h))

    @property
    def ny(self) -> int:
        return int(round((self.y1 - self.y0) / self.h))

    @property
    def shape(self):
        return self.nx, self.ny

    # ---- coordinates (float64 unless dtype given) ----
    def x_centres(self, dtype=np.float64):
        return _lin(self.x0, self.x1, self.nx, 0.0, dtype)

    def y_centres(self, dtype=np.float64):
        return _lin(self.y0, self.y1, self.ny, 0.0, dtype)

    def x_faces(self, dtype=np.float64):
        """x positions of the stored x-faces (x0 + h, ..., x1)."""
        return _lin(self.x0, self.x1, self.nx, 0.5, dtype)

    def y_faces(self, dtype=np.float64):
        """y positions of the stored interior y-faces (y0 + h, ..., y1 - h)."""
        if dtype == np.float32:      # PhiFlow rounding: NY-1 face cells on [y0 + h/2, y1 - h/2]
            f = np.float32
            dy = (f(self.y1) - f(self.y0)) / f(self.ny)
            lo, hi, n = f(self.y0) + dy * f(0.5), f(self.y1) - dy * f(0.5), self.ny - 1
            return lo + np.linspace(0.5 / n, 1 - 0.5 / n, n).astype(f) * (hi - lo)
        return _lin(self.y0, self.y1, self.ny, 0.5, dtype)[:-1]

    # ---- generic grid interface (shared with StretchedDomain) ----
    uniform = True

    def x_edges(self):
        return self.x0 + self.h * np.arange(self.nx + 1)

    def y_edges(self):
        return self.y0 + self.h * np.arange(self.ny + 1)

    def to_dict(self):
        return dict(x0=self.x0, x1=self.x1, y0=self.y0, y1=self.y1, n_per_d=self.n_per_d)


@dataclass(frozen=True)
class StretchedDomain:
    """Non-uniform (stretched) staggered grid: uniform cells of size h = 1/n_per_d inside the core box
    (body and near wake), cells growing by `ratio` per cell outside it, capped at h_max. Same storage layout and
    interface as Domain, so bodies, masks and outputs work unchanged. The body must lie inside the core with at
    least 3 cells to spare. Needs scheme='rk3'.

        StretchedDomain(-8.5, 12.5, -9, 9, n_per_d=40, core=(-1.5, 3.0, -1.5, 1.5), ratio=1.04, h_max=0.25)
    """
    x0: float = -20.0
    x1: float = 40.0
    y0: float = -20.0
    y1: float = 20.0
    n_per_d: int = 40
    core: tuple = (-1.5, 3.0, -1.5, 1.5)
    ratio: float = 1.04
    h_max: float = 0.25

    uniform = False

    def __post_init__(self):
        object.__setattr__(self, "core", tuple(float(c) for c in self.core))
        if not (1.0 <= self.ratio <= 1.2):
            raise ValueError("ratio must be between 1 and 1.2 (smooth stretching)")
        xa, xb, ya, yb = self.core
        if not (self.x0 < xa < xb < self.x1 and self.y0 < ya < yb < self.y1):
            raise ValueError("the core box must lie inside the domain")

    @property
    def h(self) -> float:          # core (smallest) cell size
        return 1.0 / self.n_per_d

    @cached_property
    def _xe(self):
        return _stretched_edges(self.x0, self.x1, self.core[0], self.core[1], self.h, self.ratio, self.h_max)

    @cached_property
    def _ye(self):
        return _stretched_edges(self.y0, self.y1, self.core[2], self.core[3], self.h, self.ratio, self.h_max)

    def x_edges(self):
        return self._xe.copy()

    def y_edges(self):
        return self._ye.copy()

    @property
    def nx(self) -> int:
        return len(self._xe) - 1

    @property
    def ny(self) -> int:
        return len(self._ye) - 1

    @property
    def shape(self):
        return self.nx, self.ny

    def x_centres(self, dtype=np.float64):
        e = self.x_edges(); return (0.5 * (e[:-1] + e[1:])).astype(dtype)

    def y_centres(self, dtype=np.float64):
        e = self.y_edges(); return (0.5 * (e[:-1] + e[1:])).astype(dtype)

    def x_faces(self, dtype=np.float64):
        return self.x_edges()[1:].astype(dtype)

    def y_faces(self, dtype=np.float64):
        return self.y_edges()[1:-1].astype(dtype)

    def to_dict(self):
        return dict(x0=self.x0, x1=self.x1, y0=self.y0, y1=self.y1, n_per_d=self.n_per_d, core=list(self.core),
                    ratio=self.ratio, h_max=self.h_max)

    def describe(self):
        dx, dy = np.diff(self.x_edges()), np.diff(self.y_edges())
        return (f"stretched grid {self.nx}x{self.ny}: core h = D/{self.n_per_d} on x {self.core[0]:g}..{self.core[1]:g}, "
                f"y {self.core[2]:g}..{self.core[3]:g}; ratio {self.ratio:g}; largest cells {dx.max():.3f} x {dy.max():.3f}")


def _outer_widths(L, h, r, hmax):
    """Cell widths growing from h (h r, h r^2, ... capped at hmax) that fill exactly the length L."""
    if L <= 0:
        return np.zeros(0)
    w, tot = [], 0.0
    k = 1
    while tot < L:
        w.append(min(h * r ** k, max(hmax, h))); tot += w[-1]; k += 1
    w = np.array(w)
    if len(w) > 1 and tot - L > 0.5 * w[-1]:      # closer fit with one cell fewer
        w = w[:-1]
    return w * (L / w.sum())


def _stretched_edges(a, b, ca, cb, h, r, hmax):
    ca = round(ca / h) * h; cb = round(cb / h) * h     # core edges on the uniform lattice (body edges stay on it)
    nc = int(round((cb - ca) / h))
    core = ca + h * np.arange(nc + 1)
    left = _outer_widths(ca - a, h, r, hmax)
    right = _outer_widths(b - cb, h, r, hmax)
    lo = ca - np.cumsum(left)[::-1]
    hi = cb + np.cumsum(right)
    e = np.concatenate([lo, core, hi])
    e[0], e[-1] = a, b
    return e


def _lin(a, b, n, shift, dtype):
    """Cell centres of n cells on [a, b], shifted by `shift` cells.
    In float32 this follows PhiFlow 3.4's rounding exactly (used by compat='phiflow')."""
    if dtype == np.float32:
        f = np.float32
        a, b = f(a), f(b)
        dx = (b - a) / f(n)
        lo, hi = a + dx * f(shift), b + dx * f(shift)
        loc = np.linspace(0.5 / n, 1 - 0.5 / n, n).astype(f)
        return lo + loc * (hi - lo)
    h = (b - a) / n
    return a + h * (np.arange(n) + 0.5 + shift)


_CODES = {"left": ("inflow", "wall", "slip"), "right": ("outflow", "wall", "slip"),
          "bottom": ("freestream", "wall", "slip"), "top": ("freestream", "wall", "slip")}


@dataclass(frozen=True)
class Boundaries:
    """Boundary conditions on the four sides of the domain.

    left   : "inflow" (u = u_in, v = 0) | "wall" (no-slip) | "slip" (free-slip)
    right  : "outflow" (zero gradient, p = 0) | "wall" | "slip"
    bottom, top : "freestream" (u = u_in, v = 0) | "wall" | "slip"
    bottom_speed, top_speed : tangential speed of a no-slip bottom/top wall (top_speed = 1: lid-driven cavity)
    The default is the open channel used for bluff-body flows.
    """
    left: str = "inflow"
    right: str = "outflow"
    bottom: str = "freestream"
    top: str = "freestream"
    u_in: float = 1.0
    bottom_speed: float = 0.0
    top_speed: float = 0.0

    def __post_init__(self):
        for side, ok in _CODES.items():
            if getattr(self, side) not in ok:
                raise ValueError(f"{side} boundary must be one of {ok}, got {getattr(self, side)!r}")

    @property
    def closed(self) -> bool:
        """True when no side fixes the pressure level (no outflow): the pressure is pinned in one cell."""
        return self.right != "outflow"

    def codes(self):
        return tuple(_CODES[s].index(getattr(self, s)) for s in ("left", "right", "bottom", "top"))


CHANNEL = Boundaries()
CAVITY = Boundaries("wall", "wall", "wall", "wall", top_speed=1.0)
SLIP_BOX = Boundaries("slip", "slip", "slip", "slip")
