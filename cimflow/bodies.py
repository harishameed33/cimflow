"""Immersed bodies and prescribed body motions.

A body is described by a signed distance function (negative inside). On the grid it enters in two ways:
  * solid cells: cell centre inside (or on) the body  -> no pressure unknown, faces around it closed;
  * face weights: a smooth volume-fraction estimate  frac = clip(1 - sdf / r, 0, 1)  with r the half
    diagonal of a face cell; the face velocity is blended  u <- (1 - frac) u + frac * u_body.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Rectangle:
    """Axis-aligned rectangle (a square cylinder by default), centred at (cx, cy) in D units."""
    width: float = 1.0
    height: float = 1.0
    cx: float = 0.0
    cy: float = 0.0

    @property
    def bounds(self):
        return (self.cx - self.width / 2, self.cx + self.width / 2,
                self.cy - self.height / 2, self.cy + self.height / 2)

    def sdf(self, x, y):
        """Signed L-infinity distance to the rectangle sides (negative inside)."""
        t = x.dtype.type if hasattr(x, "dtype") else float
        return np.maximum(np.abs(x - t(self.cx)) - t(self.width / 2), np.abs(y - t(self.cy)) - t(self.height / 2))

    def inside(self, x, y):
        t = x.dtype.type if hasattr(x, "dtype") else float
        return (np.abs(x - t(self.cx)) <= t(self.width / 2)) & (np.abs(y - t(self.cy)) <= t(self.height / 2))


def Square(size: float = 1.0, cx: float = 0.0, cy: float = 0.0) -> Rectangle:
    return Rectangle(size, size, cx, cy)


class Motion:
    """Prescribed transverse (y) body motion. Subclass, or use FunctionMotion, for other motions."""
    def y(self, t):        # displacement in D
        return 0.0

    def v(self, t):        # velocity in U
        return 0.0


class Stationary(Motion):
    pass


@dataclass
class Heave(Motion):
    """y(t) = A sin(2 pi f t + phase); A in D, f non-dimensional (f D / U)."""
    amplitude: float = 0.1
    frequency: float = 0.063
    phase: float = 0.0

    def y(self, t):
        return self.amplitude * np.sin(2 * np.pi * self.frequency * t + self.phase)

    def v(self, t):
        return self.amplitude * 2 * np.pi * self.frequency * np.cos(2 * np.pi * self.frequency * t + self.phase)


class FunctionMotion(Motion):
    """Any motion from two callables y(t) and v(t) (t, y, v non-dimensional)."""
    def __init__(self, y, v):
        self._y, self._v = y, v

    def y(self, t):
        return self._y(t)

    def v(self, t):
        return self._v(t)
