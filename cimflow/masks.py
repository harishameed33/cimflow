"""Body masks, face weights and the masked pressure matrix for one body on a Domain.

Boundary conditions of the channel (fixed in this version):
  inlet  x = x0 : u = U_inf = 1, v = 0           -> no pressure flux (Neumann)
  outlet x = x1 : zero-gradient velocity           -> p = 0 just outside the outlet
  far field y = y0, y1 : u = 1, v = 0 (free stream) -> no pressure flux (Neumann)
"""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp


@dataclass
class BodyMasks:
    active: np.ndarray   # (NX, NY)   1 = fluid cell (pressure unknown), 0 = solid
    hx: np.ndarray       # (NX, NY)   1 = x-face open between two fluid cells (last column: outlet face)
    hy: np.ndarray       # (NX, NY-1) 1 = interior y-face open
    au: np.ndarray       # (NX, NY)   u <- au * u            (1 - fraction inside the body)
    av: np.ndarray       # (NX, NY-1) v <- av * v + bv * V_body
    bv: np.ndarray       # (NX, NY-1)


def body_masks(domain, body, compat=None, bcs=None, wall="soft") -> BodyMasks:
    """compat='phiflow' evaluates the geometry in float32 with PhiFlow 3.4's rounding, which reproduces the
    earlier PhiFlow-based scripts bit for bit. Default: float64 (exactly symmetric masks)."""
    dt = np.float32 if compat == "phiflow" else np.float64
    f = dt
    xc, yc = domain.x_centres(dt), domain.y_centres(dt)
    xf, yf = domain.x_faces(dt), domain.y_faces(dt)
    NX, NY = domain.shape
    if body is None:
        acc = np.ones((NX, NY)); hy = np.ones((NX, NY - 1)); hx = np.ones((NX, NY))
        m = BodyMasks(active=acc, hx=hx, hy=hy, au=np.ones((NX, NY), dt), av=np.ones((NX, NY - 1), dt),
                      bv=np.zeros((NX, NY - 1), dt))
        return _close_right(m, bcs)
    # solid cells: centre inside the body
    solid = body.inside(xc[:, None], yc[None, :])
    acc = (~solid).astype(np.float64)
    hx = np.minimum(acc, np.concatenate([acc[1:], np.ones((1, acc.shape[1]))], axis=0))   # outlet side open
    hy = np.minimum(acc[:, :-1], acc[:, 1:])
    # smooth face weights: radius = half diagonal of a face cell
    h = (f(domain.x1) - f(domain.x0)) / f(domain.nx) if dt == np.float32 else domain.h
    r = np.sqrt(f(h / 2) ** 2 * 2) if dt == np.float32 else np.sqrt(2.0) * h / 2
    if wall == "sharp":      # faces inside or on the body take the body velocity, all others are untouched
        fr_u = (body.sdf(xf[:, None], yc[None, :]) <= 1e-9 * h).astype(dt)
        fr_v = (body.sdf(xc[:, None], yf[None, :]) <= 1e-9 * h).astype(dt)
    else:                    # PhiFlow-style smooth weights
        fr_u = np.clip(f(1) - body.sdf(xf[:, None], yc[None, :]) / r, 0, 1)
        fr_v = np.clip(f(1) - body.sdf(xc[:, None], yf[None, :]) / r, 0, 1)
    return _close_right(BodyMasks(active=acc, hx=hx, hy=hy, au=(f(1) - fr_u), av=(f(1) - fr_v), bv=fr_v), bcs)


def _close_right(m, bcs):
    """A wall or slip boundary on the right: the last stored x-face is the wall (u = 0, no pressure flux)."""
    if bcs is not None and bcs.right != "outflow":
        m.au[-1] = 0; m.hx[-1] = 0
    return m


def pressure_matrix(domain, m: BodyMasks, pin=None) -> sp.csr_matrix:
    """Masked 5-point Laplacian (1/h^2 units) on fluid cells; identity rows on solid cells.
    Unknown index k = i * NY + j. pin: index of a cell whose row becomes p = 0 (closed domains)."""
    NX, NY = domain.shape
    a = 1.0 / domain.h ** 2
    k = np.arange(NX * NY).reshape(NX, NY)
    act = m.active > 0
    rows, cols, vals = [], [], []
    diag = np.zeros((NX, NY))


    # east / west neighbours
    w = m.hx[:-1] * act[:-1]
    sel = w > 0; rows.append(k[:-1][sel]); cols.append(k[1:][sel]); vals.append(a * w[sel]); diag[:-1] -= a * w
    w = m.hx[:-1] * act[1:]
    sel = w > 0; rows.append(k[1:][sel]); cols.append(k[:-1][sel]); vals.append(a * w[sel]); diag[1:] -= a * w
    diag[-1] -= a * m.hx[-1] * act[-1]               # outlet: p = 0 ghost
    # north / south neighbours
    w = m.hy * act[:, :-1]
    sel = w > 0; rows.append(k[:, :-1][sel]); cols.append(k[:, 1:][sel]); vals.append(a * w[sel]); diag[:, :-1] -= a * w
    w = m.hy * act[:, 1:]
    sel = w > 0; rows.append(k[:, 1:][sel]); cols.append(k[:, :-1][sel]); vals.append(a * w[sel]); diag[:, 1:] -= a * w
    diag[~act] = 1.0                                   # solid cells: p = rhs (rhs is 0 there)
    rows.append(k.ravel()); cols.append(k.ravel()); vals.append(diag.ravel())
    M = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(NX * NY,) * 2)
    M = M.tocsr()
    if pin is not None:
        M = M.tolil(); M.rows[pin] = [pin]; M.data[pin] = [1.0]; M = M.tocsr()
    return M


def mirror_pairs(m: BodyMasks, G: int, depth: int = 2):
    """Index pairs (solid face <- fluid face) for sharp no-slip walls, in ghost-extended array indices.
    u: mirrored across walls in y (tangential) and x (normal, about the wall face); v: across walls in x
    (tangential) and y (normal). Returns dict(u=(si, sj, fi, fj), v=(...))."""
    out = {}
    for comp, frac in (("u", 1 - m.au), ("v", 1 - m.av)):
        solid = frac > 0.5
        NXf, NYf = solid.shape
        S, T = [], []        # normal-direction pairs first, tangential (no-slip shear) pairs applied last
        # tangential direction (u: y, v: x): wall lies half-way between a solid and a fluid face
        # normal direction (u: x, v: y): the wall is a solid face itself; mirror about it
        for axis in (0, 1):
            tangential = (comp == "u" and axis == 1) or (comp == "v" and axis == 0)
            n = solid.shape[axis]
            for sgn in (1, -1):
                for idx in np.argwhere(solid):
                    i, j = idx
                    pos = (i, j)
                    nb = list(pos); nb[axis] -= sgn          # neighbour on the fluid side?
                    if not (0 <= nb[axis] < n) or solid[tuple(nb)]:
                        continue
                    # pos is a boundary solid face with fluid at -sgn side
                    if tangential:
                        for k in range(depth):           # solid layer k <- fluid layer k
                            s_ = list(pos); s_[axis] += sgn * k
                            f_ = list(pos); f_[axis] -= sgn * (k + 1)
                            if 0 <= s_[axis] < n and 0 <= f_[axis] < n and solid[tuple(s_)] and not solid[tuple(f_)]:
                                T.append((*s_, *f_))
                    else:                                # pos is the wall face; mirror deeper faces about it
                        for k in range(1, depth + 1):
                            s_ = list(pos); s_[axis] += sgn * k
                            f_ = list(pos); f_[axis] -= sgn * k
                            if 0 <= s_[axis] < n and 0 <= f_[axis] < n and solid[tuple(s_)] and not solid[tuple(f_)]:
                                S.append((*s_, *f_))
        S = np.array(list(dict.fromkeys(S)) + list(dict.fromkeys(T)), dtype=np.int64).reshape(-1, 4) + G
        out[comp] = (S[:, 0].copy(), S[:, 1].copy(), S[:, 2].copy(), S[:, 3].copy())
    return out
