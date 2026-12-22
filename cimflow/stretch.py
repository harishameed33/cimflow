"""Operators for the stretched (non-uniform) grid: metric arrays, the pressure matrix and its fast solver.

Pressure equation on cell (i, j), multiplied by the cell area dx_i dy_j so that the matrix is symmetric:
    sum over open faces of  (face length / centre distance) * (p_nb - p)  =  div(u*) dx_i dy_j
Rectangle part L0 = Ax (x) Dy + Dx (x) Ay. It is solved with the generalised eigenvectors of (Ay, Dy) in y
(dense, Dy-orthonormal) and variable-coefficient tridiagonal solves in x; the body correction uses the same
capacitance (Woodbury) method as the uniform FastPoisson.
"""
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from .kernels import G, k_thomas_v

try:
    from threadpoolctl import ThreadpoolController
    _CTL = ThreadpoolController()
except ImportError:          # optional; without it set OPENBLAS_NUM_THREADS=1 / MKL_NUM_THREADS=1 for speed
    _CTL = None


def _extend(e, g=G):
    """Cell edges extended by g mirrored cells on each side."""
    w = np.diff(e)
    lo = e[0] - np.cumsum(w[:g])
    hi = e[-1] + np.cumsum(w[::-1][:g])
    return np.concatenate([lo[::-1], e, hi])


def _coef(P):
    """First-derivative and Laplacian coefficients for values at positions P (extended index)."""
    n = len(P)
    im, cp, cm = np.zeros(n), np.zeros(n), np.zeros(n)
    dpl, dmi = np.diff(P)[1:], np.diff(P)[:-1]
    im[1:-1] = 2.0 / (dpl + dmi)
    cp[1:-1] = 2.0 / ((dpl + dmi) * dpl)
    cm[1:-1] = 2.0 / ((dpl + dmi) * dmi)
    im[0], im[-1] = 1.0 / (P[1] - P[0]), 1.0 / (P[-1] - P[-2])
    return im, cp, cm


class Metrics:
    def __init__(self, domain):
        xe, ye = domain.x_edges(), domain.y_edges()
        self.dx, self.dy = np.diff(xe), np.diff(ye)
        xc, yc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:])
        # centre distances across the stored faces; the outlet ghost (p = 0) and walls use the mirrored cell
        self.dxc = np.append(np.diff(xc), self.dx[-1])
        self.dyc = np.diff(yc)
        Xe, Ye = _extend(xe), _extend(ye)
        # positions by extended index: u at x-edges Xe[I+1], centres (Xe[I]+Xe[I+1])/2, v at y-edges Ye[J+1]
        Xc, Yc = 0.5 * (Xe[:-1] + Xe[1:]), 0.5 * (Ye[:-1] + Ye[1:])
        self.ux = _coef(Xe[1:]); self.uy = _coef(Yc)
        self.vx = _coef(Xc); self.vy = _coef(Ye[1:])
        self.idx, self.idy = 1.0 / self.dx, 1.0 / self.dy
        self.idxc, self.idyc = 1.0 / self.dxc, 1.0 / self.dyc
        self.area = np.outer(self.dx, self.dy)

    def rhs_args(self):
        return (*self.ux, *self.uy, *self.vx, *self.vy)


def pressure_matrix_s(domain, met, m, pin=None):
    NX, NY = domain.shape
    k = np.arange(NX * NY).reshape(NX, NY)
    act = m.active > 0
    wx = met.dy[None, :] / met.dxc[:, None]          # (NX, NY): face i (between cells i and i+1)
    wy = met.dx[:, None] / met.dyc[None, :]          # (NX, NY-1)
    rows, cols, vals = [], [], []
    diag = np.zeros((NX, NY))
    w = m.hx[:-1] * act[:-1] * wx[:-1]
    sel = w > 0; rows.append(k[:-1][sel]); cols.append(k[1:][sel]); vals.append(w[sel]); diag[:-1] -= w
    w = m.hx[:-1] * act[1:] * wx[:-1]
    sel = w > 0; rows.append(k[1:][sel]); cols.append(k[:-1][sel]); vals.append(w[sel]); diag[1:] -= w
    diag[-1] -= m.hx[-1] * act[-1] * wx[-1]
    w = m.hy * act[:, :-1] * wy
    sel = w > 0; rows.append(k[:, :-1][sel]); cols.append(k[:, 1:][sel]); vals.append(w[sel]); diag[:, :-1] -= w
    w = m.hy * act[:, 1:] * wy
    sel = w > 0; rows.append(k[:, 1:][sel]); cols.append(k[:, :-1][sel]); vals.append(w[sel]); diag[:, 1:] -= w
    diag[~act] = 1.0
    rows.append(k.ravel()); cols.append(k.ravel()); vals.append(diag.ravel())
    M = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(NX * NY,) * 2).tocsr()
    if pin is not None:
        M = M.tolil(); M.rows[pin] = [pin]; M.data[pin] = [1.0]; M = M.tocsr()
    return M


class FastPoissonS:
    def __init__(self, M, domain, met, verbose=True):
        NX, NY = domain.shape
        self.NX, self.NY = NX, NY
        # x operator (Neumann at the inlet, p = 0 ghost at the outlet), y operator (Neumann both sides)
        ix = 1.0 / met.dxc
        lo = np.zeros(NX); up = np.zeros(NX); dg = np.zeros(NX)
        up[:-1] = ix[:-1]; lo[1:] = ix[:-1]
        dg[:-1] -= ix[:-1]; dg[1:] -= ix[:-1]; dg[-1] -= ix[-1]
        iy = 1.0 / met.dyc
        Ay = np.zeros((NY, NY))
        Ay[np.arange(NY - 1), np.arange(1, NY)] = iy; Ay[np.arange(1, NY), np.arange(NY - 1)] = iy
        Ay[np.arange(NY - 1), np.arange(NY - 1)] -= iy; Ay[np.arange(1, NY), np.arange(1, NY)] -= iy
        lam, Phi = sla.eigh(Ay, np.diag(met.dy))           # Phi^T Dy Phi = I
        self.Phi, self.PhiT = np.ascontiguousarray(Phi), np.ascontiguousarray(Phi.T)
        b = dg[:, None] + lam[None, :] * met.dx[:, None]
        cp = np.empty((NX, NY)); inv = np.empty((NX, NY))
        inv[0] = 1 / b[0]; cp[0] = up[0] * inv[0]
        for i in range(1, NX):
            inv[i] = 1 / (b[i] - lo[i] * cp[i - 1]); cp[i] = up[i] * inv[i]
        self.cp, self.inv, self.lo = cp, inv, lo
        Ax = sp.diags([lo[1:], dg, up[:-1]], [-1, 0, 1])
        Ayd = sp.csr_matrix(Ay)
        L0 = (sp.kron(Ax, sp.diags(met.dy)) + sp.kron(sp.diags(met.dx), Ayd)).tocsr()
        E = (M - L0).tocsr()
        E.data[np.abs(E.data) < 1e-9 * np.abs(L0.data).max()] = 0; E.eliminate_zeros()
        r_, c_ = E.nonzero()
        self.S = S = np.unique(np.concatenate([r_, c_]))
        self.Ess = E[S][:, S].toarray()
        nk = len(S)
        C = np.empty((nk, nk))
        blk = 64
        for m0 in range(0, nk, blk):                       # several unit right-hand sides per pass
            ids = S[m0:m0 + blk]
            Bm = np.zeros((len(ids), NX * NY)); Bm[np.arange(len(ids)), ids] = 1.0
            for q in range(len(ids)):
                C[:, m0 + q] = self.solve_rect(Bm[q])[S]
        self.K = sla.lu_factor(np.eye(nk) + C @ self.Ess)
        if verbose:
            print(f"stretched-grid Poisson solver ready: {nk} correction cells around the body", flush=True)

    def solve_rect(self, b):
        r = b.reshape(self.NX, self.NY) @ self.Phi
        r = np.ascontiguousarray(r)
        k_thomas_v(r, self.cp, self.inv, self.lo)
        return (r @ self.PhiT).ravel()

    def solve(self, b):
        # BLAS on one thread here: a multi-threaded BLAS keeps its threads spinning after each product and
        # starves the Numba kernels of the time step (8x slower on 4 cores)
        if _CTL is not None:
            with _CTL.limit(limits=1, user_api="blas"):
                return self._solve(b)
        return self._solve(b)

    def _solve(self, b):
        b = np.asarray(b, dtype=np.float64).ravel()
        c = sla.lu_solve(self.K, self.solve_rect(b)[self.S])
        r = b.copy(); r[self.S] -= self.Ess @ c
        return self.solve_rect(r)
