"""Pressure solvers for the masked Laplacian M (see masks.pressure_matrix).

FastPoisson (default): exact direct solve. M = L0 + E, where L0 is the plain rectangle Laplacian
(Neumann at inlet and far field, p = 0 ghost at the outlet) and E is a small correction on the cells in and
around the body. L0 is solved with a DCT in y plus tridiagonal (Thomas) solves in x, O(N log N); the
correction with a precomputed capacitance matrix (Woodbury identity). Two rectangle solves per step.
Agrees with a sparse LU solve to ~1e-12.

SparseLU: scipy SuperLU factorisation of M (reference / fallback).
"""
import numpy as np
import scipy.fft as sfft
import scipy.linalg as sla
import scipy.sparse as sp

from .kernels import k_thomas


class FastPoisson:
    def __init__(self, M, NX, NY, h, verbose=True):
        self.NX, self.NY = NX, NY
        a = 1.0 / h ** 2
        self.a = a
        mu = -4 * np.sin(np.pi * np.arange(NY) / (2 * NY)) ** 2        # DCT-II eigenvalues (Neumann-Neumann)
        Td = np.full(NX, -2.0); Td[0] = -1.0                           # x: Neumann at inlet, p = 0 ghost at outlet
        b = (Td[:, None] + mu[None, :]) * a
        cp = np.empty((NX, NY)); inv = np.empty((NX, NY))
        inv[0] = 1 / b[0]; cp[0] = a * inv[0]
        for i in range(1, NX):
            inv[i] = 1 / (b[i] - a * cp[i - 1]); cp[i] = a * inv[i]
        self.cp, self.inv = cp, inv
        ex = sp.diags([np.ones(NX - 1), Td, np.ones(NX - 1)], [-1, 0, 1])
        Ty = np.full(NY, -2.0); Ty[0] = Ty[-1] = -1.0
        ey = sp.diags([np.ones(NY - 1), Ty, np.ones(NY - 1)], [-1, 0, 1])
        L0 = ((sp.kron(ex, sp.identity(NY)) + sp.kron(sp.identity(NX), ey)) * a).tocsr()
        E = (M - L0).tocsr(); E.data[np.abs(E.data) < 1e-9 * a] = 0; E.eliminate_zeros()
        r_, c_ = E.nonzero()
        self.S = S = np.unique(np.concatenate([r_, c_]))
        self.Ess = E[S][:, S].toarray()
        k = len(S); C = np.empty((k, k)); e = np.zeros(NX * NY)
        for m, s in enumerate(S):
            e[s] = 1.0; C[:, m] = self.solve_rect(e)[S]; e[s] = 0.0
        self.K = sla.lu_factor(np.eye(k) + C @ self.Ess)
        if verbose:
            print(f"fast Poisson solver ready: {k} correction cells around the body", flush=True)

    def solve_rect(self, b):
        r = sfft.dct(b.reshape(self.NX, self.NY), type=2, axis=1, norm='ortho', workers=-1)
        k_thomas(r, self.cp, self.inv, self.a)
        return sfft.idct(r, type=2, axis=1, norm='ortho', workers=-1).ravel()

    def solve(self, b):
        b = np.asarray(b, dtype=np.float64).ravel()
        c = sla.lu_solve(self.K, self.solve_rect(b)[self.S])
        r = b.copy(); r[self.S] -= self.Ess @ c
        return self.solve_rect(r)


class SparseLU:
    def __init__(self, M, *args, **kwargs):
        import scipy.sparse.linalg as spla
        self.lu = spla.splu(M.tocsc(), permc_spec='MMD_AT_PLUS_A')   # symmetric pattern: low fill-in

    def solve(self, b):
        return self.lu.solve(np.asarray(b, dtype=np.float64).ravel())


def make_solver(name, M, NX, NY, h, verbose=True):
    if name == "fft":
        return FastPoisson(M, NX, NY, h, verbose)
    if name == "lu":
        return SparseLU(M)
    raise ValueError(f"unknown pressure solver {name!r} (use 'fft' or 'lu')")
