"""Compiled (Numba) kernels of the CiMFlow time step: advection, diffusion, body BCs, divergence, gradient
and the tridiagonal sweeps of the fast Poisson solver. All loops run in parallel over x.

Extended arrays carry G ghost layers on each side; their ghost values hold the channel boundary conditions:
u ghosts = 1 (inlet and free-stream far field), v ghosts = 0; the ghosts past the outlet are refilled by
k_fill with zero-gradient values.
"""
import numpy as np
from numba import njit, prange

G = 2   # ghost layers


@njit(parallel=True, cache=True)
def k_fill(A, B, u, v, vshift):
    NX, NY = u.shape
    for i in prange(NX):
        for j in range(NY):
            A[G + i, G + j] = u[i, j]
        for j in range(NY - 1):
            B[G + i, G + j] = v[i, j] - vshift
    for g in range(G):                           # ghost rows past the outlet: zero gradient
        for j in range(NY):
            A[G + NX + g, G + j] = u[NX - 1, j]
        for j in range(NY - 1):
            B[G + NX + g, G + j] = v[NX - 1, j] - vshift

@njit(inline='always')
def interp(A, fx, fy):
    hiX = A.shape[0] - 1.000001; hiY = A.shape[1] - 1.000001
    fx = min(max(fx, 0.0), hiX); fy = min(max(fy, 0.0), hiY)
    i = int(fx); j = int(fy); a = fx - i; b = fy - j
    A00 = A[i, j]; A10 = A[i + 1, j]; A01 = A[i, j + 1]; A11 = A[i + 1, j + 1]
    return A00 + a * (A10 - A00) + b * (A01 - A00) + a * b * (A11 - A10 - A01 + A00)

@njit(parallel=True, cache=True)
def k_mc_forward(Au, Av, Cv, u, v, Vb, c, fu, fv):
    # c = dt/h. Semi-Lagrangian lookup of (u, v) with advecting velocity (u, v - Vb)
    NX, NY = u.shape
    for i in prange(NX):
        for j in range(NY):
            vu = 0.25 * (Cv[G + i, G - 1 + j] + Cv[G + i + 1, G - 1 + j] + Cv[G + i, G + j] + Cv[G + i + 1, G + j])
            fu[i, j] = interp(Au, i + G - c * u[i, j], j + G - c * vu)
        for j in range(NY - 1):
            uv = 0.25 * (Au[G - 1 + i, G + j] + Au[G + i, G + j] + Au[G - 1 + i, G + 1 + j] + Au[G + i, G + 1 + j])
            fv[i, j] = interp(Av, i + G - c * uv, j + G - c * (v[i, j] - Vb))

@njit(parallel=True, cache=True)
def k_mc_correct(Au, Cv, Fu, Fv, u, v, Vb, c, fu, fv, ou, ov):
    # backward lookup of the forward result, then MacCormack correction
    NX, NY = u.shape
    for i in prange(NX):
        for j in range(NY):
            vu = 0.25 * (Cv[G + i, G - 1 + j] + Cv[G + i + 1, G - 1 + j] + Cv[G + i, G + j] + Cv[G + i + 1, G + j])
            bu = interp(Fu, i + G + c * u[i, j], j + G + c * vu)
            ou[i, j] = fu[i, j] + 0.5 * (u[i, j] - bu)
        for j in range(NY - 1):
            uv = 0.25 * (Au[G - 1 + i, G + j] + Au[G + i, G + j] + Au[G - 1 + i, G + 1 + j] + Au[G + i, G + 1 + j])
            bv_ = interp(Fv, i + G + c * uv, j + G + c * (v[i, j] - Vb))
            ov[i, j] = fv[i, j] + 0.5 * (v[i, j] - bv_)

@njit(parallel=True, cache=True)
def k_diffuse(A, B, u, v, k, ou, ov):
    NX, NY = u.shape
    for i in prange(NX):
        for j in range(NY):
            if i == NX - 1:
                ou[i, j] = u[i, j]               # the zero-gradient outlet face is left undiffused
            else:
                ou[i, j] = u[i, j] + k * (A[G + i + 1, G + j] + A[G + i - 1, G + j] + A[G + i, G + j + 1] + A[G + i, G + j - 1] - 4 * u[i, j])
        for j in range(NY - 1):
            ov[i, j] = v[i, j] + k * (B[G + i + 1, G + j] + B[G + i - 1, G + j] + B[G + i, G + j + 1] + B[G + i, G + j - 1] - 4 * v[i, j])

@njit(parallel=True, cache=True)
def k_bc(u, v, au, av, bv, Vb):
    NX, NY = u.shape
    for i in prange(NX):
        for j in range(NY):
            u[i, j] *= au[i, j]
        for j in range(NY - 1):
            v[i, j] = v[i, j] * av[i, j] + Vb * bv[i, j]

@njit(parallel=True, cache=True)
def k_div(A, B, act, inv_h, d):
    NX, NY = d.shape
    for i in prange(NX):
        for j in range(NY):
            d[i, j] = ((A[G + i, G + j] - A[G - 1 + i, G + j]) + (B[G + i, G + j] - B[G + i, G - 1 + j])) * inv_h * act[i, j]

@njit(parallel=True, cache=True)
def k_grad(u, v, p, hx, hy, inv_h):
    NX, NY = u.shape
    for i in prange(NX):
        for j in range(NY):
            pr = p[i + 1, j] if i < NX - 1 else 0.0  # p = 0 beyond the outlet
            u[i, j] -= (pr - p[i, j]) * inv_h * hx[i, j]
        for j in range(NY - 1):
            v[i, j] -= (p[i, j + 1] - p[i, j]) * inv_h * hy[i, j]

@njit(parallel=True, cache=True)
def k_thomas(r, cp, inv, a):
    # for every y-mode k: tridiagonal solve along x, in place (blocks of modes per thread)
    NX, NY = r.shape
    nb = 64
    for kb in prange((NY + nb - 1) // nb):
        k0 = kb * nb; k1 = min(NY, k0 + nb)
        for k in range(k0, k1):
            r[0, k] = r[0, k] * inv[0, k]
        for i in range(1, NX):
            for k in range(k0, k1):
                r[i, k] = (r[i, k] - a * r[i - 1, k]) * inv[i, k]
        for i in range(NX - 2, -1, -1):
            for k in range(k0, k1):
                r[i, k] -= cp[i, k] * r[i + 1, k]


@njit(cache=True)
def k_ghosts(A, B, NX, NY, cl, cr, cb, ct, uin, ub, ut):
    """Set the ghost layers of u (A) and v (B) from the boundary codes (see grid.Boundaries.codes):
    left 0 inflow / 1 wall / 2 slip; right 0 outflow (done by k_fill) / 1 wall / 2 slip;
    bottom, top 0 free stream / 1 no-slip wall moving at ub, ut / 2 slip."""
    NXe, NYe = A.shape
    for j in range(NYe):
        if cl == 0:
            A[G - 1, j] = uin; A[G - 2, j] = uin; B[G - 1, j] = 0.0; B[G - 2, j] = 0.0
        else:
            s = -1.0 if cl == 1 else 1.0
            A[G - 1, j] = 0.0; A[G - 2, j] = -A[G, j]
            B[G - 1, j] = s * B[G, j]; B[G - 2, j] = s * B[G + 1, j]
        if cr != 0:
            s = -1.0 if cr == 1 else 1.0
            A[G + NX, j] = -A[G + NX - 2, j]; A[G + NX + 1, j] = -A[G + NX - 3, j]
            B[G + NX, j] = s * B[G + NX - 1, j]; B[G + NX + 1, j] = s * B[G + NX - 2, j]
    for i in range(NXe):
        if cb == 0:
            A[i, G - 1] = uin; A[i, G - 2] = uin; B[i, G - 1] = 0.0; B[i, G - 2] = 0.0
        else:
            if cb == 1:
                A[i, G - 1] = 2 * ub - A[i, G]; A[i, G - 2] = 2 * ub - A[i, G + 1]
            else:
                A[i, G - 1] = A[i, G]; A[i, G - 2] = A[i, G + 1]
            B[i, G - 1] = 0.0; B[i, G - 2] = -B[i, G]
        if ct == 0:
            A[i, G + NY] = uin; A[i, G + NY + 1] = uin
            B[i, G + NY - 1] = 0.0; B[i, G + NY] = 0.0; B[i, G + NY + 1] = 0.0
        else:
            if ct == 1:
                A[i, G + NY] = 2 * ut - A[i, G + NY - 1]; A[i, G + NY + 1] = 2 * ut - A[i, G + NY - 2]
            else:
                A[i, G + NY] = A[i, G + NY - 1]; A[i, G + NY + 1] = A[i, G + NY - 2]
            B[i, G + NY - 1] = 0.0; B[i, G + NY] = -B[i, G + NY - 2]; B[i, G + NY + 1] = -B[i, G + NY - 3]


@njit(inline='always')
def d1_upw3(fm2, fm1, f0, fp1, fp2, a, inv_h):
    """a * df/dx, third-order upwind-biased: 4th-order central + |a| h^3/12 * 4th difference."""
    return (a * (-fp2 + 8.0 * (fp1 - fm1) + fm2) + abs(a) * (fp2 - 4.0 * fp1 + 6.0 * f0 - 4.0 * fm1 + fm2)) * (inv_h / 12.0)


@njit(parallel=True, cache=True)
def k_rhs(A, B, C, u, v, nu, inv_h, ru, rv):
    """Method-of-lines right-hand side  -(w . grad) u + nu lap u  for both velocity components.
    A, B: ghost-filled u and v; C: ghost-filled advecting v (= v - V_body). Third-order upwind advection,
    second-order Laplacian."""
    NX, NY = u.shape
    ih2 = inv_h * inv_h
    for i in prange(NX):
        I = G + i
        for j in range(NY):
            J = G + j
            a = A[I, J]
            b = 0.25 * (C[I, J - 1] + C[I + 1, J - 1] + C[I, J] + C[I + 1, J])
            adv = d1_upw3(A[I - 2, J], A[I - 1, J], a, A[I + 1, J], A[I + 2, J], a, inv_h) + \
                  d1_upw3(A[I, J - 2], A[I, J - 1], a, A[I, J + 1], A[I, J + 2], b, inv_h)
            lap = (A[I + 1, J] + A[I - 1, J] + A[I, J + 1] + A[I, J - 1] - 4.0 * a) * ih2
            ru[i, j] = -adv + nu * lap
        for j in range(NY - 1):
            J = G + j
            c = B[I, J]
            a = 0.25 * (A[I - 1, J] + A[I, J] + A[I - 1, J + 1] + A[I, J + 1])
            b = C[I, J]
            adv = d1_upw3(B[I - 2, J], B[I - 1, J], c, B[I + 1, J], B[I + 2, J], a, inv_h) + \
                  d1_upw3(B[I, J - 2], B[I, J - 1], c, B[I, J + 1], B[I, J + 2], b, inv_h)
            lap = (B[I + 1, J] + B[I - 1, J] + B[I, J + 1] + B[I, J - 1] - 4.0 * c) * ih2
            rv[i, j] = -adv + nu * lap


@njit(parallel=True, cache=True)
def k_axpby(a, x, b, y, out):
    """out = a x + b y (2-D arrays)."""
    NX, NY = x.shape
    for i in prange(NX):
        for j in range(NY):
            out[i, j] = a * x[i, j] + b * y[i, j]


@njit(cache=True)
def k_mirror(A, si, sj, fi, fj, val):
    """Ghost values inside a body for a sharp no-slip wall: A[s] = 2 val - A[f] (indices in the extended array)."""
    for k in range(si.shape[0]):
        A[si[k], sj[k]] = 2.0 * val - A[fi[k], fj[k]]


# ---------------------------------------------------------------- stretched (non-uniform) grid kernels
@njit(parallel=True, cache=True)
def k_rhs_s(A, B, C, u, v, nu, uxi, uxp, uxm, uyi, uyp, uym, vxi, vxp, vxm, vyi, vyp, vym, ru, rv):
    """k_rhs on a stretched grid. Metric arrays are indexed by extended (ghost) index along one direction:
    *i = 1 / (dP/dindex) for the first derivative (third-order upwind in index space, mapped);
    *p, *m = coefficients of the 3-point second derivative  f'' = p (f+ - f0) - m (f0 - f-).
    ux: u along x (u positions), uy: u along y (centres), vx: v along x (centres), vy: v along y (v positions)."""
    NX, NY = u.shape
    for i in prange(NX):
        I = G + i
        for j in range(NY):
            J = G + j
            a = A[I, J]
            b = 0.25 * (C[I, J - 1] + C[I + 1, J - 1] + C[I, J] + C[I + 1, J])
            adv = d1_upw3(A[I - 2, J], A[I - 1, J], a, A[I + 1, J], A[I + 2, J], a, uxi[I]) + \
                  d1_upw3(A[I, J - 2], A[I, J - 1], a, A[I, J + 1], A[I, J + 2], b, uyi[J])
            lap = uxp[I] * (A[I + 1, J] - a) - uxm[I] * (a - A[I - 1, J]) + \
                  uyp[J] * (A[I, J + 1] - a) - uym[J] * (a - A[I, J - 1])
            ru[i, j] = -adv + nu * lap
        for j in range(NY - 1):
            J = G + j
            c = B[I, J]
            a = 0.25 * (A[I - 1, J] + A[I, J] + A[I - 1, J + 1] + A[I, J + 1])
            b = C[I, J]
            adv = d1_upw3(B[I - 2, J], B[I - 1, J], c, B[I + 1, J], B[I + 2, J], a, vxi[I]) + \
                  d1_upw3(B[I, J - 2], B[I, J - 1], c, B[I, J + 1], B[I, J + 2], b, vyi[J])
            lap = vxp[I] * (B[I + 1, J] - c) - vxm[I] * (c - B[I - 1, J]) + \
                  vyp[J] * (B[I, J + 1] - c) - vym[J] * (c - B[I, J - 1])
            rv[i, j] = -adv + nu * lap


@njit(parallel=True, cache=True)
def k_div_s(A, B, act, idx, idy, d):
    NX, NY = d.shape
    for i in prange(NX):
        for j in range(NY):
            d[i, j] = ((A[G + i, G + j] - A[G - 1 + i, G + j]) * idx[i] + (B[G + i, G + j] - B[G + i, G - 1 + j]) * idy[j]) * act[i, j]


@njit(parallel=True, cache=True)
def k_grad_s(u, v, p, hx, hy, idxc, idyc):
    NX, NY = u.shape
    for i in prange(NX):
        for j in range(NY):
            pr = p[i + 1, j] if i < NX - 1 else 0.0  # p = 0 beyond the outlet
            u[i, j] -= (pr - p[i, j]) * idxc[i] * hx[i, j]
        for j in range(NY - 1):
            v[i, j] -= (p[i, j + 1] - p[i, j]) * idyc[j] * hy[i, j]


@njit(parallel=True, cache=True)
def k_thomas_v(r, cp, inv, lo):
    """Tridiagonal solves along x for every y-mode, variable coefficients (lo[i] = sub-diagonal of row i)."""
    NX, NY = r.shape
    nb = 64
    for kb in prange((NY + nb - 1) // nb):
        k0 = kb * nb; k1 = min(NY, k0 + nb)
        for k in range(k0, k1):
            r[0, k] = r[0, k] * inv[0, k]
        for i in range(1, NX):
            for k in range(k0, k1):
                r[i, k] = (r[i, k] - lo[i] * r[i - 1, k]) * inv[i, k]
        for i in range(NX - 2, -1, -1):
            for k in range(k0, k1):
                r[i, k] -= cp[i, k] * r[i + 1, k]
