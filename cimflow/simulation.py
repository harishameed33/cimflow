"""CiMFlow simulation: 2-D incompressible flow past a (moving) body on a uniform staggered grid.

Method (non-dimensional: body size D = 1, free stream U = 1, nu = 1/Re)
  * Body-fixed grid. A prescribed transverse motion y_b(t) enters through the body velocity V_b on the body
    faces and through the advecting velocity (u, v - V_b). Stored velocities are lab-frame values.
  * Each step: MacCormack semi-Lagrangian advection -> explicit diffusion -> pressure projection.
  * Projection: body BCs on the faces, divergence on fluid cells, exact pressure solve (poisson.py),
    gradient correction on open faces.
  * Forces on the body: pressure (extrapolated to the faces) + wall shear. CD = 2 Fx, CL = 2 Fy.
"""
import json
import os
import time

import numpy as np

from . import kernels as K
from .bodies import Rectangle, Square, Stationary
from .grid import Domain, StretchedDomain, Boundaries, CHANNEL
from .masks import body_masks, pressure_matrix
from .poisson import make_solver

G = K.G
FORCE_COLUMNS = ("t", "Y", "Vb", "CD", "CL", "CD_pressure", "CL_pressure")


class Simulation:
    """Example
        sim = Simulation(Domain(-20, 40, -20, 20, n_per_d=20), Square(), Re=200, dt=0.05,
                         motion=Heave(amplitude=0.1, frequency=0.063))
        sim.run(t_end=50)
        sim.forces["CD"]           # force history (numpy arrays)
        f = sim.fields()           # u, v, p, vorticity at cell centres
    """

    def __init__(self, domain=None, body="square", Re=200.0, dt=0.05, motion=None, solver="fft",
                 precision="float64", compat=None, threads=0, verbose=True, bcs=None, init=None, scheme=None,
                 wall=None):
        """body: a Rectangle / Square, or None for no body. bcs: grid.Boundaries (default: open channel).
        init: None (uniform u_in if the left side is an inflow, else fluid at rest) or a function
        init(x, y, component) -> velocity, evaluated at the u-faces (component 'u') and v-faces ('v')."""
        self.domain = domain or Domain()
        self.body = Square() if isinstance(body, str) and body == "square" else body
        if self.body is not None and not isinstance(self.body, Rectangle):
            raise NotImplementedError("this version supports grid-aligned rectangles / squares")
        self.bcs = bcs or CHANNEL
        self.init = init
        # time scheme: "rk3" = SSP-RK3 method of lines, third-order upwind advection, projection at every stage
        # (second-order or better in time); "maccormack" = the original single-step MacCormack scheme (first order
        # in time, reproduces the PhiFlow-based scripts; forced by compat="phiflow")
        self.scheme = "maccormack" if compat == "phiflow" else (scheme or "rk3")
        if self.scheme not in ("rk3", "maccormack"):
            raise ValueError("scheme must be 'rk3' or 'maccormack'")
        # body wall: "sharp" = faces inside/on the body take the body velocity and mirrored ghost values give
        # no-slip exactly at the body surface (rk3 default); "soft" = PhiFlow-style smoothed face weights
        self.wall = "soft" if (compat == "phiflow" or self.scheme == "maccormack") else (wall or "sharp")
        if self.wall == "sharp" and self.scheme != "rk3":
            raise ValueError("wall='sharp' needs scheme='rk3'")
        self.stretched = not getattr(self.domain, "uniform", True)
        if self.stretched and self.scheme != "rk3":
            raise ValueError("a StretchedDomain needs scheme='rk3'")
        self.Re, self.nu, self.dt = float(Re), 1.0 / float(Re), float(dt)
        self.motion = motion or Stationary()
        self.solver_name, self.precision, self.compat, self.verbose = solver, precision, compat, verbose
        if threads:
            import numba
            numba.set_num_threads(threads)
        t0 = time.time()
        d = self.domain
        NX, NY, h = d.nx, d.ny, d.h
        self.FT = FT = np.float32 if precision == "float32" else np.float64
        m = body_masks(d, self.body, compat=compat, bcs=self.bcs, wall=self.wall)
        self._mirror = None
        if self.wall == "sharp" and self.body is not None:
            from .masks import mirror_pairs
            self._mirror = mirror_pairs(m, G)
        self.masks = m
        self.au, self.av, self.bv = m.au.astype(FT), m.av.astype(FT), m.bv.astype(FT)
        self.hx, self.hy, self.act = m.hx.astype(FT), m.hy.astype(FT), m.active.astype(FT)
        self._pin = int(np.flatnonzero(m.active.ravel() > 0)[0]) if self.bcs.closed else None
        if self.stretched:
            from .stretch import Metrics, pressure_matrix_s, FastPoissonS
            from .poisson import SparseLU
            self._met = met = Metrics(d)
            self._check_core()
            M = pressure_matrix_s(d, met, m, pin=self._pin)
            self.psolver = FastPoissonS(M, d, met, verbose) if solver == "fft" else SparseLU(M)
            self._area = met.area.ravel()
        else:
            self._met = None
            self.psolver = make_solver(solver, pressure_matrix(d, m, pin=self._pin), NX, NY, h, verbose)
        self._codes = self.bcs.codes()
        # work arrays with ghost layers (ghost values = channel BCs, see kernels.py)
        ext = (NX + 2 * G, NY + 2 * G)
        self._Au, self._Fu = np.ones(ext, FT), np.ones(ext, FT)
        self._Av, self._Cv, self._Fv = np.zeros(ext, FT), np.zeros(ext, FT), np.zeros(ext, FT)
        self._fu, self._fv, self._d = np.empty((NX, NY), FT), np.empty((NX, NY - 1), FT), np.empty((NX, NY), FT)
        self._ru, self._rv = np.empty((NX, NY), FT), np.empty((NX, NY - 1), FT)
        k_diff = self.nu * self.dt / h ** 2
        if self.scheme == "maccormack" and k_diff > 0.25:
            import warnings
            warnings.warn(f"explicit diffusion is unstable: nu*dt/h^2 = {k_diff:.3f} > 0.25; "
                          f"use dt <= {0.25 * h * h / self.nu:.3g}")
        self._force_sets()
        self.substeps = 1
        self.reset()
        if verbose:
            import numba
            print(f"CiMFlow ready in {time.time() - t0:.1f} s: grid {NX}x{NY} (h = D/{d.n_per_d}{' in the core, stretched' if self.stretched else ''}), Re = {Re:g}, "
                  f"dt = {dt:g}, {self.scheme}, solver {self.solver_name}, {precision}, {numba.get_num_threads()} threads",
                  flush=True)

    # ------------------------------------------------------------------ state
    def reset(self, t=0.0):
        """Uniform flow, projected. Clears the force history."""
        NX, NY = self.domain.shape
        self.t, self.n, self._t_origin = float(t), 0, float(t)
        d = self.domain
        if self.init is not None:
            xf, yc, xc, yf = d.x_faces(), d.y_centres(), d.x_centres(), d.y_faces()
            u0 = np.asarray(self.init(xf[:, None] + 0 * yc[None, :], yc[None, :] + 0 * xf[:, None], "u"), self.FT)
            v0 = np.asarray(self.init(xc[:, None] + 0 * yf[None, :], yf[None, :] + 0 * xc[:, None], "v"), self.FT)
        elif self.bcs.left == "inflow":
            u0, v0 = np.full((NX, NY), self.bcs.u_in, self.FT), np.zeros((NX, NY - 1), self.FT)
        else:
            u0, v0 = np.zeros((NX, NY), self.FT), np.zeros((NX, NY - 1), self.FT)
        self.u, self.v, self.p = self._project(u0, v0, self.motion.v(self.t))
        self._rows = []

    def get_state(self):
        """Copy of the flow state (for warm starts, restarts or coupling to other codes)."""
        return dict(t=self.t, n=self.n, u=self.u.copy(), v=self.v.copy(), p=self.p.copy())

    def set_state(self, state, keep_history=False):
        self.t, self.n = float(state["t"]), int(state.get("n", 0))
        self._t_origin = self.t - self.n * self.dt
        self.u = np.asarray(state["u"], self.FT).copy()
        self.v = np.asarray(state["v"], self.FT).copy()
        self.p = np.asarray(state.get("p", np.zeros(self.domain.shape)), self.FT).copy()
        if not keep_history:
            self._rows = []

    def config(self):
        d = self.domain
        b = self.body
        return dict(domain=d.to_dict(),
                    body=None if b is None else dict(width=b.width, height=b.height, cx=b.cx, cy=b.cy),
                    bcs=dict(vars(self.bcs)),
                    Re=self.Re, dt=self.dt, solver=self.solver_name, precision=self.precision, compat=self.compat,
                    scheme=self.scheme, wall=self.wall)

    def save(self, path):
        """Restart file (.npz): state, force history and configuration (the motion is not stored)."""
        np.savez(path, u=self.u, v=self.v, p=self.p, t=self.t, n=self.n, forces=np.array(self._rows),
                 config=json.dumps(self.config()))

    @classmethod
    def load(cls, path, motion=None, **overrides):
        z = np.load(path, allow_pickle=False)
        cfg = json.loads(str(z["config"]))
        cfg.update(overrides)
        b = cfg.pop("body")
        bcs = Boundaries(**cfg.pop("bcs")) if "bcs" in cfg else None
        dd = cfg.pop("domain")
        sim = cls(domain=StretchedDomain(**dd) if "core" in dd else Domain(**dd), body=None if b is None else Rectangle(**b), motion=motion,
                  bcs=bcs, **cfg)
        sim.set_state(dict(t=float(z["t"]), n=int(z["n"]), u=z["u"], v=z["v"], p=z["p"]))
        sim._rows = [tuple(r) for r in z["forces"]]
        return sim

    # ------------------------------------------------------------------ stepping
    def step(self, n=1):
        """Advance n time steps. Returns the last force row (dict)."""
        for _ in range(n):
            if self.scheme == "rk3":
                # automatic sub-stepping keeps RK3 inside its stability limits; outputs stay at the nominal dt
                h = self.domain.h
                c = (float(np.abs(self.u).max()) + float(np.abs(self.v).max()) + abs(self.motion.v(self.t))) * self.dt / h
                m = max(1, int(np.ceil(c / self.cfl_max - 1e-12)),
                        int(np.ceil(self.nu * self.dt / h ** 2 / 0.3 - 1e-12)))
                self.substeps = m
                for k in range(m):
                    self._step_rk3(self.dt / m, last=(k == m - 1))
            else:
                vb_old = self.motion.v(self.t)
                u, v = self._advect(self.u, self.v, vb_old)
                u, v = self._diffuse(u, v)
                self.n += 1
                self.t = self._t_origin + self.n * self.dt       # no round-off drift
                self.u, self.v, self.p = self._project(u, v, self.motion.v(self.t))
            vb = self.motion.v(self.t)
            cd, cl, cdp, clp = self._forces(vb)
            self._rows.append((self.t, self.motion.y(self.t), vb, cd, cl, cdp, clp))
        return dict(zip(FORCE_COLUMNS, self._rows[-1]))

    def run(self, t_end=None, n_steps=None, callback=None, every=1, print_every=None):
        """Run to time t_end (or for n_steps). callback(sim) is called every `every` steps; return True from it
        to stop early (e.g. when the forces have converged)."""
        if n_steps is None:
            n_steps = int(round((t_end - self.t) / self.dt))
        t0, n0 = time.time(), self.n
        for k in range(1, n_steps + 1):
            row = self.step()
            if (self.body is not None and not np.isfinite(row["CD"])) or (k % 100 == 0 and not np.isfinite(self.u).all()):
                raise FloatingPointError(f"diverged at t = {self.t:g} (try a smaller dt)")
            if callback is not None and k % every == 0 and callback(self):
                break
            if print_every and (k % print_every == 0 or k == n_steps):
                el = time.time() - t0
                print(f"step {self.n}  t* = {self.t:8.3f}  CD = {row['CD']:7.3f}  CL = {row['CL']:7.3f}  "
                      f"{el / k:.4f} s/step, ETA {el / k * (n_steps - k) / 60:.1f} min", flush=True)
        return self

    @property
    def forces(self):
        """Force history as a dict of numpy arrays (t, Y, Vb, CD, CL, CD_pressure, CL_pressure)."""
        a = np.array(self._rows).reshape(-1, len(FORCE_COLUMNS))
        return {c: a[:, i] for i, c in enumerate(FORCE_COLUMNS)}

    def cfl(self):
        return max(float(np.abs(self.u).max()), float(np.abs(self.v).max()) + abs(self.motion.v(self.t))) * self.dt / self.domain.h

    # ------------------------------------------------------------------ output
    def fields(self):
        """u, v, p, vorticity at cell centres as [y, x] float32 arrays (NaN inside the body), plus x, y.
        Lengths in D (body-fixed, body centre at its nominal position), velocities in U, p in rho U^2."""
        d = self.domain
        NX, NY, h = d.nx, d.ny, d.h
        u_left = self.bcs.u_in if self.bcs.left == "inflow" else 0.0
        uf = np.concatenate([np.full((NY, 1), u_left), self.u.T], axis=1)                  # left boundary face
        vf = np.concatenate([np.zeros((1, NX)), self.v.T, np.zeros((1, NX))], axis=0)      # far field v = 0
        u = (0.5 * (uf[:, :-1] + uf[:, 1:])).astype(np.float32)
        v = (0.5 * (vf[:-1, :] + vf[1:, :])).astype(np.float32)
        p = (self.p.T / self.dt).astype(np.float32)
        if self.stretched:
            om = (np.gradient(v, d.x_centres(), axis=1) - np.gradient(u, d.y_centres(), axis=0)).astype(np.float32)
        else:
            om = (np.gradient(v, h, axis=1) - np.gradient(u, h, axis=0)).astype(np.float32)
        solid = self.masks.active.T == 0
        for a in (u, v, p, om):
            a[solid] = np.nan
        return dict(x=d.x_centres(), y=d.y_centres(), u=u, v=v, p=p, vorticity=om, solid=solid, t=self.t)

    # ------------------------------------------------------------------ internals
    def _advect(self, u, v, vb):
        c = self.dt / self.domain.h
        self._fill(self._Au, self._Av, u, v, 0.0)
        self._fill(self._Au, self._Cv, u, v, vb)
        K.k_mc_forward(self._Au, self._Av, self._Cv, u, v, vb, c, self._fu, self._fv)
        self._fill(self._Fu, self._Fv, self._fu, self._fv, 0.0)
        ou, ov = np.empty_like(u), np.empty_like(v)
        K.k_mc_correct(self._Au, self._Cv, self._Fu, self._Fv, u, v, vb, c, self._fu, self._fv, ou, ov)
        return ou, ov

    def _rhs(self, u, v, vb):
        self._fill(self._Au, self._Av, u, v, 0.0)
        self._fill(self._Au, self._Cv, u, v, vb)
        if self._mirror is not None:
            mu, mv_ = self._mirror["u"], self._mirror["v"]
            K.k_mirror(self._Au, *mu, 0.0)
            K.k_mirror(self._Av, *mv_, vb)
            K.k_mirror(self._Cv, *mv_, 0.0)
        ru, rv = np.empty_like(u), np.empty_like(v)
        if self._met is not None:
            K.k_rhs_s(self._Au, self._Av, self._Cv, u, v, self.nu, *self._met.rhs_args(), ru, rv)
        else:
            K.k_rhs(self._Au, self._Av, self._Cv, u, v, self.nu, 1.0 / self.domain.h, ru, rv)
        return ru, rv

    cfl_max = 0.9          # RK3 + third-order upwind: sum of directional Courant numbers per sub-step

    def _step_rk3(self, dt=None, last=True):
        """SSP-RK3 (Shu-Osher) with the body BCs and a projection at every stage.
        Stage pressures: phi_k = c_k dt P_k (c = 1, 1/4, 2/3); P_1 ~ P(t), P_3 ~ P(t + dt/2), so
        P(t + dt) ~ 2 P_3 - P_1 is used for the forces (stored as p = dt * P like the original scheme)."""
        dt = dt or self.dt
        t, mv = self.t, self.motion.v
        un, vn = self.u, self.v
        ru, rv = self._rhs(un, vn, mv(t))
        u1, v1, p1 = self._project(un + dt * ru, vn + dt * rv, mv(t + dt))
        ru, rv = self._rhs(u1, v1, mv(t + dt))
        u2, v2, _ = self._project(0.75 * un + 0.25 * (u1 + dt * ru), 0.75 * vn + 0.25 * (v1 + dt * rv), mv(t + 0.5 * dt))
        ru, rv = self._rhs(u2, v2, mv(t + 0.5 * dt))
        if last:
            self.n += 1
            self.t = self._t_origin + self.n * self.dt
        else:
            self.t = t + dt
        u3, v3, p3 = self._project(un / 3 + (2.0 / 3) * (u2 + dt * ru), vn / 3 + (2.0 / 3) * (v2 + dt * rv), mv(self.t))
        self.u, self.v = u3, v3
        # stored as p = dt_nominal * P so that forces and fields use p / dt as before
        P = (2 * (1.5 * p3.astype(np.float64)) - p1.astype(np.float64)) / dt
        self.p = (P * self.dt).astype(self.FT)

    def _fill(self, A, B, u, v, vshift):
        K.k_fill(A, B, u, v, vshift)
        cl, cr, cb, ct = self._codes
        b = self.bcs
        K.k_ghosts(A, B, u.shape[0], u.shape[1], cl, cr, cb, ct, b.u_in, b.bottom_speed, b.top_speed)

    def _diffuse(self, u, v):
        self._fill(self._Au, self._Av, u, v, 0.0)
        ou, ov = np.empty_like(u), np.empty_like(v)
        K.k_diffuse(self._Au, self._Av, u, v, self.nu * self.dt / self.domain.h ** 2, ou, ov)
        return ou, ov

    def _project(self, u, v, vb):
        NX, NY = self.domain.shape
        inv_h = 1.0 / self.domain.h
        u = u.copy(); v = v.copy()
        K.k_bc(u, v, self.au, self.av, self.bv, vb)
        self._fill(self._Au, self._Av, u, v, 0.0)
        if self._met is not None:
            K.k_div_s(self._Au, self._Av, self.act, self._met.idx, self._met.idy, self._d)
            rhs = self._d.ravel().astype(np.float64) * self._area
        else:
            K.k_div(self._Au, self._Av, self.act, inv_h, self._d)
            rhs = self._d.ravel().astype(np.float64)
        if self._pin is not None:
            rhs[self._pin] = 0.0
        p = self.psolver.solve(rhs).reshape(NX, NY)
        if self.compat == "phiflow":
            p = p.astype(np.float32)          # the PhiFlow scripts kept the pressure in float32
        p = p.astype(self.FT)
        if self._met is not None:
            K.k_grad_s(u, v, p, self.hx, self.hy, self._met.idxc, self._met.idyc)
        else:
            K.k_grad(u, v, p, self.hx, self.hy, inv_h)
        return u, v, p

    def _fill_div(self, out):
        """Divergence of the current velocity on fluid cells (diagnostic)."""
        self._fill(self._Au, self._Av, self.u, self.v, 0.0)
        if self._met is not None:
            K.k_div_s(self._Au, self._Av, self.act, self._met.idx, self._met.idy, out)
        else:
            K.k_div(self._Au, self._Av, self.act, 1.0 / self.domain.h, out)
        return out

    def _force_sets(self):
        if self.body is None:
            return
        d, h = self.domain, self.domain.h
        xl, xr, yl, yr = self.body.bounds
        xe, ye = d.x_edges(), d.y_edges()
        ci = lambda x: int(np.searchsorted(xe, x) - 1)          # cell containing x
        cj = lambda y: int(np.searchsorted(ye, y) - 1)
        fi = lambda x: int(np.argmin(np.abs(xe - x)))           # edge index nearest x
        fj = lambda y: int(np.argmin(np.abs(ye - y)))
        self.i_in = np.arange(ci(xl + h / 2), ci(xr - h / 2) + 1)     # cells inside the body (x)
        self.j_in = np.arange(cj(yl + h / 2), cj(yr - h / 2) + 1)
        self.iF, self.iB = self.i_in[0] - 1, self.i_in[-1] + 1        # first fluid cell in front / behind
        self.jBo, self.jTo = self.j_in[0] - 1, self.j_in[-1] + 1      # below / above
        self.fx = np.arange(fi(xl) - 1, fi(xr))                       # faces along the sides
        self.fy = np.arange(fj(yl) - 1, fj(yr))
        self.wf = np.full(len(self.fx), h); self.wf[0] = self.wf[-1] = h / 2           # corner faces: half weight
        self.wg = np.full(len(self.fy), h); self.wg[0] = self.wg[-1] = h / 2

    def _check_core(self):
        """The body (with 3 cells to spare) must sit in the uniform core of a stretched grid."""
        if self.body is None:
            return
        d, h = self.domain, self.domain.h
        xl, xr, yl, yr = self.body.bounds
        for e, lo, hi in ((d.x_edges(), xl, xr), (d.y_edges(), yl, yr)):
            w = np.diff(e)
            near = (e[:-1] > lo - 3.5 * h) & (e[1:] < hi + 3.5 * h)
            if near.sum() == 0 or np.abs(w[near] - h).max() > 1e-9:
                raise ValueError("the body must lie inside the uniform core of the StretchedDomain, with 3 cells to spare")
            for b in (lo, hi):
                if np.abs(e - b).min() > 1e-9:
                    raise ValueError("body sides must lie on cell edges (choose n_per_d so that the body size is a whole number of cells)")

    def _forces(self, vb):
        if self.body is None:
            return np.nan, np.nan, np.nan, np.nan
        h, nu = self.domain.h, self.nu
        p = self.p.astype(np.float64) / self.dt; u = self.u.astype(np.float64); v = self.v.astype(np.float64)
        i_in, j_in, iF, iB, jBo, jTo = self.i_in, self.j_in, self.iF, self.iB, self.jBo, self.jTo
        pf = 1.5 * p[iF, j_in] - 0.5 * p[iF - 1, j_in]
        pb = 1.5 * p[iB, j_in] - 0.5 * p[iB + 1, j_in]
        pbo = 1.5 * p[i_in, jBo] - 0.5 * p[i_in, jBo - 1]
        pto = 1.5 * p[i_in, jTo] - 0.5 * p[i_in, jTo + 1]
        fx_p = h * (pf.sum() - pb.sum())
        fy_p = h * (pbo.sum() - pto.sum())
        dw = h / 2
        fy_v = nu * (np.sum(self.wg * (-(vb - v[iF, self.fy]) / dw)) + np.sum(self.wg * ((v[iB, self.fy] - vb) / dw)))
        fx_v = nu * (np.sum(self.wf * (u[self.fx, jTo] / dw)) + np.sum(self.wf * (u[self.fx, jBo] / dw)))
        return 2 * (fx_p + fx_v), 2 * (fy_p + fy_v), 2 * fx_p, 2 * fy_p
