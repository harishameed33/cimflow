"""CiMFlow benchmark library: ready-made validation cases, each checked against published reference data.

    from cimflow import benchmarks as bm
    for b in bm.list_benchmarks():
        print(b.id, "-", b.title)
    r = bm.run("cavity_re100", quick=True, progress=lambda f, msg: print(f"{100*f:.0f}% {msg}"))
    print(r.passed, r.summary)
    r.to_dict()        # JSON-ready (for CiMFlow Studio or a report)

Each Result has: passed, summary, metrics (numbers), table (rows of dicts), curves (data to plot against the
reference), settings and runtime. "quick" uses coarse grids (seconds to a few minutes); the full settings are
the ones the pass/fail criteria were set for.
"""
import time
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional

import numpy as np

from . import taylor_green as _tg, cavity as _cav, square_cylinder as _sq
from .references import GHIA_Y, GHIA_U, GHIA_X, GHIA_V, SQUARE, SQUARE_REFS

GHIA_REF = "Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, 387, https://doi.org/10.1016/0021-9991(82)90058-4"
SOH98 = ("Sohankar, Norberg & Davidson (1998), Int. J. Numer. Meth. Fluids 26, 39, "
         "https://doi.org/10.1002/(SICI)1097-0363(19980115)26:1%3C39::AID-FLD623%3E3.0.CO;2-P")
SOH99 = "Sohankar, Norberg & Davidson (1999), Phys. Fluids 11, 288, https://doi.org/10.1063/1.869879"


@dataclass
class Result:
    id: str
    passed: bool
    summary: str
    metrics: Dict[str, float] = field(default_factory=dict)
    table: List[dict] = field(default_factory=list)
    curves: Dict[str, dict] = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    runtime_s: float = 0.0

    def to_dict(self):
        def clean(o):
            if isinstance(o, dict):
                return {str(k): clean(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [clean(v) for v in o]
            if isinstance(o, np.ndarray):
                return clean(o.tolist())
            if isinstance(o, (np.floating, float)):
                return None if not np.isfinite(o) else float(o)
            if isinstance(o, (np.integer, np.bool_)):
                return o.item()
            return o
        return clean(asdict(self))


@dataclass
class Benchmark:
    id: str
    title: str
    category: str
    description: str
    reference: str
    criterion: str
    quick_time: str
    full_time: str
    _run: Callable = field(repr=False, default=None)

    def run(self, quick=False, progress=None, **options) -> Result:
        t0 = time.time()
        prog = progress or (lambda f, m: None)
        r = self._run(quick=quick, progress=prog, **options)
        r.runtime_s = time.time() - t0
        prog(1.0, "done")
        return r


# ---------------------------------------------------------------- Taylor-Green
def _run_tg(quick, progress, nu=0.01, grids=None, scheme=None):
    ns = list(grids or ([16, 32, 64] if quick else [16, 32, 64, 128]))
    errs, perrs = [], []
    for k, n in enumerate(ns):
        progress(k / len(ns), f"N = {n}")
        e, ep = _tg.run(n, min(0.25 / n, 0.2 / (n * n * nu)), nu, with_pressure=True, scheme=scheme)
        errs.append(e); perrs.append(ep)
    p, pp = _tg.order(ns, errs), _tg.order(ns, perrs)
    ok = min(p) >= 0.9
    return Result("taylor_green", ok,
                  f"velocity error {errs[-1]:.2e} at N = {ns[-1]} (order {', '.join(f'{q:.2f}' for q in p)}); "
                  f"pressure error {perrs[-1]:.2e} (order {', '.join(f'{q:.2f}' for q in pp)}); dt ~ h",
                  metrics=dict(order_min=min(p), error_finest=errs[-1], p_order_min=min(pp), p_error_finest=perrs[-1]),
                  table=[dict(N=n, dt=min(0.25 / n, 0.2 / (n * n * nu)), rel_L2_error=e, p_rel_error=q)
                         for n, e, q in zip(ns, errs, perrs)],
                  curves=dict(convergence=dict(x=ns, y=errs, ref_x=ns, ref_y=perrs, xlabel="cells per side N",
                                               ylabel="relative L2 error (line: velocity, circles: pressure)",
                                               log=True)),
                  settings=dict(nu=nu, t_end=1.0, grids=ns))


# ---------------------------------------------------------------- cavity
def _make_cavity(Re):
    def _run(quick, progress, n=None, tol=1e-5, scheme=None):
        n = n or 128                                   # the criterion is set for 128 x 128 (quick = same)
        t_max = {100: 30.0, 400: 50.0, 1000: 80.0}[Re]
        nu, h = 1.0 / Re, 1.0 / n
        dt = min(0.5 * h, 0.28 * h * h / nu)
        from cimflow import Simulation, Domain, CAVITY
        sim = Simulation(Domain(0, 1, 0, 1, n_per_d=n), body=None, Re=Re, dt=dt, bcs=CAVITY, verbose=False,
                         scheme=scheme)
        chunk = max(1, int(round(1.0 / dt)))
        change = np.inf
        while sim.t < t_max - 1e-9:
            u0 = sim.u.copy()
            sim.step(chunk)
            change = float(np.abs(sim.u - u0).max())
            progress(min(0.99, sim.t / t_max), f"t = {sim.t:.0f}, change {change:.1e}")
            if change < tol:
                break
        c = _cav.compare(sim, Re)
        ok = c["u_max"] <= 0.03 and c["v_max"] <= 0.03
        yy, uu, xx, vv = _cav.profiles(sim)
        return Result(f"cavity_re{Re}", ok,
                      f"max |u - Ghia| {c['u_max']:.4f}, max |v - Ghia| {c['v_max']:.4f} (criterion 0.03), "
                      f"{n}x{n} grid, steady at t = {sim.t:.0f}",
                      metrics=dict(u_max_err=c["u_max"], u_rms_err=c["u_rms"], v_max_err=c["v_max"],
                                   v_rms_err=c["v_rms"], t_steady=sim.t, residual=change),
                      table=[dict(y=y, u_cimflow=a, u_ghia=b) for y, a, b in zip(GHIA_Y, c["u"], GHIA_U[Re])],
                      curves=dict(u_centreline=dict(x=uu, y=yy, ref_x=GHIA_U[Re], ref_y=GHIA_Y,
                                                    xlabel="u(0.5, y)", ylabel="y"),
                                  v_centreline=dict(x=xx, y=vv, ref_x=GHIA_X, ref_y=GHIA_V[Re],
                                                    xlabel="x", ylabel="v(x, 0.5)")),
                      settings=dict(Re=Re, n=n, dt=dt))
    return _run


# ---------------------------------------------------------------- square cylinder
# (cells per D in the uniform core, dt) on the stretched grid
SQUARE_CASES_QUICK = [(10, 0.04), (20, 0.02)]
SQUARE_CASES_FULL = [(20, 0.02), (40, 0.01)]

def _make_square(Re):
    def _run(quick, progress, cases=None, t_end=None, scheme=None, grid="stretched"):
        if cases is None:
            if grid == "stretched":
                cases = SQUARE_CASES_QUICK if quick else SQUARE_CASES_FULL
            else:
                cases = [(10, 0.04), (20, 0.02)] if quick else [(20, 0.02), (30, 0.02 * 2 / 3)]
        cases = list(cases)
        t_end = t_end or (150.0 if quick else 200.0)
        St_ref, CD_ref, src = SQUARE[Re]
        from cimflow import Simulation, Square
        rows, hist = [], {}
        for k, (n, dt) in enumerate(cases):
            sim = Simulation(_sq.domain(n, grid), Square(), Re=Re, dt=dt, bcs=_sq.BOX, init=_sq.kick,
                             verbose=False, scheme=scheme)
            n_steps = int(round(t_end / dt))
            every = max(1, n_steps // 50)
            sim.run(n_steps=n_steps, every=every,
                    callback=lambda s: progress((k + s.t / t_end) / len(cases), f"D/{n}, dt {dt}: t* = {s.t:.0f}"))
            F = sim.forces
            s = _sq.shedding_stats(F["t"], F["CD"], F["CL"], t_from=t_end / 2)
            rows.append(dict(grid=f"D/{n}", dt=round(dt, 5), St=s["St"], St_err_pct=100 * (s["St"] / St_ref - 1),
                             CD=s["CD"], CD_err_pct=100 * (s["CD"] / CD_ref - 1), CL_rms=s["CL_rms"]))
            m = F["t"] >= t_end - 40
            hist[f"CL D/{n} dt {dt}"] = dict(x=F["t"][m][::4], y=F["CL"][m][::4], xlabel="t*", ylabel="CL")
        f = rows[-1]
        refs = SQUARE_REFS[Re]
        st_lo, st_hi = min(r[0] for r in refs), max(r[0] for r in refs)
        cd_lo, cd_hi = min(r[1] for r in refs), max(r[1] for r in refs)

        def dev(x, lo, hi):          # % outside the reference range (0 inside it; NaN = no shedding found)
            if not np.isfinite(x):
                return np.nan
            return 100 * (x / lo - 1) if x < lo else (100 * (x / hi - 1) if x > hi else 0.0)
        f["St_dev_range_pct"], f["CD_dev_range_pct"] = dev(f["St"], st_lo, st_hi), dev(f["CD"], cd_lo, cd_hi)
        ok = bool(abs(f["St_dev_range_pct"]) <= 5 and abs(f["CD_dev_range_pct"]) <= 5)   # False on NaN
        src = "; ".join(f"{r[2]}: St {r[0]}, CD {r[1]}" for r in refs)
        return Result(f"square_re{Re}", ok,
                      f"St {f['St']:.4f} ({f['St_err_pct']:+.1f} %), CD {f['CD']:.3f} ({f['CD_err_pct']:+.1f} %) "
                      f"on {f['grid']}, dt {f['dt']}; outside the published range by St {f['St_dev_range_pct']:+.1f} %, "
                      f"CD {f['CD_dev_range_pct']:+.1f} % (references: {src})",
                      metrics=dict(St=f["St"], CD=f["CD"], CL_rms=f["CL_rms"], St_err_pct=f["St_err_pct"],
                                   CD_err_pct=f["CD_err_pct"], St_ref=St_ref, CD_ref=CD_ref,
                                   St_range=[st_lo, st_hi], CD_range=[cd_lo, cd_hi],
                                   St_dev_range_pct=f["St_dev_range_pct"], CD_dev_range_pct=f["CD_dev_range_pct"]),
                      table=rows, curves=hist, settings=dict(Re=Re, cases=cases, t_end=t_end, grid=grid,
                                                             domain="x -8.5..12.5, y -9..9 D, slip top/bottom"
                                                             + (f"; stretched: core {_sq.CORE}, ratio {_sq.RATIO}, "
                                                                f"max cell {_sq.H_MAX}" if grid == "stretched" else "")))
    return _run


_REGISTRY = [
    Benchmark("taylor_green", "Taylor-Green vortex (order of accuracy)", "verification",
              "Decaying vortex array with an exact solution, on the unit box with free-slip walls, nu = 0.01, t = 1. "
              "Measures how fast the error falls as grid and time step are refined together.",
              "Taylor & Green (1937), exact solution", "observed order >= 0.9", "5 s", "30 s", _run_tg),
] + [
    Benchmark(f"cavity_re{Re}", f"Lid-driven cavity, Re {Re}", "validation",
              f"Unit square, lid speed 1, no-slip walls, run to steady state. Centreline profiles u(0.5, y) and "
              f"v(x, 0.5) compared with Ghia et al. (1982).", GHIA_REF,
              "max deviation from Ghia <= 0.03 (3 % of lid speed) on 128 x 128",
              {100: "10 s", 400: "15 s", 1000: "30 s"}[Re], {100: "10 s", 400: "15 s", 1000: "30 s"}[Re],
              _make_cavity(Re)) for Re in (100, 400, 1000)
] + [
    Benchmark(f"square_re{Re}", f"Square cylinder vortex shedding, Re {Re}", "validation",
              f"Stationary square, 2-D laminar shedding, blockage 5.6 % (domain of Sohankar et al. 1999), "
              f"Strouhal number and mean drag on refined grids and time steps.",
              SOH98,
              "St and mean CD within 5 % of the published 2-D range on the finest run",
              "5 min", "30 min", _make_square(Re)) for Re in (100,)
]


def list_benchmarks() -> List[Benchmark]:
    return list(_REGISTRY)


def get(benchmark_id: str) -> Benchmark:
    for b in _REGISTRY:
        if b.id == benchmark_id:
            return b
    raise KeyError(f"unknown benchmark {benchmark_id!r}; available: {[b.id for b in _REGISTRY]}")


def run(benchmark_id: str, quick=False, progress: Optional[Callable] = None, **options) -> Result:
    """Run one benchmark. progress(fraction, message) is called as it goes."""
    return get(benchmark_id).run(quick=quick, progress=progress, **options)


def run_all(quick=False, ids=None, progress=None) -> List[Result]:
    ids = ids or [b.id for b in _REGISTRY]
    out = []
    for k, i in enumerate(ids):
        p = (lambda f, m, k=k, i=i: progress((k + f) / len(ids), f"{i}: {m}")) if progress else None
        out.append(run(i, quick=quick, progress=p))
    return out
