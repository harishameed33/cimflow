# CiMFlow

A fast 2-D incompressible flow solver in Python, by [CiMNor](https://cimnor.org), with a browser app,
**CiMFlow Studio**. It computes flow past a grid-aligned square or rectangle, stationary or with any prescribed
transverse (heave) motion, and closed-box flows such as the lid-driven cavity. It returns force histories (CD, CL)
and full fields, and needs only NumPy, SciPy, Numba and threadpoolctl.

**[Try the online demo](https://cimflow-v1.streamlit.app/)**, with nothing to install.

![Vortex shedding behind a square cylinder at Re 100](studio_app/examples_data/welcome.gif)

## Install

```
git clone https://github.com/harishameed33/cimflow
cd cimflow
pip install -e .
```

Python 3.9 or newer. The first run takes a little longer because Numba compiles the kernels.

## CiMFlow Studio

Set up a case, watch it run, and explore contours, animations, spectra and benchmarks in the browser:

```
pip install -r studio_app/requirements.txt
streamlit run studio_app/app.py
```

See [studio_app/README.md](studio_app/README.md). `streamlit_app.py` starts the same app as an **online demo**, with
limits on case size and run time and a private temporary folder for each visitor
([how it is deployed](docs/DEPLOY.md)).

## Use from Python

```python
from cimflow import Simulation, Domain, Square, Heave

sim = Simulation(Domain(-20, 40, -20, 20, n_per_d=20), Square(), Re=200, dt=0.05,
                 motion=Heave(amplitude=0.1, frequency=0.063))
sim.run(t_end=100, print_every=200)    # or sim.step(n)
F = sim.forces                         # dict of arrays: t, Y, Vb, CD, CL, CD_pressure, CL_pressure
f = sim.fields()                       # u, v, p, vorticity at cell centres [y, x], NaN in the body

state = sim.get_state()                # warm start another case from this flow
sim2 = Simulation(..., Re=180, motion=Heave(0.15, 0.063)); sim2.set_state(state)
sim.run(t_end=500, callback=lambda s: stop_condition(s))   # return True to stop early
sim.save("restart.npz"); sim = Simulation.load("restart.npz", motion=Heave(0.1, 0.063))
```

`examples/api_tour.py` shows all of this, plus a custom motion (`FunctionMotion`), and
`python -m cimflow.cases.heaving_square OUTDIR 20 0.05` runs a full example with physical units.
Everything is non-dimensional: D = 1, U = 1, nu = 1/Re, time t* = t U / D, frequency f* = f D / U.

Options: `solver="fft"` (exact fast Poisson, default) or `"lu"`; `precision="float64"` (default) or
`"float32"` (faster); `threads=N`; `compat="phiflow"` reproduces PhiFlow 3.4's discretisation.

## Time scheme and body wall

* `scheme="rk3"` (default): a third-order SSP Runge–Kutta method of lines, with third-order upwind advection,
  second-order diffusion and a pressure projection at every stage. It sub-steps on its own when dt is too large
  for stability (Courant sum 0.9), so any dt is safe, and dt is also the output interval. On Taylor–Green its
  time error is below the space error and its velocity error is 500–1000 times lower than with the original scheme.
  It costs about 3–6 times more per step than the old scheme.
* `scheme="maccormack"`: the original first-order scheme. It is the fastest, but its results depend on dt.
  `compat="phiflow"` selects it.
* `wall="sharp"` (default with rk3): faces inside or on the body take the body velocity, and mirrored ghost
  values put the no-slip condition exactly on the body surface. `wall="soft"` keeps PhiFlow's smoothed face
  weights, which make the body act slightly larger (higher CD, lower St).

## Boundary conditions

`Simulation(..., bcs=Boundaries(left, right, bottom, top, top_speed=...))` takes these values.
Left can be `inflow`, `wall` (no-slip) or `slip`. Right can be `outflow`, `wall` or `slip`. Bottom and top can be
`freestream`, `wall` or `slip`, and a wall can move (`top_speed=1` gives the lid-driven cavity). Presets are
`CHANNEL` (the default), `CAVITY` and `SLIP_BOX`. Use `body=None` for flows with no body and
`init=f(x, y, component)` for a custom initial field. Closed boxes use the sparse-LU pressure solver
automatically.

## Stretched grid

```python
from cimflow import Simulation, StretchedDomain, Square
d = StretchedDomain(-8.5, 12.5, -9, 9, n_per_d=40,          # D/40 cells in the core box
                    core=(-1.5, 4.5, -1.5, 1.5),           # uniform box around the body and near wake (D)
                    ratio=1.04, h_max=0.2)                  # cells grow 4 % per cell outside it, at most 0.2 D
print(d.describe())                                         # 375 x 256 cells instead of 840 x 720 uniform
sim = Simulation(d, Square(), Re=100, dt=0.01)
```

The body sits in a box of uniform fine cells, so the body masks, the sharp wall and the force calculation are
the same as on the uniform grid. Outside the box the cells grow smoothly. The operators use the true cell sizes,
and the pressure is still solved exactly: generalised eigenvectors in y, tridiagonal solves in x and the same
capacitance correction around the body. With `ratio=1` the stretched code gives the uniform-grid result to
1e-13. A stretched grid needs `scheme="rk3"`. The body must lie inside the core with 3 cells to spare, and its
sides must fall on cell edges. In `cimflow/cases/heaving_square.py`, set `GRID = "stretched"` (or the environment variable
`GRID=stretched`). The extra dependency `threadpoolctl` keeps the matrix library on one thread inside the
pressure solve. Without it, multi-threaded BLAS fights with the Numba kernels and a step can be 8 times slower.

## Benchmark library

```python
from cimflow import benchmarks as bm
for b in bm.list_benchmarks():          # id, title, category, description, reference, criterion, run times
    print(b.id, b.title)
r = bm.run("cavity_re400", progress=lambda f, msg: print(f"{f:.0%} {msg}"))
r.passed, r.summary, r.metrics, r.table, r.curves     # r.to_dict() is JSON-ready (for CiMFlow Studio)
```

The benchmarks are `taylor_green`, `cavity_re100`, `cavity_re400`, `cavity_re1000` and `square_re100`
(on the stretched grid by default; pass `grid="uniform"` for the old uniform grid). Each one is checked against published data. `quick=True` gives coarse settings.
From the command line, `python -m cimflow.benchmarks.run_all [--quick] [ids]` writes `benchmark_results/`, with
summary.md, results.json and a figure for each benchmark. The latest full results are in
`validation/VALIDATION.md`.

## Method

Staggered (MAC) grid fixed to the body, uniform or stretched. The default scheme is a third-order SSP Runge–Kutta
method with third-order upwind advection, second-order diffusion and a pressure projection at every stage. Solid
cells are taken out of the pressure problem, which is solved exactly with a DCT/tridiagonal rectangle solver plus a
small capacitance correction around the body (`poisson.py`, `stretch.py`). Forces combine pressure, extrapolated to
the body faces, with wall shear. Channel boundaries are a uniform inlet, a zero-gradient outlet (p = 0) and a
free-stream far field.

## Limits

* Validated range: Taylor–Green, lid-driven cavity up to Re 1000, and the fixed square cylinder at Re 100
  ([results](validation/VALIDATION.md)). Heaving bodies and other Reynolds numbers for the square have not been
  validated yet.
* 2-D laminar flow only. Bodies are grid-aligned rectangles; motion is transverse only.

## Tests

`pip install pytest`, then `python -m pytest tests`: Poisson solver vs LU, divergence, exact restarts, symmetry,
stretched grid, small benchmarks and the online-demo limits.

## Licence and citation

MIT, see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). To cite CiMFlow:

> Mian, H. H. (2026). *CiMFlow: a compact Python solver for two-dimensional incompressible flow.* Zenodo.
> https://doi.org/10.5281/zenodo.25520988

The same reference is in [CITATION.cff](CITATION.cff).
