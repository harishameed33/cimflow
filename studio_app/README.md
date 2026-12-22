# CiMFlow Studio

A browser app for **CiMFlow**, CiMNor's own 2-D flow solver. It runs **on your own computer**: the app opens
in your browser like Jupyter does, and every simulation uses your own CPU cores. No server, no account, no cost.

**What it does**

| Page | What you get |
|---|---|
| **Case set-up** | Body (rectangle W × H), Re, heave amplitude, frequency and phase, domain, grid (cells per D), dt*, run time, snapshot and statistics settings, solver options. Presets, a physical-units helper, stability checks (CFL, diffusion limit) and a **grid preview** with the solid cells around the body. Save or load the case as `case.json`. |
| **Run monitor** | Live while CiMFlow runs: CD and CL histories, **convergence monitors** (change in velocity per step, divergence of velocity, both on log scales), progress, ETA, the latest vorticity snapshot, a Stop button and the solver log. |
| **Results** | u, v, p, vorticity and speed **contours** with a choice of colormap (jet by default), levels, zoom and colour range, or all four fields at once; **animations** (GIF, body moving in the lab frame); CD/CL plots, a **CL spectrum** with the dominant frequency; a **statistics table** (mean CD, CL rms, Strouhal number and more); downloads (CSV, PNG, GIF, zip of the run). |
| **Sweep and queue** | Vary one parameter (Re, A, f*, grid, dt, aspect ratio) and run the cases a few at a time on your cores. Live status table and a comparison table and plot of the sweep. |
| **Benchmarks** | CiMFlow's benchmark library : Taylor-Green order of accuracy, lid-driven cavity Re 100/400/1000 vs Ghia, square cylinder Re 100 vs Sohankar. Tick cases, run them (quick or full) in the background with live progress, then see the pass/fail table, plots against the reference data, tables, and download a Markdown report or JSON. Results are kept in `<output folder>/benchmarks/`. |

CiMFlow uses a projection method, so it has no classic iteration residuals. The monitors show the equivalents:
**divergence of velocity** (continuity, should stay at round-off level) and the **change in velocity per step**
(it levels off once the flow is in its periodic state), together with the force histories.

## Install and start

From the root of the CiMFlow repository:

```
pip install -e .
pip install -r studio_app/requirements.txt
streamlit run studio_app/app.py
```

The browser opens at http://localhost:8501. The first time, Streamlit may ask for an e-mail address in the terminal:
just press Enter. On Windows you can also use `run_studio.bat`. Stop the app with Ctrl+C in the terminal. Runs
started from the app keep going in the background even if you close the browser tab; reopen the app and they show
up again. If CiMFlow is not installed, the app uses the copy in this repository, or the folder given by the
environment variable `CIMFLOW_PATH`.

## Where results go

Each run gets its own folder under the **Output folder** shown in the sidebar (default
`C:\Users\<you>\CiMFlow_runs`):

```
20261221-183703_heave_Re200_D10/
  case.json      settings          status.json   progress
  monitor.csv    t, CD, CL, divergence, velocity change, CFL
  forces.csv     full CD/CL history (t_star, Y, Vb, CD, CL, CD_pressure, CL_pressure)
  grid.npz       x, y and solid mask         fields/snap_NNNNNN.npz   u, v, p, vorticity
  restart.npz    final state (continue with cimflow.Simulation.load)    log.txt   solver output
```

A run can also be started without the app: `python -m studio.runner RUN_FOLDER` (with a `case.json` inside).

## Files

`app.py` (the pages), `studio/config.py` (settings, presets, checks), `studio/runner.py` (runs one case in its
own process and writes the monitor files), `studio/scheduler.py` (queue), `studio/runs.py` (run folders),
`studio/post.py` (plots, animations, spectra, statistics), `studio/bench.py` and `studio/bench_runner.py` (benchmark page), `studio/demo.py` (limits of the online demo), `.streamlit/config.toml` (theme).
The app drives CiMFlow through its Simulation API (plus its divergence diagnostic); it does not change the
solver or its numerics.

© 2026 CiMNor. Released under the MIT License (see `LICENSE`).
