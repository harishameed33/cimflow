"""
heaving_square.py -- heaving square cylinder at Re 200, a ready-to-run example with physical units.

Case    heaving square cylinder: D = 0.01 m, U = 0.3175 m/s, Re = 200, y(t) = A sin(2 pi f t), A/D = 0.1,
        f = 2 Hz, 10 s. Non-dimensional: D = 1, U = 1, nu = 1/Re, f* = f D / U = 0.063.

Run     edit SETTINGS and press Run in Spyder, or
        python -m cimflow.cases.heaving_square [OUTDIR] [N_PER_D] [DT] [SAVE_EVERY_S] [SAVE_START_S]

Output  OUTDIR/forces.csv  time_s, t_star, Y_over_D, Vb_over_U, CD, CL, CD_pressure, CL_pressure
        OUTDIR/grid.npz    cell-centre x, y (in D) and the solid mask
        OUTDIR/fields/field_NNNNN.npz  u, v, p, vorticity at cell centres (float32, NaN inside the square)
        OUTDIR/restart.npz state at the end (continue with Simulation.load)
"""
import os, sys, time
import numpy as np

if __package__ in (None, ""):   # allow "python heaving_square.py" from inside the package folder
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from cimflow import Simulation, Domain, StretchedDomain, Square, Heave

# ======================= SETTINGS (edit here, then Run in Spyder) =======================
OUT = "heave_out_cimflow"        # output folder
N_PER_D = 20                     # cells per D  (10, 20, 40 ...)
DT = 0.05                        # time step in D/U units (0.05 = 1.575e-3 s)
SAVE_EVERY_S = 0.05              # field snapshot interval (s)
SAVE_START_S = 4.0               # save fields only from this time on (s)
SAVE_FIELDS = True               # False: forces only
COMPRESS = False                 # True: smaller .npz files, slower to write
X0, X1, Y0, Y1 = -20.0, 40.0, -20.0, 20.0   # domain in D (short domain: -10, 25, -10, 10)
SOLVER = "fft"                   # "fft" (fast, exact) or "lu" (sparse LU)
PRECISION = "float64"            # "float64" or "float32" (faster, tiny differences)
SCHEME = "rk3"                   # "rk3" (3rd-order Runge-Kutta, accurate; sub-steps itself when dt is large)
                                 # or "maccormack" (original first-order scheme, fastest)
COMPAT = None                    # "phiflow": reproduce the PhiFlow-based scripts bit for bit (uses maccormack)
N_THREADS = 0                    # CPU threads, 0 = all cores
GRID = "uniform"                 # "uniform" or "stretched" (N_PER_D cells per D in the core box, growing outside)
CORE = (-1.5, 4.5, -1.5, 1.5)    # stretched grid: uniform core box (x0, x1, y0, y1) in D
RATIO, H_MAX = 1.04, 0.2         # stretched grid: cell growth per cell outside the core, largest cell (D)
# =========================================================================================
if len(sys.argv) > 1: OUT = sys.argv[1]
if len(sys.argv) > 2: N_PER_D = int(sys.argv[2])
if len(sys.argv) > 3: DT = float(sys.argv[3])
if len(sys.argv) > 4: SAVE_EVERY_S = float(sys.argv[4])
if len(sys.argv) > 5: SAVE_START_S = float(sys.argv[5])
if os.environ.get("DOMAIN") == "short": X0, X1, Y0, Y1 = (-10.0, 25.0, -10.0, 10.0)
SOLVER = os.environ.get("SOLVER", SOLVER); PRECISION = os.environ.get("PRECISION", PRECISION)
COMPAT = os.environ.get("COMPAT", COMPAT) or None
SCHEME = os.environ.get("SCHEME", SCHEME)
if os.environ.get("SAVE_FIELDS") == "0": SAVE_FIELDS = False
GRID = os.environ.get("GRID", GRID)

D_phys, f_phys, A_phys, St = 0.01, 2.0, 0.001, 0.063
U_phys = f_phys * D_phys / St                    # 0.3175 m/s
Re = 200.0
T_PHYS = 10.0
T_END = T_PHYS * U_phys / D_phys                 # 317.5
n_steps = int(os.environ.get("N_STEPS", round(T_END / DT)))
to_s = D_phys / U_phys                           # t* -> seconds

os.makedirs(os.path.join(OUT, "fields"), exist_ok=True)
dom = (StretchedDomain(X0, X1, Y0, Y1, N_PER_D, core=CORE, ratio=RATIO, h_max=H_MAX) if GRID == "stretched"
       else Domain(X0, X1, Y0, Y1, N_PER_D))
if GRID == "stretched":
    print(dom.describe(), flush=True)
sim = Simulation(dom, Square(1.0), Re=Re, dt=DT,
                 motion=Heave(amplitude=A_phys / D_phys, frequency=St),
                 solver=SOLVER, precision=PRECISION, compat=COMPAT, threads=N_THREADS, scheme=SCHEME)
f0 = sim.fields()
np.savez_compressed(os.path.join(OUT, "grid.npz"), x=f0["x"], y=f0["y"], solid=f0["solid"], D_m=D_phys, U_ms=U_phys,
                    Re=Re, A_over_D=A_phys / D_phys, f_Hz=f_phys, St=St, dt_star=DT, h_over_D=1.0 / N_PER_D)
save_every = max(1, int(round((SAVE_EVERY_S / to_s) / DT)))
extra_steps = {int(round(float(ts) / to_s / DT)) for ts in os.environ.get("SAVE_TIMES", "").split(",") if ts.strip()}
print_every = int(os.environ.get("PRINT_EVERY", 200))
print(f"steps={n_steps}, U={U_phys:.4f} m/s, fields every {save_every} steps ({SAVE_EVERY_S} s) from {SAVE_START_S} s",
      flush=True)


def write_forces():
    F = sim.forces
    a = np.column_stack([F["t"] * to_s, F["t"], F["Y"], F["Vb"], F["CD"], F["CL"], F["CD_pressure"], F["CL_pressure"]])
    np.savetxt(os.path.join(OUT, "forces.csv"), a, delimiter=",",
               header="time_s,t_star,Y_over_D,Vb_over_U,CD,CL,CD_pressure,CL_pressure", comments="")


n_saved, t0 = 0, time.time()


def every_step(s):
    global n_saved
    n, t = s.n, s.t
    if SAVE_FIELDS and (n in extra_steps or ((n % save_every == 0 or n == n_steps) and t * to_s >= SAVE_START_S - 1e-9)):
        f = s.fields(); r = s._rows[-1]
        (np.savez_compressed if COMPRESS else np.savez)(
            os.path.join(OUT, "fields", f"field_{n:05d}.npz"), u=f["u"], v=f["v"], p=f["p"], vorticity=f["vorticity"],
            t_s=t * to_s, t_star=t, Y_over_D=r[1], V_over_U=r[2], CD=r[3], CL=r[4])
        n_saved += 1
    if n % print_every == 0 or n == n_steps:
        write_forces()
        el = time.time() - t0; r = s._rows[-1]
        print(f"step {n}/{n_steps}  t={t * to_s:6.3f}s  CD={r[3]:7.3f} CL={r[4]:7.3f}  "
              f"{el / n:.3f}s/step, ETA {el / n * (n_steps - n) / 60:.1f} min", flush=True)


sim.run(n_steps=n_steps, callback=every_step)
write_forces()
sim.save(os.path.join(OUT, "restart.npz"))
print(f"total {(time.time() - t0) / 60:.1f} min; {n_saved} field snapshots in {os.path.join(OUT, 'fields')}", flush=True)
