"""Run one CiMFlow case in its own process and write live monitor files into the run folder.

    python -m studio.runner RUN_DIR

RUN_DIR/case.json     settings (written by the app)
RUN_DIR/status.json   state, progress, ETA (updated about once a second)
RUN_DIR/monitor.csv   step, t, CD, CL, div_max, div_rms, du_max, du_rms, cfl, wall_s
RUN_DIR/forces.csv    full force history: t_star, Y, Vb, CD, CL, CD_pressure, CL_pressure
RUN_DIR/grid.npz      cell-centre x, y and the solid mask
RUN_DIR/fields/snap_NNNNNN.npz   u, v, p, vorticity snapshots (float32, NaN in the body)
RUN_DIR/restart.npz   final state (continue with cimflow.Simulation.load)
Create RUN_DIR/STOP to stop the run early (the app's Stop button does this).
"""
import json
import os
import sys
import time
import traceback

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    __package__ = "studio"

from studio import config as C  # noqa: E402
from studio import demo  # noqa: E402

MON_COLS = "step,t,CD,CL,div_max,div_rms,du_max,du_rms,cfl,wall_s"


def write_json(path, d):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f)
    for _ in range(20):                      # Windows: the app may be reading the file
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)


def read_status(run_dir):
    try:
        with open(os.path.join(run_dir, "status.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def run(run_dir):
    run_dir = os.path.abspath(run_dir)
    c = C.load(os.path.join(run_dir, "case.json"))
    st_path = os.path.join(run_dir, "status.json")
    stop_path = os.path.join(run_dir, "STOP")
    slot = None
    if demo.ON:                              # online demo: wait until no other visitor's run is going
        def waiting():
            st = read_status(run_dir)
            if st.get("state") == "queued":
                st.update(updated=time.time(), message="waiting for another visitor's run to finish")
                write_json(st_path, st)
        slot = demo.wait_for_slot(waiting, lambda: os.path.exists(stop_path))
        if slot is None:
            st = read_status(run_dir)
            st.update(state="cancelled", message="cancelled before start", updated=time.time())
            write_json(st_path, st)
            return
    status = dict(state="starting", pid=os.getpid(), step=0, n_steps=C.grid_info(c)["n_steps"], t=0.0,
                  t_end=c["t_end"], started=time.time(), updated=time.time(), elapsed=0.0, eta_s=None,
                  message="Building grid and compiling the solver (first run can take ~30 s)")
    write_json(st_path, status)
    os.makedirs(os.path.join(run_dir, "fields"), exist_ok=True)

    sim = C.build_simulation(c, verbose=True)
    f0 = sim.fields()
    np.savez_compressed(os.path.join(run_dir, "grid.npz"), x=f0["x"], y=f0["y"], solid=f0["solid"])
    n_steps = int(round((c["t_end"] - sim.t) / sim.dt))
    M = max(1, int(c["monitor_every"]))
    snap_every = max(1, int(round(c["snap_every"] / sim.dt)))
    snap_start = c["snap_start"]
    div = np.zeros(sim.domain.shape, sim.FT)
    fluid = sim.masks.active.astype(bool)
    prev = {}
    t0 = time.time()
    last = dict(status=0.0, forces=0.0)
    mon = open(os.path.join(run_dir, "monitor.csv"), "w", buffering=1)
    mon.write(MON_COLS + "\n")

    def write_forces():
        F = sim.forces
        a = np.column_stack([F[k] for k in ("t", "Y", "Vb", "CD", "CL", "CD_pressure", "CL_pressure")])
        tmp = os.path.join(run_dir, "forces.csv.tmp")
        np.savetxt(tmp, a, delimiter=",", header="t_star,Y,Vb,CD,CL,CD_pressure,CL_pressure", comments="",
                   fmt="%.8g")
        try:
            os.replace(tmp, os.path.join(run_dir, "forces.csv"))
        except PermissionError:
            pass

    def save_snapshot(s):
        f = s.fields()
        r = s._rows[-1] if s._rows else (s.t, 0, 0, np.nan, np.nan, 0, 0)
        np.savez(os.path.join(run_dir, "fields", f"snap_{s.n:06d}.npz"), u=f["u"], v=f["v"], p=f["p"],
                 vorticity=f["vorticity"], t=s.t, Y=r[1], CD=r[3], CL=r[4])

    stopped = {"flag": False, "why": ""}

    def callback(s):
        n = s.n
        if n % M == 0:
            s._fill_div(div)
            d = div[fluid]
            du_max = du_rms = np.nan
            if prev.get("n") == n - 1:
                du = np.abs(s.u - prev["u"]); dv = np.abs(s.v - prev["v"])
                du_max = float(max(du.max(), dv.max()))
                du_rms = float(np.sqrt((np.sum(du ** 2) + np.sum(dv ** 2)) / (du.size + dv.size)))
            r = s._rows[-1]
            mon.write(f"{n},{s.t:.6g},{r[3]:.8g},{r[4]:.8g},{np.abs(d).max():.4e},{np.sqrt(np.mean(d**2)):.4e},"
                      f"{du_max:.4e},{du_rms:.4e},{s.cfl():.4f},{time.time() - t0:.3f}\n")
        if (n + 1) % M == 0:
            prev.update(n=n, u=s.u.copy(), v=s.v.copy())
        if (n % snap_every == 0 and s.t >= snap_start - 1e-9) or n == n_steps:
            save_snapshot(s)
        now = time.time()
        if now - last["status"] > 1.0 or n == n_steps:
            el = now - t0
            status.update(state="running", step=n, t=s.t, updated=now, elapsed=el,
                          eta_s=el / n * (n_steps - n) if n else None,
                          message=f"step {n}/{n_steps}, {el / max(n, 1) * 1000:.1f} ms/step")
            write_json(st_path, status)
            last["status"] = now
        if now - last["forces"] > 5.0:
            write_forces()
            last["forces"] = now
        if os.path.exists(stop_path):
            stopped["flag"] = True
            return True
        if demo.ON and now - t0 > demo.MAX_WALL_S:
            stopped.update(flag=True, why=f" at the online time limit of {demo.MAX_WALL_S // 60} min")
            return True
        return False

    status.update(state="running", message="running")
    write_json(st_path, status)
    save_snapshot(sim) if snap_start <= 0 else None
    sim.run(n_steps=n_steps, callback=callback, every=1)
    mon.close()
    write_forces()
    if stopped["flag"] and not sim.n % snap_every == 0:
        save_snapshot(sim)
    sim.save(os.path.join(run_dir, "restart.npz"))
    el = time.time() - t0
    status.update(state="stopped" if stopped["flag"] else "done", step=sim.n, t=sim.t, updated=time.time(),
                  elapsed=el, eta_s=0, message=f"{'stopped' if stopped['flag'] else 'finished'} after "
                                               f"{sim.n} steps in {el / 60:.1f} min{stopped['why']}")
    write_json(st_path, status)
    if slot:
        slot.close()


def main():
    run_dir = sys.argv[1]
    try:
        run(run_dir)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        st = read_status(run_dir)
        st.update(state="failed", updated=time.time(), message=f"{type(e).__name__}: {e}")
        write_json(os.path.join(run_dir, "status.json"), st)
        sys.exit(1)


if __name__ == "__main__":
    main()
