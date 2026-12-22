"""Make the ready-made results of the online demo (studio_app/examples_data).

    python tools/make_examples.py [WORK_DIR]       about 10 minutes on 4 cores; finished runs in WORK_DIR are reused

Each example is a normal Studio run whose snapshots are cut to the near field and rounded to 3 decimals, to keep the
repository small.
"""
import glob
import json
import os
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "studio_app"))
from studio import config as C, post as P  # noqa: E402
from studio.runner import read_status, run  # noqa: E402

OUT = os.path.join(ROOT, "studio_app", "examples_data")
GRID = dict(x0=-8.0, x1=16.0, y0=-8.0, y1=8.0, n_per_d=20, dt=0.05, snap_every=0.5, threads=2)
CASES = {
    "01_square_re100": dict(GRID, name="Stationary square, Re 100 (D/20)", Re=100.0, motion="stationary",
                            amplitude=0.0, t_end=130.0, snap_start=116.0, stats_start=80.0),
    "02_heaving_square_re200": dict(GRID, name="Heaving square, Re 200 (D/20)", Re=200.0, t_end=111.5,
                                    snap_start=95.5, stats_start=48.0),
}
XLIM, YLIM = (-3.0, 14.0), (-4.0, 4.0)


def pack(src, dst):
    os.makedirs(os.path.join(dst, "fields"))
    z = np.load(os.path.join(src, "grid.npz"))
    i = (z["x"] > XLIM[0]) & (z["x"] < XLIM[1])
    j = (z["y"] > YLIM[0]) & (z["y"] < YLIM[1])
    np.savez_compressed(os.path.join(dst, "grid.npz"), x=z["x"][i], y=z["y"][j], solid=z["solid"][np.ix_(j, i)])
    for f in sorted(glob.glob(os.path.join(src, "fields", "snap_*.npz"))):
        s = np.load(f)
        cut = {k: np.round(s[k][np.ix_(j, i)], 3).astype(np.float32) for k in ("u", "v", "p", "vorticity")}
        np.savez_compressed(os.path.join(dst, "fields", os.path.basename(f)), **cut,
                            **{k: s[k] for k in ("t", "Y", "CD", "CL")})
    for f in ("case.json", "forces.csv", "monitor.csv"):
        shutil.copy(os.path.join(src, f), dst)
    st = read_status(src)
    with open(os.path.join(dst, "status.json"), "w") as f:
        json.dump({k: st[k] for k in ("state", "step", "n_steps", "t", "t_end", "elapsed", "message")}, f)


def main():
    work = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
    for key, case in CASES.items():
        src, dst = os.path.join(work, key), os.path.join(OUT, key)
        if read_status(src).get("state") != "done":
            os.makedirs(src, exist_ok=True)
            C.save(C.merged(**case), os.path.join(src, "case.json"))
            run(src)
        shutil.rmtree(dst, ignore_errors=True)
        pack(src, dst)
    d = os.path.join(OUT, "01_square_re100")
    z = np.load(os.path.join(d, "grid.npz"))
    gif = P.animation_gif(sorted(glob.glob(os.path.join(d, "fields", "*.npz"))), z["x"], z["y"],
                          C.load(os.path.join(d, "case.json")), "vorticity", "RdBu_r", XLIM, YLIM, fps=8)
    with open(os.path.join(OUT, "welcome.gif"), "wb") as f:
        f.write(gif)


if __name__ == "__main__":
    main()
