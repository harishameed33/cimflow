"""Run folders: create, launch (one case or a queue), stop, list, and read their live files."""
import datetime
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from . import config as C
from . import demo
from .env import APP_DIR
from .runner import read_status, write_json

STALE_S = 120          # a "running" run whose status has not changed for this long is shown as lost


def default_output_root():
    return os.path.join(os.path.expanduser("~"), "CiMFlow_runs")


def safe_name(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s.strip()) or "case"


def new_run_dir(root, name):
    os.makedirs(root, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    base = os.path.join(root, f"{stamp}_{safe_name(name)}")
    d, k = base, 1
    while os.path.exists(d):
        k += 1
        d = f"{base}_{k}"
    os.makedirs(d)
    return d


def create_run(root, case, batch=None):
    d = new_run_dir(root, case["name"])
    case = dict(case, batch=batch)
    C.save(case, os.path.join(d, "case.json"))
    write_json(os.path.join(d, "status.json"),
               dict(state="queued", step=0, n_steps=C.grid_info(case)["n_steps"], t=0.0, t_end=case["t_end"],
                    updated=time.time(), message="waiting to start"))
    return d


def _popen(args, log_path):
    log = open(log_path, "a")
    kw = dict(cwd=APP_DIR, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    if os.name == "nt":
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True      # keeps running if the app is restarted
    return subprocess.Popen([sys.executable, *args], env=env, **kw)


def launch(run_dir):
    return _popen(["-m", "studio.runner", run_dir], os.path.join(run_dir, "log.txt"))


def launch_queue(run_dirs, parallel, root):
    qfile = os.path.join(root, f"queue_{datetime.datetime.now():%Y%m%d-%H%M%S}.json")
    with open(qfile, "w") as f:
        json.dump(dict(runs=run_dirs, parallel=int(parallel)), f, indent=1)
    return _popen(["-m", "studio.scheduler", qfile], qfile.replace(".json", ".log"))


def stop(run_dir):
    open(os.path.join(run_dir, "STOP"), "w").close()
    st = read_status(run_dir)
    if st.get("state") == "queued":
        st.update(state="cancelled", message="cancelled before start", updated=time.time())
        write_json(os.path.join(run_dir, "status.json"), st)


def status(run_dir):
    st = read_status(run_dir)
    live = ("running", "starting", "queued") if demo.ON else ("running", "starting")   # demo: waiting runs report too
    if st.get("state") in live and time.time() - st.get("updated", 0) > STALE_S:
        st["state"] = "lost"
        st["message"] = "no update for 2 min: the process was probably closed. Forces and snapshots so far are kept."
    return st


def list_runs(root):
    if not os.path.isdir(root):
        return []
    out = []
    for n in sorted(os.listdir(root), reverse=True):
        d = os.path.join(root, n)
        if os.path.isfile(os.path.join(d, "case.json")):
            out.append(d)
    return out


def read_monitor(run_dir):
    p = os.path.join(run_dir, "monitor.csv")
    if not os.path.exists(p):
        return pd.DataFrame()
    try:
        df = pd.read_csv(p, on_bad_lines="skip")
        return df.apply(pd.to_numeric, errors="coerce").dropna(subset=["t"])
    except (pd.errors.EmptyDataError, ValueError):
        return pd.DataFrame()


def read_forces(run_dir):
    p = os.path.join(run_dir, "forces.csv")
    if not os.path.exists(p):
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except (pd.errors.EmptyDataError, ValueError, OSError):
        return pd.DataFrame()


def snapshots(run_dir):
    d = os.path.join(run_dir, "fields")
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.startswith("snap_") and f.endswith(".npz"))


def load_grid(run_dir):
    z = np.load(os.path.join(run_dir, "grid.npz"))
    return z["x"], z["y"], z["solid"]
