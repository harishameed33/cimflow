"""Online demo mode: limits, one shared solver slot, separate visitors and ready-made results.

Switched on by the environment variable CIMFLOW_DEMO=1 (streamlit_app.py in the repository root sets it).
A free cloud server has at most 2 cores and little memory and is shared by all visitors, so:
  * one simulation runs at a time, the others wait for the slot (a file lock, freed if a process dies);
  * grid size x time steps, snapshots and wall-clock time are limited;
  * each visitor gets a private temporary folder, deleted some time after its last use.
On your own computer none of this applies.
"""
import os
import re
import shutil
import tempfile
import time
import uuid

from . import config as C

ON = os.environ.get("CIMFLOW_DEMO") == "1"

MAX_CELLS = 80_000
MAX_WORK = 250e6           # cells x time steps, about 1.5 min on 2 free cores
MAX_SNAPSHOTS = 80
MAX_WALL_S = 480           # a run or benchmark is ended after this long
MAX_WAITING = 5            # runs waiting or running, all visitors together
KEEP_S = 3 * 3600          # visitor folders older than this are deleted
THREADS = min(2, os.cpu_count() or 1)
BENCHMARKS = ("taylor_green", "cavity_re100", "cavity_re400", "cavity_re1000")   # can be run online

ROOT = os.path.join(tempfile.gettempdir(), "cimflow_demo")
EXAMPLES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "examples_data"))
SLOT = os.path.join(ROOT, "slot.lock")


# ------------------------------------------------------------------ visitors
def visitor_root():
    """New private output folder for one visitor; also removes folders nobody has used for KEEP_S."""
    cleanup()
    d = os.path.join(ROOT, "visitors", uuid.uuid4().hex)
    os.makedirs(d)
    return d


def _last_used(folder):
    times = [os.path.getmtime(folder)]
    for base, _, files in os.walk(folder):
        for f in files:
            try:
                times.append(os.path.getmtime(os.path.join(base, f)))
            except OSError:
                pass
    return max(times)


def cleanup(now=None):
    base, now = os.path.join(ROOT, "visitors"), now or time.time()
    if not os.path.isdir(base):
        return
    for n in os.listdir(base):
        d = os.path.join(base, n)
        if re.fullmatch(r"[0-9a-f]{32}", n) and os.path.isdir(d) and now - _last_used(d) > KEEP_S:
            shutil.rmtree(d, ignore_errors=True)


def examples():
    if not (ON and os.path.isdir(EXAMPLES)):
        return []
    return [os.path.join(EXAMPLES, n) for n in sorted(os.listdir(EXAMPLES))
            if os.path.isfile(os.path.join(EXAMPLES, n, "case.json"))]


def is_example(run_dir):
    return os.path.dirname(os.path.abspath(run_dir)) == EXAMPLES


# ------------------------------------------------------------------ limits
def check(c):
    """Extra errors for a case that is too big for the online demo."""
    g = C.grid_info(c)
    out = []
    hint = "Use a coarser grid, a smaller domain or a shorter run, or run Studio on your own computer."
    if g["cells"] > MAX_CELLS:
        out.append(("error", f"Online demo limit: {MAX_CELLS / 1e3:.0f}k cells (this case has "
                             f"{g['cells'] / 1e3:,.0f}k). {hint}"))
    if g["cells"] * g["n_steps"] > MAX_WORK:
        out.append(("error", f"Online demo limit: cells × time steps up to {MAX_WORK / 1e6:.0f} million (this case "
                             f"has {g['cells'] * g['n_steps'] / 1e6:,.0f} million). {hint}"))
    n = n_snapshots(c)
    if n > MAX_SNAPSHOTS:
        out.append(("error", f"Online demo limit: {MAX_SNAPSHOTS} field snapshots (this case saves {n}). Save them "
                             "less often or start later (Time and output tab)."))
    return out


def n_snapshots(c):
    return max(0, int((c["t_end"] - c["snap_start"]) / c["snap_every"]) + 1)


def busy(root):
    """Reason why this visitor cannot start a run now, or None."""
    from . import bench, runs
    active = ("queued", "starting", "running")

    def n_active(r):
        n = sum(runs.status(d).get("state") in active for d in runs.list_runs(r))
        for s in bench.sessions(r):
            n += any(st.get("state") in active for _, st, _ in bench.session_items(s)[1])
        return n
    if n_active(root):
        return "You already have a run going. Wait for it to finish or stop it first."
    base = os.path.join(ROOT, "visitors")
    total = sum(n_active(os.path.join(base, v)) for v in os.listdir(base)) if os.path.isdir(base) else 0
    if total >= MAX_WAITING:
        return "The demo is busy with other visitors' runs. Try again in a few minutes, or look at the examples."
    return None


# ------------------------------------------------------------------ the single solver slot
def wait_for_slot(on_wait, cancelled, poll=1.0):
    """Block until this process holds the slot. Returns the open lock file (keep it), or None if cancelled."""
    import fcntl                      # Linux/macOS only, which is where the demo runs
    os.makedirs(ROOT, exist_ok=True)
    f = open(SLOT, "w")
    while True:
        if cancelled():
            f.close()
            return None
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f
        except BlockingIOError:
            on_wait()
            time.sleep(poll)
