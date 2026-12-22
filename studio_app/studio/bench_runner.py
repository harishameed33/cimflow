"""Run CiMFlow library benchmarks in their own process, one after another.

    python -m studio.bench_runner SESSION_DIR      (SESSION_DIR/request.json: {"ids": [...], "quick": true})

Each benchmark writes SESSION_DIR/<id>/status.json (progress, message) and, when done, result.json
(cimflow.benchmarks.Result.to_dict()). Create SESSION_DIR/STOP to skip the benchmarks not yet started.
"""
import json
import os
import sys
import time
import traceback

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    __package__ = "studio"

from studio import demo  # noqa: E402
from studio.env import ensure_cimflow  # noqa: E402
from studio.runner import write_json  # noqa: E402


def main():
    sdir = os.path.abspath(sys.argv[1])
    with open(os.path.join(sdir, "request.json")) as f:
        req = json.load(f)
    cf = ensure_cimflow()
    from cimflow import benchmarks as bm
    slot = None
    if demo.ON:                              # online demo: one job at a time, all visitors together
        def waiting():
            for i in req["ids"]:
                write_json(os.path.join(sdir, i, "status.json"), dict(
                    state="queued", fraction=0.0, message="waiting for another visitor's run to finish",
                    updated=time.time()))
        slot = demo.wait_for_slot(waiting, lambda: os.path.exists(os.path.join(sdir, "STOP")))
    for bid in req["ids"]:
        d = os.path.join(sdir, bid)
        os.makedirs(d, exist_ok=True)
        st_path = os.path.join(d, "status.json")
        if os.path.exists(os.path.join(sdir, "STOP")):
            write_json(st_path, dict(state="cancelled", fraction=0.0, message="cancelled", updated=time.time()))
            continue
        t0 = time.time()
        last = [0.0]

        def progress(frac, msg):
            now = time.time()
            if demo.ON and now - t0 > demo.MAX_WALL_S:
                raise TimeoutError(f"stopped at the online time limit of {demo.MAX_WALL_S // 60} min")
            if now - last[0] > 0.5 or frac >= 1.0:
                write_json(st_path, dict(state="running", fraction=float(frac), message=str(msg), updated=now,
                                         elapsed=now - t0, pid=os.getpid()))
                last[0] = now

        progress(0.0, "starting")
        try:
            r = bm.run(bid, quick=bool(req.get("quick", True)), progress=progress)
            res = r.to_dict()
            res.update(quick=bool(req.get("quick", True)), cimflow_version=cf.__version__, finished=time.time())
            with open(os.path.join(d, "result.json"), "w") as f:
                json.dump(res, f, indent=1)
            write_json(st_path, dict(state="passed" if r.passed else "failed", fraction=1.0, message=r.summary,
                                     updated=time.time(), elapsed=time.time() - t0))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            write_json(st_path, dict(state="error", fraction=0.0, message=f"{type(e).__name__}: {e}",
                                     updated=time.time(), elapsed=time.time() - t0))
    if slot:
        slot.close()
    print("benchmarks finished", flush=True)


if __name__ == "__main__":
    main()
