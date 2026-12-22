"""Run a queue of prepared run folders, a few at a time.

    python -m studio.scheduler QUEUE.json      ({"runs": [run_dir, ...], "parallel": 2})
"""
import json
import os
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    __package__ = "studio"

from studio.runs import launch, read_status  # noqa: E402


def main():
    with open(sys.argv[1]) as f:
        q = json.load(f)
    pending, running = list(q["runs"]), []
    par = max(1, int(q.get("parallel", 1)))
    while pending or running:
        running = [p for p in running if p.poll() is None]
        while pending and len(running) < par:
            d = pending.pop(0)
            if read_status(d).get("state") != "queued" or os.path.exists(os.path.join(d, "STOP")):
                continue                     # cancelled
            print("start", d, flush=True)
            running.append(launch(d))
        time.sleep(1.0)
    print("queue finished", flush=True)


if __name__ == "__main__":
    main()
