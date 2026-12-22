"""Benchmark sessions on disk and plots of benchmark results (for the Benchmarks page)."""
import datetime
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import demo  # noqa: E402
from . import runs as R  # noqa: E402
from .runner import write_json  # noqa: E402


def bench_root(root):
    return os.path.join(root, "benchmarks")


def start(root, ids, quick):
    sdir = os.path.join(bench_root(root), f"{datetime.datetime.now():%Y%m%d-%H%M%S}_{'quick' if quick else 'full'}")
    os.makedirs(sdir, exist_ok=True)
    with open(os.path.join(sdir, "request.json"), "w") as f:
        json.dump(dict(ids=list(ids), quick=bool(quick), started=time.time()), f)
    for i in ids:
        os.makedirs(os.path.join(sdir, i), exist_ok=True)
        write_json(os.path.join(sdir, i, "status.json"), dict(state="queued", fraction=0.0, message="waiting",
                                                               updated=time.time()))
    R._popen(["-m", "studio.bench_runner", sdir], os.path.join(sdir, "log.txt"))
    return sdir


def stop(sdir):
    open(os.path.join(sdir, "STOP"), "w").close()


def sessions(root):
    b = bench_root(root)
    if not os.path.isdir(b):
        return []
    return [os.path.join(b, n) for n in sorted(os.listdir(b), reverse=True)
            if os.path.isfile(os.path.join(b, n, "request.json"))]


def session_items(sdir):
    with open(os.path.join(sdir, "request.json")) as f:
        req = json.load(f)
    out = []
    for i in req["ids"]:
        st = _read(os.path.join(sdir, i, "status.json")) or {}
        if st.get("state") in (("running", "queued") if demo.ON else ("running",)) and time.time() - st.get("updated", 0) > R.STALE_S * 5:
            st["state"] = "lost"
        out.append((i, st, _read(os.path.join(sdir, i, "result.json"))))
    return req, out


def latest_results(root):
    """Newest finished result per benchmark id (quick and full kept apart)."""
    best = {}
    for s in sessions(root):
        req, items = session_items(s)
        for i, _, res in items:
            if res is not None:
                key = (i, bool(req.get("quick")))
                if key not in best or res.get("finished", 0) > best[key].get("finished", 0):
                    best[key] = dict(res, session=os.path.basename(s))
    return best


def _read(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def plot_curves(res):
    """One figure with every curve of a result; reference data as markers."""
    curves = res.get("curves") or {}
    if not curves:
        return None
    groups = {}
    for name, c in curves.items():           # several CL histories of one benchmark go on one axis
        key = name.split(" ")[0] if name.startswith("CL ") else name
        groups.setdefault(key, []).append((name, c))
    n = len(groups)
    ncol = min(2, n)
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(10, 3.4) if n == 1 else (6.2 * ncol, 4.2 * nrow), squeeze=False)
    for ax, (key, items) in zip(axs.ravel(), groups.items()):
        if len(items) == 1 and items[0][1].get("log"):
            _plot_convergence(ax, items[0][1])
            continue
        for name, c in items:
            x, y = np.asarray(c.get("x", []), float), np.asarray(c.get("y", []), float)
            lab = "CiMFlow" if len(items) == 1 else name
            ax.plot(x, y, "-o" if len(x) < 12 else "-", lw=1.6, ms=5, label=lab)
            if c.get("ref_x") is not None and c.get("ref_y") is not None:
                ax.plot(c["ref_x"], c["ref_y"], "s", mfc="none", mec="#d62728", ms=6, label="reference")
            if c.get("log"):
                ax.set_xscale("log"); ax.set_yscale("log")
                if len(x) > 1:                     # first-order slope guide
                    ax.plot(x, y[0] * (x / x[0]) ** -1, "--", c="grey", lw=1, label="order 1")
            ax.set_xlabel(c.get("xlabel", "")); ax.set_ylabel(c.get("ylabel", ""))
        ax.set_title(key.replace("_", " "), fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def _order(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return np.log(y[:-1] / y[1:]) / np.log(x[1:] / x[:-1])


def _plot_convergence(ax, c):
    """Grid-convergence plot: error against an exact solution, lower is better.
    In CiMFlow's Taylor-Green benchmark y is the velocity error and ref_y (if given) the pressure error,
    not reference data."""
    x, y = np.asarray(c["x"], float), np.asarray(c["y"], float)
    series = [("velocity error", y, "#1f77b4", "o")]
    if c.get("ref_y") is not None:
        lab = "pressure error" if "pressure" in c.get("ylabel", "").lower() or len(c["ref_y"]) == len(x) else "reference"
        series.append((lab, np.asarray(c["ref_y"], float), "#d62728", "s"))
    for lab, e, col, mk in series:
        if len(e) > 1:
            lab += f"  (order {', '.join(f'{q:.1f}' for q in _order(x, e))})"
        ax.plot(x, e, "-" + mk, c=col, lw=1.8, ms=6, label=lab)
    allv = np.concatenate([e for _, e, _, _ in series])
    y0 = np.exp(np.mean(np.log(allv[allv > 0]))) if (allv > 0).any() else 1.0
    xm = np.exp(np.mean(np.log(x)))
    xs = np.array([x.min(), x.max()])
    for p_, ls in ((1, "--"), (2, ":")):
        ax.plot(xs, y0 * (xs / xm) ** -p_, ls, c="grey", lw=1.2, label=f"slope of order {p_}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels([f"{int(v)}" for v in x]); ax.minorticks_off()
    ax.set_xlabel(c.get("xlabel", "cells per side N"))
    ax.set_ylabel("relative L2 error vs exact solution")
    ax.set_title("Grid convergence (lower is better; steeper = higher order)", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)


def report_markdown(rows, cimflow_version):
    lines = [f"# CiMFlow {cimflow_version} benchmark report", "",
             f"Generated by CiMFlow Studio on {datetime.datetime.now():%Y-%m-%d %H:%M}.", "",
             "| benchmark | mode | verdict | result | criterion | runtime |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['title']} | {r['mode']} | {'PASS' if r['passed'] else 'FAIL'} | {r['summary']} | "
                     f"{r['criterion']} | {r['runtime']} |")
    lines += ["", "## References", ""] + sorted({f"* {r['reference']}" for r in rows})
    return "\n".join(lines) + "\n"
