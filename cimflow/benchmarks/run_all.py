"""Run the CiMFlow benchmark library and print a pass/fail table; writes benchmark_results/
(summary.md, results.json, one figure per benchmark).

    python -m cimflow.benchmarks.run_all              # full settings (about 1.5 h on 4 cores, mostly the squares)
    python -m cimflow.benchmarks.run_all --quick      # coarse settings (a few minutes)
    python -m cimflow.benchmarks.run_all cavity_re100 square_re100     # selected benchmarks
"""
import json
import os
import sys

from .library import list_benchmarks, run


def plot(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    curves = result.curves
    fig, axes = plt.subplots(1, len(curves), figsize=(4.5 * len(curves), 3.8), squeeze=False)
    for ax, (name, c) in zip(axes[0], curves.items()):
        ax.plot(c["x"], c["y"], "-", lw=1.5, label="CiMFlow")
        if "ref_x" in c:
            ax.plot(c["ref_x"], c["ref_y"], "o", mfc="none", label="reference")
        if c.get("log"):
            ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(c.get("xlabel", "")); ax.set_ylabel(c.get("ylabel", "")); ax.set_title(name, fontsize=9)
        ax.legend(fontsize=8)
    fig.suptitle(f"{result.id}: {'PASS' if result.passed else 'FAIL'}", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main(argv):
    quick = "--quick" in argv
    ids = [a for a in argv if not a.startswith("--")] or [b.id for b in list_benchmarks()]
    out = "benchmark_results"
    os.makedirs(out, exist_ok=True)
    titles = {b.id: (b.title, b.criterion) for b in list_benchmarks()}
    results = []
    for i in ids:
        print(f"running {i} ({'quick' if quick else 'full'}) ...", flush=True)
        r = run(i, quick=quick)
        print(f"  {'PASS' if r.passed else 'FAIL'}: {r.summary}  [{r.runtime_s:.0f} s]", flush=True)
        try:
            plot(r, os.path.join(out, f"{i}.png"))
        except ImportError:
            pass
        results.append(r)
    lines = ["| benchmark | result | criterion | pass |", "|---|---|---|---|"]
    lines += [f"| {titles[r.id][0]} | {r.summary} | {titles[r.id][1]} | {'PASS' if r.passed else 'FAIL'} |"
              for r in results]
    txt = "\n".join(lines)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(txt + "\n")
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump([r.to_dict() for r in results], f, indent=1)
    print("\n" + txt)
    return results


if __name__ == "__main__":
    main(sys.argv[1:])
