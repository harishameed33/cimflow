"""CiMFlow benchmark library: ready-made validation cases with published reference data.

    from cimflow import benchmarks as bm
    bm.list_benchmarks()                         # ids, titles, references, criteria
    r = bm.run("cavity_re100", quick=True)       # Result: passed, summary, metrics, table, curves
    python -m cimflow.benchmarks.run_all [--quick] [id ...]   # pass/fail table + figures
"""
from .library import Benchmark, Result, list_benchmarks, get, run, run_all

__all__ = ["Benchmark", "Result", "list_benchmarks", "get", "run", "run_all"]
