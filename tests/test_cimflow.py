"""Quick checks (about a minute on a laptop):  python -m pytest tests   or   python tests/test_cimflow.py"""
import os, sys, tempfile
import numpy as np
import pytest
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from cimflow import Simulation, Domain, Square, Heave, Stationary
from cimflow.masks import body_masks, pressure_matrix
from cimflow.poisson import FastPoisson, SparseLU

SMALL = Domain(-5, 12, -5, 5, n_per_d=8)


def test_masks_symmetric():
    m = body_masks(SMALL, Square())
    assert m.active.sum() == m.active.size - 64            # 8 x 8 solid cells
    assert np.allclose(m.av, m.av[:, ::-1])                 # symmetric about y = 0
    assert np.allclose(m.bv, 1 - m.av)


def test_fast_poisson_equals_lu():
    m = body_masks(SMALL, Square())
    M = pressure_matrix(SMALL, m)
    b = np.random.default_rng(1).standard_normal(M.shape[0]) * m.active.ravel()
    x1 = FastPoisson(M, SMALL.nx, SMALL.ny, SMALL.h, verbose=False).solve(b)
    x2 = SparseLU(M).solve(b)
    assert np.abs(x1 - x2).max() < 1e-9 * np.abs(x2).max()
    assert np.abs(M @ x1 - b).max() < 1e-8 * np.abs(b).max()


def test_divergence_free_and_bc():
    sim = Simulation(SMALL, Square(), Re=100, dt=0.05, motion=Heave(0.1, 0.1), verbose=False)
    sim.step(40)
    d = np.empty(SMALL.shape); sim._fill_div(d)
    assert np.abs(d * sim.act).max() < 1e-8
    assert np.isfinite(sim.forces["CD"]).all()


def test_restart_is_exact():
    a = Simulation(SMALL, Square(), Re=100, dt=0.05, motion=Heave(0.1, 0.1), verbose=False)
    a.step(60)
    with tempfile.TemporaryDirectory() as tmp:
        b = Simulation(SMALL, Square(), Re=100, dt=0.05, motion=Heave(0.1, 0.1), verbose=False)
        b.step(30); b.save(os.path.join(tmp, "r.npz"))
        c = Simulation.load(os.path.join(tmp, "r.npz"), motion=Heave(0.1, 0.1), verbose=False)
        c.step(30)
    assert np.array_equal(a.u, c.u) and np.array_equal(a.v, c.v)
    assert np.allclose(a.forces["CD"], c.forces["CD"], rtol=0, atol=0)


def test_warm_start_state_roundtrip():
    a = Simulation(SMALL, Square(), Re=100, dt=0.05, verbose=False)
    a.step(20); s = a.get_state(); a.step(10)
    b = Simulation(SMALL, Square(), Re=100, dt=0.05, verbose=False)
    b.set_state(s); b.step(10)
    assert np.array_equal(a.u, b.u) and abs(a.t - b.t) < 1e-12


def test_stationary_symmetric_start():
    sim = Simulation(SMALL, Square(), Re=100, dt=0.05, motion=Stationary(), verbose=False)
    sim.step(20)
    assert abs(sim.forces["CL"][-1]) < 1e-8                # no lift before the symmetry breaks


def test_cavity_re100_coarse():
    from cimflow.benchmarks import cavity
    sim, _ = cavity.run(100, n=32, t_max=20, verbose=False)
    c = cavity.compare(sim, 100)
    assert c["u_max"] < 0.03 and c["v_max"] < 0.03


def test_taylor_green_converges():
    from cimflow.benchmarks import taylor_green as tg
    e1, e2 = tg.run(16, 0.25 / 16), tg.run(32, 0.25 / 32)
    assert e2 < 0.6 * e1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok ", name)


# ---------------------------------------------------------------- stretched grid (0.4)
def _box_kick(x, y, c):
    return np.ones_like(x) if c == "u" else 0.3 * np.exp(-((x - 1.5) ** 2 + y ** 2))


def test_stretched_ratio1_equals_uniform():
    from cimflow import StretchedDomain, Boundaries
    box = Boundaries("inflow", "outflow", "slip", "slip")
    d0 = Domain(-4, 8, -3, 3, 10)
    d1 = StretchedDomain(-4, 8, -3, 3, 10, core=(-2, 3, -2, 2), ratio=1.0, h_max=0.1)
    a = Simulation(d0, Square(), Re=100, dt=0.05, bcs=box, init=_box_kick, verbose=False)
    b = Simulation(d1, Square(), Re=100, dt=0.05, bcs=box, init=_box_kick, verbose=False)
    a.run(n_steps=40); b.run(n_steps=40)
    assert np.abs(a.forces["CD"] - b.forces["CD"]).max() < 1e-10
    assert np.abs(a.u - b.u).max() < 1e-10


def test_stretched_solvers_divergence_restart(tmp_path):
    from cimflow import StretchedDomain, Boundaries
    box = Boundaries("inflow", "outflow", "slip", "slip")
    d = StretchedDomain(-6, 10, -5, 5, 10, core=(-1.5, 3, -1.5, 1.5), ratio=1.08, h_max=0.4)
    assert d.nx < 16 * 10 and d.ny < 10 * 10
    a = Simulation(d, Square(), Re=100, dt=0.04, bcs=box, init=_box_kick, verbose=False)
    b = Simulation(d, Square(), Re=100, dt=0.04, bcs=box, init=_box_kick, verbose=False, solver="lu")
    a.run(n_steps=30); b.run(n_steps=30)
    assert np.abs(a.forces["CD"] - b.forces["CD"]).max() < 1e-9
    div = np.empty(d.shape); a._fill_div(div)
    assert np.abs(div).max() < 1e-9
    a.save(tmp_path / "r.npz")
    c = Simulation.load(tmp_path / "r.npz", verbose=False)
    assert isinstance(c.domain, StretchedDomain) and c.domain == d
    a.run(n_steps=5); c.run(n_steps=5)
    assert abs(a.forces["CD"][-1] - c.forces["CD"][-1]) < 1e-10


def test_stretched_body_outside_core_rejected():
    from cimflow import StretchedDomain
    d = StretchedDomain(-6, 10, -5, 5, 10, core=(-0.6, 0.6, -0.6, 0.6), ratio=1.1, h_max=0.4)
    with pytest.raises(ValueError):
        Simulation(d, Square(), Re=100, dt=0.04, verbose=False)
