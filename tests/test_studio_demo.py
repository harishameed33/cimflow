"""Checks of Studio's case files and of the online-demo limits and slot."""
import os
import subprocess
import sys
import time

import numpy as np
import pytest

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "studio_app"))
sys.path.insert(0, APP)
pytest.importorskip("matplotlib")
pytest.importorskip("pandas")
from studio import config as C, demo, runs  # noqa: E402

QUICK = "Quick test: heaving square (a few seconds)"


@pytest.fixture
def online(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "ON", True)
    monkeypatch.setattr(demo, "ROOT", str(tmp_path))
    monkeypatch.setattr(demo, "SLOT", str(tmp_path / "slot.lock"))


def test_limits():
    assert demo.check(C.merged(**C.PRESETS[QUICK])) == []
    full = C.merged(**C.PRESETS["Heaving square, Re 200 (full domain, D/20)"])
    assert len(demo.check(full)) >= 2
    assert any("snapshots" in m for _, m in demo.check(C.merged(snap_every=0.01)))


def test_upload_is_checked():
    assert C.from_upload({"Re": 150, "unknown": "x"})["Re"] == 150.0
    assert "unknown" not in C.from_upload({"unknown": 1})
    for bad in ([], {"Re": "100"}, {"Re": float("nan")}, {"dt": -1}, {"solver": "x"}, {"n_per_d": 7}, {"Re": True},
                {"snap_every": 0}):
        with pytest.raises(ValueError):
            C.from_upload(bad)


def test_visitors_are_separate_and_cleaned_up(online):
    a, b = demo.visitor_root(), demo.visitor_root()
    assert a != b
    runs.create_run(a, C.merged(**C.PRESETS[QUICK]))
    assert runs.list_runs(b) == []
    assert "already" in demo.busy(a) and demo.busy(b) is None
    demo.cleanup(now=time.time() + demo.KEEP_S + 60)
    assert not os.path.exists(a)


def test_busy_when_many_runs(online):
    for _ in range(demo.MAX_WAITING):
        runs.create_run(demo.visitor_root(), C.merged(**C.PRESETS[QUICK]))
    assert "busy" in demo.busy(demo.visitor_root())


@pytest.mark.skipif(os.name == "nt", reason="the demo runs on Linux")
def test_slot_is_exclusive_and_freed_when_a_process_dies(online):
    held = subprocess.Popen([sys.executable, "-c", "import fcntl,sys,time\nf=open(sys.argv[1],'w')\n"
                             "fcntl.flock(f, fcntl.LOCK_EX)\nprint('ok', flush=True)\ntime.sleep(60)", demo.SLOT],
                            stdout=subprocess.PIPE)
    held.stdout.readline()
    waits = []
    assert demo.wait_for_slot(lambda: waits.append(1), lambda: len(waits) >= 2, poll=0.01) is None
    held.kill()
    held.wait()
    slot = demo.wait_for_slot(lambda: None, lambda: False, poll=0.01)
    assert slot is not None
    slot.close()


def test_stationary_case_starts_shedding():
    c = C.merged(motion="stationary", Re=100.0, x0=-5.0, x1=12.0, y0=-5.0, y1=5.0, n_per_d=8, threads=2)
    sim = C.build_simulation(c)
    sim.step(20)
    assert np.abs(sim.forces["CL"]).max() > 1e-3        # disturbed on purpose, else the wake stays symmetric


def test_spectrum_peak_is_finer_than_one_bin():
    from studio import post
    t = np.arange(0, 50, 0.05)
    for f0 in (0.140, 0.146, 0.153, 0.163):
        assert abs(post.spectrum(t, np.sin(2 * np.pi * f0 * t), 0.0)[2] - f0) < 0.002      # bins are 0.02 apart
