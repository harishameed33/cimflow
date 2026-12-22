"""CiMFlow Studio: set up, run and post-process CiMFlow cases in the browser, on your own machine.

    streamlit run app.py
"""
import io
import json
import os
import time
import zipfile

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from studio import __version__ as STUDIO_VERSION
from studio import bench as B
from studio import config as C
from studio import demo
from studio import post as P
from studio import runs as R
from studio.env import ensure_cimflow

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
st.set_page_config(page_title="CiMFlow Studio", page_icon=os.path.join(ASSETS, "logo.png"), layout="wide")
st.logo(os.path.join(ASSETS, "logo_wide.svg"), size="large", icon_image=os.path.join(ASSETS, "logo.svg"))

try:
    cimflow = ensure_cimflow()
    CIMFLOW_VERSION = cimflow.__version__
except ImportError as e:
    st.error(str(e))
    st.stop()

NCPU = demo.THREADS if demo.ON else os.cpu_count() or 1
ss = st.session_state
if demo.ON and "case" not in ss:
    ss.case = C.merged(**C.PRESETS["Quick test: heaving square (a few seconds)"])
ss.setdefault("case", C.merged(**C.PRESETS[next(iter(C.PRESETS))]))
ss.setdefault("case_ver", 0)
if "root" not in ss:
    ss.root = demo.visitor_root() if demo.ON else R.default_output_root()
ss.setdefault("selected_run", None)

STATE_ICON = {"queued": "⏳", "starting": "⚙️", "running": "▶️", "done": "✅", "stopped": "⏹️", "failed": "❌",
              "cancelled": "🚫", "lost": "⚠️"}


# ====================================================================== helpers
def fmt_eta(s):
    if s is None:
        return "–"
    s = int(s)
    return f"{s // 3600}h {s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m {s % 60:02d}s"


def run_label(d):
    if demo.is_example(d):
        return f"📚 Example: {C.load(os.path.join(d, 'case.json'))['name']}"
    st_ = R.status(d)
    return f"{STATE_ICON.get(st_.get('state'), '•')} {os.path.basename(d)}"


def run_picker(key, prefer=None, examples=False):
    runs = R.list_runs(ss.root) + (demo.examples() if examples else [])
    if not runs:
        where = "" if demo.ON else f" in `{ss.root}`"
        st.info(f"No runs yet{where}. Set up a case and press **Start run**.")
        return None
    idx = runs.index(prefer) if prefer in runs else 0
    d = st.selectbox("Run", runs, index=idx, format_func=run_label, key=key)
    ss.selected_run = d
    return d


def thin(df, n=3000):
    return df.iloc[:: max(1, len(df) // n)] if len(df) > n else df


def line_chart(df, x, cols, title, log=False, height=230, names=None):
    names = names or {}
    d = thin(df)[[x] + cols].melt(x, var_name="quantity", value_name="value")
    d["quantity"] = d["quantity"].map(lambda c: names.get(c, c))
    if log:
        d = d[d["value"] > 0]
    y = alt.Y("value:Q", title=None, scale=alt.Scale(type="log") if log else alt.Scale(zero=False))
    return (alt.Chart(d, title=title).mark_line(strokeWidth=1.4)
            .encode(x=alt.X(f"{x}:Q", title="t* = tU/D"), y=y,
                    color=alt.Color("quantity:N", legend=alt.Legend(orient="top", title=None)))
            .properties(height=height).interactive())


def check_case(c):
    return C.check(c) + (demo.check(c) if demo.ON else [])


PRESET_NAMES = [n for n, p in C.PRESETS.items() if not demo.ON or not demo.check(C.merged(**p))]


# ====================================================================== pages
def page_setup():
    st.title("Case set-up")
    st.caption("Non-dimensional: body size D = 1, free stream U = 1, ν = 1/Re, time t* = tU/D, "
               "frequency f* = fD/U.")
    c = ss.case
    top = st.columns([3, 1, 1])
    preset = top[0].selectbox("Start from a preset", ["(keep current settings)"] + PRESET_NAMES)
    if top[1].button("Load preset", width="stretch", disabled=preset.startswith("(")):
        ss.case = C.merged(**C.PRESETS[preset]); ss.case_ver += 1; st.rerun()
    up = top[2].file_uploader("Load case.json", type="json", label_visibility="collapsed")
    if up is not None and st.session_state.get("_last_upload") != up.file_id:
        ss._last_upload = up.file_id
        try:
            ss.case = C.from_upload(json.load(up))
        except ValueError as e:          # also covers broken JSON
            st.error(f"Could not load this case file: {e}")
        else:
            ss.case_ver += 1; st.rerun()

    v = ss.case_ver
    k = lambda name: f"w_{name}_{v}"  # noqa: E731
    c["name"] = st.text_input("Case name", c["name"], key=k("name"))

    t1, t2, t3, t4, t5 = st.tabs(["Body and flow", "Motion", "Domain and grid", "Time and output", "Solver"])
    with t1:
        a, b, cc = st.columns(3)
        c["body_width"] = a.number_input("Body width W/D", 0.1, 10.0, float(c["body_width"]), 0.1, key=k("bw"))
        c["body_height"] = b.number_input("Body height H/D", 0.1, 10.0, float(c["body_height"]), 0.1,
                                          key=k("bh"), help="D is the reference length; 1 x 1 is a square cylinder.")
        c["Re"] = cc.number_input("Reynolds number Re = UD/ν", 1.0, 2000.0, float(c["Re"]), 10.0, key=k("Re"))
        with st.expander("Physical-units helper (D, U, ν → Re and f*)"):
            p1, p2, p3, p4 = st.columns(4)
            Dm = p1.number_input("D [m]", 1e-4, 10.0, 0.01, format="%.4f")
            Um = p2.number_input("U [m/s]", 1e-4, 100.0, 0.3175, format="%.4f")
            nu = p3.number_input("ν [m²/s]", 1e-8, 1e-2, 1.5875e-5, format="%.3e")
            fhz = p4.number_input("Heave f [Hz]", 0.0, 1000.0, 2.0)
            st.write(f"Re = **{Um * Dm / nu:.1f}**, f* = **{fhz * Dm / Um:.4f}**, "
                     f"1 s physical = **{Um / Dm:.2f}** t*, 10 s = **{10 * Um / Dm:.1f}** t*")
            if st.button("Use this Re and f* in the case", help="Copies Re and the heave frequency f* into the "
                                                                "case. The run itself only uses Re and f*."):
                c["Re"] = round(Um * Dm / nu, 4)
                c["frequency"] = round(fhz * Dm / Um, 6)
                c["motion"] = "heave" if fhz > 0 else c["motion"]
                ss.case_ver += 1
                st.rerun()
    with t2:
        c["motion"] = st.radio("Body motion", ["heave", "stationary"], index=0 if c["motion"] == "heave" else 1,
                               horizontal=True, key=k("motion"),
                               format_func=lambda m: {"heave": "Heave  y(t) = A sin(2π f* t + φ)",
                                                      "stationary": "Stationary"}[m])
        a, b, cc = st.columns(3)
        dis = c["motion"] != "heave"
        c["amplitude"] = a.number_input("Amplitude A/D", 0.0, 5.0, float(c["amplitude"]), 0.01, key=k("A"),
                                        disabled=dis)
        c["frequency"] = b.number_input("Frequency f* = fD/U", 0.0, 5.0, float(c["frequency"]), 0.001,
                                        format="%.4f", key=k("f"), disabled=dis)
        c["phase"] = cc.number_input("Phase φ [rad]", -6.3, 6.3, float(c["phase"]), 0.1, key=k("ph"), disabled=dis)
        if not dis:
            if c["frequency"] > 0:
                T = 1.0 / c["frequency"]
                st.caption(f"f* is non-dimensional (f D / U), not Hz. Heave period T* = {T:.2f}, so the run covers "
                           f"{c['t_end'] / T:.1f} cycles. To enter a frequency in Hz, use the physical-units helper "
                           "on the Body and flow tab.")
            if c["frequency"] > 0.5:
                st.warning(f"f* = {c['frequency']:g} is very high. If you meant {c['frequency']:g} Hz, convert it: "
                           "f* = f D / U (for example 2 Hz, D = 0.01 m, U = 0.3175 m/s gives f* = 0.063).")
    with t3:
        a, b, cc, dd, ee = st.columns(5)
        c["x0"] = a.number_input("Inlet x0/D", -200.0, -1.0, float(c["x0"]), 1.0, key=k("x0"))
        c["x1"] = b.number_input("Outlet x1/D", 2.0, 400.0, float(c["x1"]), 1.0, key=k("x1"))
        c["y0"] = cc.number_input("Bottom y0/D", -200.0, -1.0, float(c["y0"]), 1.0, key=k("y0"))
        c["y1"] = dd.number_input("Top y1/D", 1.0, 200.0, float(c["y1"]), 1.0, key=k("y1"))
        c["n_per_d"] = int(ee.selectbox("Cells per D (h = D/N)", [4, 5, 8, 10, 16, 20, 25, 30, 40, 50, 64, 80],
                                        index=[4, 5, 8, 10, 16, 20, 25, 30, 40, 50, 64, 80].index(int(c["n_per_d"]))
                                        if int(c["n_per_d"]) in [4, 5, 8, 10, 16, 20, 25, 30, 40, 50, 64, 80]
                                        else 3, key=k("N")))
    with t4:
        a, b, cc = st.columns(3)
        c["dt"] = a.number_input("Time step dt*", 0.001, 1.0, float(c["dt"]), 0.005, format="%.4f", key=k("dt"))
        c["t_end"] = b.number_input("Run time t*_end", 0.1, 1e5, float(c["t_end"]), 10.0, key=k("tend"))
        c["monitor_every"] = int(cc.number_input("Monitor every N steps", 1, 1000, int(c["monitor_every"]),
                                                 key=k("mon")))
        a, b, cc = st.columns(3)
        c["snap_every"] = a.number_input("Field snapshot every Δt*", 0.01, 1e4, float(c["snap_every"]), 0.5,
                                         key=k("se"))
        c["snap_start"] = b.number_input("Save snapshots from t*", 0.0, 1e5, float(c["snap_start"]), 10.0,
                                         key=k("ss"))
        c["stats_start"] = cc.number_input("Average statistics from t*", 0.0, 1e5, float(c["stats_start"]), 10.0,
                                           key=k("st"), help="Skip the start-up transient.")
    with t5:
        a, b, cc = st.columns(3)
        c["solver"] = a.selectbox("Pressure solver", ["fft", "lu"], index=["fft", "lu"].index(c["solver"]),
                                  key=k("solver"), help="fft: exact fast solver (default). lu: sparse LU.")
        c["precision"] = b.selectbox("Precision", ["float64", "float32"],
                                     index=["float64", "float32"].index(c["precision"]), key=k("prec"))
        if demo.ON:
            c["threads"] = NCPU
            cc.metric("CPU threads", NCPU)
        else:
            c["threads"] = int(cc.number_input(f"CPU threads (0 = all {NCPU})", 0, NCPU,
                                               min(NCPU, int(c["threads"])), key=k("thr")))

    g = C.grid_info(c)
    m = st.columns(6)
    m[0].metric("Grid", f"{g['nx']} × {g['ny']}")
    m[1].metric("Cells", f"{g['cells'] / 1e3:,.0f}k")
    m[2].metric("Time steps", f"{g['n_steps']:,}")
    m[3].metric("CFL (estimate)", f"{g['cfl']:.2f}")
    m[4].metric("ν dt / h²", f"{g['diffusion_number']:.3f}")
    n_snap = demo.n_snapshots(c)
    m[5].metric("Snapshots", f"{n_snap}", help=f"about {n_snap * g['cells'] * 16 / 1e6:,.0f} MB on disk")
    issues = check_case(c)
    for lvl, msg in issues:
        (st.error if lvl == "error" else st.warning)(msg)
    blocked = any(lvl == "error" for lvl, _ in issues)

    if demo.ON:                 # no queue online
        b1, b3, b4 = st.columns([1, 1, 3])
    else:
        b1, b2, b3, b4 = st.columns([1, 1, 1, 2])
    if b1.button("▶ Start run", type="primary", width="stretch", disabled=blocked):
        why = demo.busy(ss.root) if demo.ON else None
        if why:
            st.warning(why)
        else:
            d = R.create_run(ss.root, c)
            R.launch(d)
            ss.selected_run = d
            st.switch_page(PAGES["monitor"])
    if not demo.ON and b2.button("Add to queue", width="stretch", disabled=blocked):
        ss.setdefault("queue", []).append(dict(c))
        st.toast(f"Added '{c['name']}' to the queue ({len(ss.queue)} cases). Start it on the Sweep page.")
    b3.download_button("Save case.json", json.dumps(c, indent=2), f"{R.safe_name(c['name'])}.json",
                       width="stretch")
    show = b4.toggle("Show grid preview", value=True)
    if show and not blocked:
        with st.spinner("Building the grid..."):
            fig, nsolid = P.grid_preview(c)
        st.pyplot(fig, width="stretch")
        st.caption(f"{nsolid} solid cells. The body is fixed on the grid; its heave motion enters through the "
                   "body velocity on its faces (body-fixed frame).")


def page_monitor():
    st.title("Run monitor")
    d = run_picker("mon_run", prefer=ss.selected_run)
    if d is None:
        return
    c = C.load(os.path.join(d, "case.json"))
    st0 = R.status(d)
    live = st0.get("state") in ("queued", "starting", "running")

    @st.fragment(run_every=2.0 if live else None)
    def live_view():
        s = R.status(d)
        state = s.get("state", "?")
        if live and state not in ("queued", "starting", "running"):
            st.rerun()          # finished: refresh the whole page once
        a, b, cc, dd, ee = st.columns([1.2, 1, 1, 1, 1])
        a.metric("Status", f"{STATE_ICON.get(state, '')} {state}")
        b.metric("t*", f"{s.get('t', 0):.1f}", help=f"of {s.get('t_end', c['t_end']):g}")
        cc.metric("Progress", f"{100 * s.get('step', 0) / max(1, s.get('n_steps', 1)):.0f} %",
                  help=f"step {s.get('step', 0):,} of {s.get('n_steps', 0):,}")
        dd.metric("Elapsed", fmt_eta(s.get("elapsed")))
        ee.metric("ETA", fmt_eta(s.get("eta_s")) if state == "running" else "–")
        n = max(1, s.get("n_steps", 1))
        st.progress(min(1.0, s.get("step", 0) / n), text=s.get("message", ""))
        mon = R.read_monitor(d)
        if len(mon) < 2:
            st.info("Waiting for the first monitor values...")
            return
        l, r = st.columns(2)
        l.altair_chart(height=300, altair_chart=line_chart(mon, "t", ["CD"], "Drag coefficient CD"), width="stretch")
        r.altair_chart(height=300, altair_chart=line_chart(mon, "t", ["CL"], "Lift coefficient CL"), width="stretch")
        l, r = st.columns(2)
        l.altair_chart(height=300, altair_chart=line_chart(mon, "t", ["du_max", "du_rms"], "Convergence: change in velocity per step",
                                  log=True, names={"du_max": "max |Δu|", "du_rms": "rms Δu"}),
                       width="stretch")
        r.altair_chart(height=300, altair_chart=line_chart(mon, "t", ["div_max", "div_rms"], "Continuity: divergence of velocity",
                                  log=True, names={"div_max": "max |∇·u|", "div_rms": "rms ∇·u"}),
                       width="stretch")
        snaps = R.snapshots(d)
        if snaps:
            x, y, _ = R.load_grid(d)
            z = np.load(snaps[-1])
            fig = P.contour(x, y, z["vorticity"], c, "vorticity", "RdBu_r", 30, (-3, 3), (-3, min(15, c["x1"])),
                            (-4, 4), title=f"Latest snapshot: vorticity at t* = {float(z['t']):.2f}")
            st.image(P.fig_png(fig, 90), width="stretch")

    live_view()
    a, b, _ = st.columns([1, 1, 4])
    if live and a.button("⏹ Stop run", type="secondary"):
        R.stop(d)
        st.toast("Stop requested. The run saves its results and ends after the current step.")
    if not live and b.button("Open results →", type="primary"):
        ss.selected_run = d
        st.switch_page(PAGES["results"])
    with st.expander("Solver log"):
        p = os.path.join(d, "log.txt")
        st.code(open(p).read()[-4000:] if os.path.exists(p) else "(no log yet)")
    with st.expander("Case settings"):
        st.json(c)


@st.cache_data(show_spinner=False, max_entries=8)
def cached_gif(run_dir, n_snaps, field, cmap, xlim, ylim, fps, lab):
    snaps = R.snapshots(run_dir)
    x, y, _ = R.load_grid(run_dir)
    c = C.load(os.path.join(run_dir, "case.json"))
    return P.animation_gif(snaps, x, y, c, field, cmap, xlim, ylim, fps=fps, lab_frame=lab)


def data_extent(x, y):
    """Domain covered by the saved fields, rounded to 0.5 D (ready-made examples keep only the near field)."""
    r = lambda a: round(float(a) * 2) / 2  # noqa: E731
    return r(x[0]), r(x[-1]), r(y[0]), r(y[-1])


def page_results():
    st.title("Results")
    d = run_picker("res_run", prefer=ss.selected_run, examples=True)
    if d is None:
        return
    c = C.load(os.path.join(d, "case.json"))
    s = R.status(d)
    if s.get("state") in ("running", "starting"):
        st.info("This run is still going: results below are up to the latest saved data.")
    F, mon, snaps = R.read_forces(d), R.read_monitor(d), R.snapshots(d)
    tabs = st.tabs(["Contours", "Animation", "Forces and spectrum", "Statistics", "Downloads"])

    with tabs[0]:
        if not snaps:
            st.info("No field snapshots saved yet.")
        else:
            x, y, _ = R.load_grid(d)
            a, b, cc, dd = st.columns([1.2, 1.2, 1, 1])
            field = a.selectbox("Field", ["vorticity", "u", "v", "p", "speed"], format_func=P.FIELD_LABELS.get)
            cmap = b.selectbox("Colormap", P.COLORMAPS, index=0)
            levels = cc.slider("Levels", 10, 100, 40)
            four = dd.toggle("All four fields", False)
            lines = dd.toggle("Contour lines", False)
            ts = [float(np.load(p)["t"]) for p in snaps] if len(snaps) < 400 else None
            i = st.select_slider("Snapshot (t*)", options=list(range(len(snaps))), value=len(snaps) - 1,
                                 format_func=lambda j: f"{ts[j]:.2f}" if ts else os.path.basename(snaps[j]))
            zx, zy = st.columns(2)
            gx0, gx1, gy0, gy1 = data_extent(x, y)
            xlim = zx.slider("x range / D", gx0, gx1, (max(gx0, -3.0), min(gx1, 15.0)), 0.5)
            ylim = zy.slider("y range / D", gy0, gy1, (max(gy0, -4.0), min(gy1, 4.0)), 0.5)
            z = np.load(snaps[i])
            auto = st.toggle("Automatic colour range", True)
            vlim = None
            if not auto:
                lo, hi = P.color_limits([P.derived(z, field)], field)
                q1, q2 = st.columns(2)
                vlim = (q1.number_input("min", value=float(lo)), q2.number_input("max", value=float(hi)))
            if four:
                import matplotlib.pyplot as plt
                fig, axs = plt.subplots(2, 2, figsize=(13, 6.5))
                for ax, f_ in zip(axs.ravel(), ["u", "v", "p", "vorticity"]):
                    P.contour(x, y, P.derived(z, f_), c, f_, cmap, levels, None, xlim, ylim, ax=ax,
                              title=P.FIELD_LABELS[f_], lines=lines)
                fig.suptitle(f"t* = {float(z['t']):.2f}", fontsize=11)
                fig.tight_layout()
            else:
                fig = P.contour(x, y, P.derived(z, field), c, field, cmap, levels, vlim, xlim, ylim,
                                title=f"{P.FIELD_LABELS[field]}   t* = {float(z['t']):.2f}   "
                                      f"CD = {float(z['CD']):.3f}   CL = {float(z['CL']):.3f}", lines=lines)
            png = P.fig_png(fig, 160)
            st.image(png, width="stretch")
            st.download_button("Download this plot (PNG)", png,
                               f"{os.path.basename(d)}_{'fields' if four else field}_{i}.png", "image/png")

    with tabs[1]:
        if len(snaps) < 2:
            st.info("At least two snapshots are needed for an animation.")
        else:
            a, b, cc, dd = st.columns(4)
            field = a.selectbox("Field ", ["vorticity", "u", "v", "p", "speed"], format_func=P.FIELD_LABELS.get)
            cmap = b.selectbox("Colormap ", P.COLORMAPS, index=0)
            fps = cc.slider("Frames per second", 2, 25, 8)
            lab = dd.toggle("Show body moving (lab frame)", c["motion"] == "heave")
            gx0, gx1, gy0, gy1 = data_extent(*R.load_grid(d)[:2])
            xa, ya = (max(gx0, -3.0), min(gx1, 15.0)), (max(gy0, -4.0), min(gy1, 4.0))
            st.caption(f"{len(snaps)} snapshots (up to 120 frames are used).")
            if st.button("Make animation", type="primary"):
                with st.spinner("Rendering frames..."):
                    ss["gif"] = (d, field, cached_gif(d, len(snaps), field, cmap, xa, ya, fps, lab))
            g = ss.get("gif")
            if g and g[0] == d:
                st.image(g[2], width="stretch")
                st.download_button("Download GIF", g[2], f"{os.path.basename(d)}_{g[1]}.gif", "image/gif")

    with tabs[2]:
        if not len(F):
            st.info("No force history yet.")
        else:
            cols = ["CD", "CL"] + (["Y"] if c["motion"] == "heave" else [])
            st.altair_chart(height=300, altair_chart=line_chart(F[F["t_star"] > 2], "t_star", ["CD", "CD_pressure"], "Drag: total and pressure part (after t* = 2)",
                                       names={"CD": "CD", "CD_pressure": "CD pressure"}), width="stretch")
            st.altair_chart(height=300, altair_chart=line_chart(F, "t_star", [k for k in cols if k != "CD"], "Lift and body displacement",
                                       names={"Y": "y/D"}), width="stretch")
            t0 = st.number_input("Spectrum from t*", 0.0, float(F["t_star"].iloc[-1]),
                                 min(float(c["stats_start"]), float(F["t_star"].iloc[-1]) * 0.5))
            f, A, fpk = P.spectrum(F["t_star"].values, F["CL"].values, t0)
            if len(f):
                sp = pd.DataFrame(dict(f=f, amplitude=A))
                sp = sp[sp.f <= max(1.0, 5 * fpk)]
                ttl = f"CL amplitude spectrum: dominant peak at f* = {fpk:.4f}"
                if c["motion"] == "heave":
                    _, _, fy = P.spectrum(F["t_star"].values, F["Y"].values, t0)
                    ttl += f", body motion at f* = {fy:.4f}"
                ch = alt.Chart(sp, title=ttl).mark_line().encode(
                    x=alt.X("f:Q", title="f* = fD/U"), y=alt.Y("amplitude:Q", title="CL amplitude"))
                rules = [alt.Chart(pd.DataFrame(dict(f=[fpk]))).mark_rule(color="red", strokeDash=[4, 3])
                         .encode(x="f:Q")]
                if c["motion"] == "heave":
                    rules.append(alt.Chart(pd.DataFrame(dict(f=[c["frequency"]]))).mark_rule(color="gray")
                                 .encode(x="f:Q"))
                st.altair_chart(alt.layer(ch, *rules).properties(height=260).interactive(),
                                width="stretch")
                st.caption("Red dashed: dominant CL peak (usually vortex shedding). Grey: the heave frequency f* you entered. "
                           "At small amplitudes the shedding peak is larger than the heave peak.")
            else:
                st.info("Too few samples after that time for a spectrum.")

    with tabs[3]:
        rows = P.stats(F, mon, c, s.get("elapsed"))
        st.table(pd.DataFrame(rows, columns=["Quantity", "Value"]).set_index("Quantity"))
        g = C.grid_info(c)
        st.caption(f"Grid {g['nx']} × {g['ny']} (h = D/{c['n_per_d']}), dt* = {c['dt']}, Re = {c['Re']:g}, "
                   f"CiMFlow {CIMFLOW_VERSION}.")

    with tabs[4]:
        a, b, cc = st.columns(3)
        for col, fn, mime in ((a, "forces.csv", "text/csv"), (b, "monitor.csv", "text/csv"),
                              (cc, "case.json", "application/json")):
            p = os.path.join(d, fn)
            if os.path.exists(p):
                col.download_button(f"Download {fn}", open(p, "rb").read(), f"{os.path.basename(d)}_{fn}", mime,
                                    width="stretch")
        with_fields = st.toggle("Include field snapshots and restart file in the zip", False)
        if st.button("Prepare zip of this run"):
            b_ = io.BytesIO()
            with zipfile.ZipFile(b_, "w", zipfile.ZIP_DEFLATED) as zf:
                for root, _, files in os.walk(d):
                    for f_ in files:
                        p = os.path.join(root, f_)
                        if not with_fields and ("fields" in os.path.relpath(p, d).split(os.sep) or
                                                f_ == "restart.npz"):
                            continue
                        zf.write(p, os.path.relpath(p, os.path.dirname(d)))
            st.download_button("Download zip", b_.getvalue(), f"{os.path.basename(d)}.zip", "application/zip")
        st.caption("Online runs are temporary: download what you want to keep." if demo.ON
                   else f"Run folder on this computer: `{d}`")


def page_sweep():
    st.title("Parameter sweep and queue")
    st.caption("Build several cases from the current set-up, run them a few at a time on your cores, "
               "and compare the results in one table.")
    base = ss.case
    a, b = st.columns([1.3, 2])
    param = a.selectbox("Parameter to vary", list(C.SWEEP_PARAMS), format_func=lambda p: C.SWEEP_PARAMS[p][0])
    typ = C.SWEEP_PARAMS[param][1]
    txt = b.text_input("Values (comma separated)", ", ".join(
        {"Re": ["100", "150", "200"], "amplitude": ["0.05", "0.1", "0.2"], "frequency": ["0.05", "0.063", "0.08"],
         "n_per_d": ["10", "20"], "dt": ["0.05", "0.025"], "body_height": ["0.5", "1", "2"]}[param]))
    try:
        vals = [typ(float(t)) for t in txt.replace(";", ",").split(",") if t.strip()]
    except ValueError:
        st.error("Values must be numbers separated by commas."); vals = []
    a, b, cc = st.columns(3)
    par = a.number_input("Cases at the same time", 1, max(1, NCPU), min(2, NCPU))
    thr = max(1, NCPU // par)
    b.metric("Threads per case", thr)
    cc.metric("Base case", base["name"])
    cases = [dict(base, **{param: v, "name": f"{base['name']}_{param}{v:g}", "threads": thr, "sweep_param": param})
             for v in vals]
    cases += [dict(q, threads=thr) for q in ss.get("queue", [])]
    if cases:
        tbl = pd.DataFrame([{"name": q["name"], "Re": q["Re"], "A/D": q["amplitude"], "f*": q["frequency"],
                             "N per D": q["n_per_d"], "dt*": q["dt"], "t*_end": q["t_end"],
                             "cells": C.grid_info(q)["cells"],
                             "problems": "; ".join(m for l_, m in C.check(q) if l_ == "error")} for q in cases])
        st.dataframe(tbl, hide_index=True, width="stretch")
    if ss.get("queue"):
        if st.button(f"Clear the {len(ss.queue)} case(s) added from Set-up"):
            ss.queue = []; st.rerun()
    bad = any(any(l_ == "error" for l_, _ in C.check(q)) for q in cases)
    if st.button(f"▶ Start {len(cases)} cases", type="primary", disabled=not cases or bad):
        batch = f"sweep_{param}_{time.strftime('%H%M%S')}"
        dirs = [R.create_run(ss.root, q, batch=batch) for q in cases]
        R.launch_queue(dirs, par, ss.root)
        ss.queue = []
        st.toast(f"Started a queue of {len(dirs)} cases.")
        time.sleep(0.5); st.rerun()

    st.subheader("All runs")
    runs = R.list_runs(ss.root)

    @st.fragment(run_every=3.0)
    def table():
        rows = []
        for d in runs:
            q = C.load(os.path.join(d, "case.json")); s = R.status(d)
            rows.append(dict(run=os.path.basename(d), state=f"{STATE_ICON.get(s.get('state'), '')} {s.get('state')}",
                             progress=min(1.0, s.get("step", 0) / max(1, s.get("n_steps", 1))),
                             ETA=fmt_eta(s.get("eta_s")) if s.get("state") == "running" else "",
                             batch=q.get("batch") or "", Re=q["Re"], A=q["amplitude"], f=q["frequency"],
                             N=q["n_per_d"]))
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                         column_config={"progress": st.column_config.ProgressColumn("progress", min_value=0,
                                                                                    max_value=1)})
        else:
            st.info("No runs yet.")

    table()
    active = [d for d in runs if R.status(d).get("state") in ("queued", "starting", "running")]
    if active and st.button(f"⏹ Stop / cancel all {len(active)} active runs"):
        for d in active:
            R.stop(d)
        st.toast("Stop requested.")

    st.subheader("Compare a sweep")
    batches = sorted({C.load(os.path.join(d, "case.json")).get("batch") for d in runs} - {None}, reverse=True)
    if not batches:
        st.info("Start a sweep to compare its cases here.")
        return
    bsel = st.selectbox("Sweep", batches)
    rows = []
    for d in runs:
        q = C.load(os.path.join(d, "case.json"))
        if q.get("batch") != bsel:
            continue
        F = R.read_forces(d)
        r = dict(run=os.path.basename(d), state=R.status(d).get("state"), Re=q["Re"], A=q["amplitude"],
                 f=q["frequency"], N=q["n_per_d"], dt=q["dt"], H=q["body_height"])
        for k_, v_ in P.stats(F, pd.DataFrame(), q):
            if k_ in ("Mean CD", "CL rms", "Shedding frequency f* (dominant CL peak)", "CL amplitude at heave f*",
                      "CD rms (fluctuation)"):
                r[k_.replace(" (dominant CL peak)", "")] = float(v_)
        rows.append(r)
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, width="stretch")
    st.download_button("Download comparison (CSV)", df.to_csv(index=False), f"{bsel}.csv", "text/csv")
    pcol = next((C.load(os.path.join(d, "case.json")).get("sweep_param") for d in runs
                 if C.load(os.path.join(d, "case.json")).get("batch") == bsel), None)
    key = {"Re": "Re", "amplitude": "A", "frequency": "f", "n_per_d": "N", "dt": "dt", "body_height": "H"}.get(pcol)
    if key and "Mean CD" in df and len(df) > 1:
        m = df.melt(key, ["Mean CD", "CL rms"], "quantity", "value").dropna()
        st.altair_chart(alt.Chart(m).mark_line(point=True).encode(x=f"{key}:Q", y="value:Q", color="quantity:N")
                        .properties(height=260), width="stretch")


def page_bench():
    st.title("Benchmarks and verification")
    st.caption("CiMFlow's built-in benchmark library: each case is checked against published reference data with "
               "a pass/fail criterion fixed in advance. Runs go on in the background."
               + (" The square-cylinder benchmark takes too long for this server; its result is in the "
                  "[validation report](https://github.com/harishameed33/cimflow/blob/main/validation/VALIDATION.md)."
                  if demo.ON else ""))
    try:
        from cimflow import benchmarks as bm
    except ImportError:
        st.error(f"This needs CiMFlow 0.2 or newer (found {CIMFLOW_VERSION}). Install the new version with pip.")
        return
    lib = [b_ for b_ in bm.list_benchmarks() if not demo.ON or b_.id in demo.BENCHMARKS]
    latest = B.latest_results(ss.root)

    st.subheader("Library")
    rows = []
    for b_ in lib:
        q, f = latest.get((b_.id, True)), latest.get((b_.id, False))
        last = f or q
        rows.append({"run": False, "benchmark": b_.title, "type": b_.category, "criterion": b_.criterion,
                     "quick": b_.quick_time, "full": b_.full_time,
                     "last result": ("—" if not last else
                                     f"{'✅' if last['passed'] else '❌'} {'full' if f else 'quick'}"),
                     "id": b_.id})
    edited = st.data_editor(pd.DataFrame(rows), hide_index=True, width="stretch", key="bench_pick",
                            disabled=[c for c in rows[0] if c != "run"], column_order=[
                                "run", "benchmark", "type", "criterion", "quick", "full", "last result"],
                            column_config={"run": st.column_config.CheckboxColumn("run", width="small")})
    pick = [r_["id"] for r_ in edited.to_dict("records") if r_["run"]]
    a, b, cc = st.columns([1.2, 1, 3])
    quick = a.toggle("Quick mode (coarse grids)", True, disabled=demo.ON,
                     help="Quick: seconds to a few minutes. Full: the settings the criteria were set for "
                          "(the square cylinder takes about 30 min).")
    if b.button(f"▶ Run {len(pick) or ''} selected".replace("  ", " "), type="primary", disabled=not pick):
        why = demo.busy(ss.root) if demo.ON else None
        if why:
            st.warning(why)
        else:
            ss.bench_session = B.start(ss.root, pick, quick)
            st.toast(f"Started {len(pick)} benchmark(s).")
            time.sleep(0.5); st.rerun()
    with st.expander("What each benchmark checks"):
        for b_ in lib:
            st.markdown(f"**{b_.title}** ({b_.category}). {b_.description}  \n*Criterion:* {b_.criterion}.  "
                        f"\n*Reference:* {b_.reference}")

    sess = B.sessions(ss.root)
    if not sess:
        st.info("No benchmark runs yet. Tick some benchmarks above and press Run.")
        return
    st.subheader("Runs")
    sdir = st.selectbox("Benchmark run", sess, index=sess.index(ss.get("bench_session")) if ss.get(
        "bench_session") in sess else 0, format_func=lambda p: os.path.basename(p).replace("_", " · "))
    req0, items0 = B.session_items(sdir)
    active = any(s_.get("state") in ("queued", "running") for _, s_, _ in items0)
    icons = {"queued": "⏳", "running": "▶️", "passed": "✅", "failed": "❌", "error": "⚠️", "cancelled": "🚫",
             "lost": "⚠️"}

    @st.fragment(run_every=2.0 if active else None)
    def progress_view():
        req, items = B.session_items(sdir)
        if active and not any(s_.get("state") in ("queued", "running") for _, s_, _ in items):
            st.rerun()
        for i, s_, _ in items:
            state = s_.get("state", "?")
            c1, c2 = st.columns([1.3, 3])
            c1.markdown(f"{icons.get(state, '•')} **{bm.get(i).title}**  \n{state}"
                        + (f", {fmt_eta(s_.get('elapsed'))}" if s_.get("elapsed") else ""))
            c2.progress(min(1.0, float(s_.get("fraction", 0))), text=s_.get("message", "")[:160])

    progress_view()
    if active and st.button("⏹ Stop after the current benchmark"):
        B.stop(sdir); st.toast("Benchmarks not yet started will be skipped.")

    done = [(i, res) for i, _, res in items0 if res]
    if not done:
        return
    st.subheader("Results")
    tbl, rep = [], []
    for i, res in done:
        b_ = bm.get(i)
        tbl.append({"benchmark": b_.title, "verdict": "✅ PASS" if res["passed"] else "❌ FAIL",
                    "result": res["summary"], "criterion": b_.criterion,
                    "runtime": fmt_eta(res.get("runtime_s"))})
        rep.append(dict(title=b_.title, mode="quick" if res.get("quick") else "full", passed=res["passed"],
                        summary=res["summary"], criterion=b_.criterion, runtime=fmt_eta(res.get("runtime_s")),
                        reference=b_.reference))
    st.dataframe(pd.DataFrame(tbl), hide_index=True, width="stretch")
    n_pass = sum(r_["passed"] for r_ in rep)
    st.caption(f"{n_pass} of {len(rep)} passed · {'quick' if req0.get('quick') else 'full'} mode · "
               f"CiMFlow {done[0][1].get('cimflow_version', CIMFLOW_VERSION)}")
    d1, d2, _ = st.columns([1, 1, 3])
    d1.download_button("Download report (Markdown)", B.report_markdown(rep, CIMFLOW_VERSION),
                       f"cimflow_benchmarks_{os.path.basename(sdir)}.md", "text/markdown")
    d2.download_button("Download results (JSON)", json.dumps([r for _, r in done], indent=1),
                       f"cimflow_benchmarks_{os.path.basename(sdir)}.json", "application/json")
    for i, res in done:
        b_ = bm.get(i)
        with st.expander(f"{'✅' if res['passed'] else '❌'} {b_.title}", expanded=len(done) == 1):
            st.markdown(f"**{res['summary']}**  \n*Criterion:* {b_.criterion}.  \n*Reference:* {b_.reference}")
            fig = B.plot_curves(res)
            if fig is not None:
                st.image(P.fig_png(fig, 130), width="stretch")
            if res.get("table"):
                st.dataframe(pd.DataFrame(res["table"]), hide_index=True, width="stretch")
            if res.get("metrics"):
                st.json(res["metrics"], expanded=False)


def page_welcome():
    st.title("CiMFlow Studio: online demo")
    st.markdown("**CiMFlow** is an open 2-D flow solver written in Python by [CiMNor](https://cimnor.org). "
                "Set up flow past a square or rectangle, run it here and explore the wake, with nothing to install.")
    a, b, cc = st.columns(3)
    if a.button("🛠️ Set up and run a case", type="primary", width="stretch"):
        st.switch_page(PAGES["setup"])
    if b.button("🖼️ Explore ready-made results", width="stretch"):
        ss.selected_run = demo.examples()[0] if demo.examples() else None
        st.switch_page(PAGES["results"])
    if cc.button("✔️ Run a benchmark", width="stretch"):
        st.switch_page(PAGES["bench"])
    gif = os.path.join(demo.EXAMPLES, "welcome.gif")
    if os.path.exists(gif):
        st.image(gif, width="stretch", caption="Vortex shedding behind a stationary square cylinder at Re = 100, "
                                               "computed with CiMFlow (D/20 grid).")
    st.info(f"This is a small free server shared by all visitors. One case runs at a time, with up to "
            f"{demo.MAX_CELLS // 1000}k cells and {demo.MAX_WALL_S // 60} minutes. These coarse grids show how the "
            "solver works; they are not converged results. Your runs are private and temporary, so download what you "
            "want to keep before you close or reload the page.")
    st.markdown("Validated so far: Taylor–Green vortex, lid-driven cavity (Re 100 to 1000) and the stationary square "
                "cylinder at Re 100. For larger grids and sweeps, run Studio on your own computer: see the "
                "[code and instructions on GitHub](https://github.com/harishameed33/cimflow).")


PAGES = {
    "setup": st.Page(page_setup, title="Case set-up", icon="🛠️", default=not demo.ON,
                     url_path="setup" if demo.ON else None),
    "monitor": st.Page(page_monitor, title="Run monitor", icon="📈", url_path="monitor"),
    "results": st.Page(page_results, title="Results", icon="🖼️", url_path="results"),
    "bench": st.Page(page_bench, title="Benchmarks", icon="✔️", url_path="benchmarks"),
}
if demo.ON:
    PAGES["welcome"] = st.Page(page_welcome, title="Welcome", icon="👋", default=True)
else:
    PAGES["sweep"] = st.Page(page_sweep, title="Sweep and queue", icon="🗂️", url_path="sweep")

with st.sidebar:
    st.markdown("## CiMFlow Studio")
    if demo.ON:
        st.caption(f"Online demo · Studio {STUDIO_VERSION} · CiMFlow {CIMFLOW_VERSION}")
    else:
        st.caption(f"Studio {STUDIO_VERSION} · CiMFlow {CIMFLOW_VERSION} · {NCPU} CPU cores · runs locally")
        root = st.text_input("Output folder", ss.root, help="Every run gets its own sub-folder here.")
        if root != ss.root:
            ss.root = root

nav = st.navigation({"Workflow": [PAGES[k] for k in ("welcome", "setup", "monitor", "results", "sweep") if k in PAGES],
                     "Verification": [PAGES["bench"]]})
with st.sidebar:
    st.divider()
    st.caption("© 2026 CiMNor · MIT License · [Code on GitHub](https://github.com/harishameed33/cimflow)")
nav.run()
