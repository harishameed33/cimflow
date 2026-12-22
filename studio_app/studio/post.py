"""Post-processing: grid preview, contour plots, animations, spectra and statistics."""
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle as RectPatch  # noqa: E402

FIELD_LABELS = {"vorticity": "Vorticity  ω D/U", "u": "Streamwise velocity  u/U",
                "v": "Transverse velocity  v/U", "p": "Pressure  p/(ρU²)", "speed": "Speed  |U|/U"}
COLORMAPS = ["jet", "RdBu_r", "coolwarm", "turbo", "viridis", "plasma", "seismic", "bwr", "magma", "cividis"]
SYMMETRIC = {"vorticity", "v", "p"}


def _body(ax, c, **kw):
    w, hgt = c["body_width"], c["body_height"]
    ax.add_patch(RectPatch((-w / 2, -hgt / 2), w, hgt, **kw))


# ------------------------------------------------------------------ grid preview
def grid_preview(c, compat=None):
    from .env import ensure_cimflow
    ensure_cimflow()
    from cimflow import Domain, Rectangle
    from cimflow.masks import body_masks
    d = Domain(c["x0"], c["x1"], c["y0"], c["y1"], int(c["n_per_d"]))
    m = body_masks(d, Rectangle(c["body_width"], c["body_height"]), compat=compat)
    h = d.h
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1.5, 1]))
    # full domain
    a1.add_patch(RectPatch((d.x0, d.y0), d.x1 - d.x0, d.y1 - d.y0, fc="#eef4fb", ec="k", lw=1.2))
    step = max(1, d.nx // 60)
    for i in range(0, d.nx + 1, step):
        a1.plot([d.x0 + i * h] * 2, [d.y0, d.y1], c="#9fb6cf", lw=0.4)
    for j in range(0, d.ny + 1, step):
        a1.plot([d.x0, d.x1], [d.y0 + j * h] * 2, c="#9fb6cf", lw=0.4)
    _body(a1, c, fc="#333", ec="k")
    a1.annotate("inlet  u = U", (d.x0, 0), xytext=(4, 0), textcoords="offset points", rotation=90, va="center",
                fontsize=9)
    a1.annotate("outlet  p = 0", (d.x1, 0), xytext=(-14, 0), textcoords="offset points", rotation=90,
                va="center", fontsize=9)
    a1.text((d.x0 + d.x1) / 2, d.y1, "far field (free stream)", ha="center", va="bottom", fontsize=9)
    a1.set_title(f"Domain {d.x1 - d.x0:g} D × {d.y1 - d.y0:g} D, grid {d.nx} × {d.ny} "
                 f"({d.nx * d.ny / 1e3:.0f}k cells), lines drawn every {step} cells", fontsize=10)
    a1.set_aspect("equal"); a1.set_xlim(d.x0 - 1, d.x1 + 1); a1.set_ylim(d.y0 - 1, d.y1 + 1.5)
    a1.set_xlabel("x / D"); a1.set_ylabel("y / D")
    # zoom near the body: solid cells and smooth face weights
    zx = max(c["body_width"], c["body_height"]) * 0.5 + 0.6
    xc, yc = d.x_centres(), d.y_centres()
    ii = np.where(np.abs(xc) < zx + h)[0]; jj = np.where(np.abs(yc) < zx + h)[0]
    solid = m.active[np.ix_(ii, jj)] == 0
    X, Y = np.meshgrid(xc[ii], yc[jj], indexing="ij")
    for xs, ys in zip(X[solid], Y[solid]):
        a2.add_patch(RectPatch((xs - h / 2, ys - h / 2), h, h, fc="#9aa7b5", ec="none"))
    for x in np.arange(xc[ii[0]] - h / 2, xc[ii[-1]] + h, h):
        a2.plot([x, x], [yc[jj[0]] - h / 2, yc[jj[-1]] + h / 2], c="#7a8ea6", lw=0.5)
    for y in np.arange(yc[jj[0]] - h / 2, yc[jj[-1]] + h, h):
        a2.plot([xc[ii[0]] - h / 2, xc[ii[-1]] + h / 2], [y, y], c="#7a8ea6", lw=0.5)
    _body(a2, c, fill=False, ec="red", lw=1.5)
    a2.set_aspect("equal"); a2.set_xlim(-zx, zx); a2.set_ylim(-zx, zx)
    a2.set_title(f"Near the body: h = D/{d.n_per_d}, grey = solid cells, red = body outline",
                 fontsize=10)
    a2.set_xlabel("x / D")
    fig.tight_layout()
    return fig, int((m.active == 0).sum())


# ------------------------------------------------------------------ fields
def derived(z, field):
    if field == "speed":
        return np.sqrt(z["u"] ** 2 + z["v"] ** 2)
    return z[field]


def color_limits(arrs, field, pct=99.0):
    vals = np.concatenate([a[np.isfinite(a)].ravel()[::7] for a in arrs])
    if field in SYMMETRIC:
        v = np.percentile(np.abs(vals), pct)
        return -v, v
    if field == "u":
        return float(np.percentile(vals, 100 - pct)), float(np.percentile(vals, pct))
    return float(np.percentile(vals, 100 - pct)), float(np.percentile(vals, pct))


def contour(x, y, a, c, field, cmap="jet", levels=40, vlim=None, xlim=None, ylim=None, title=None,
            body_y=0.0, ax=None, colorbar=True, lines=False):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(10, 4.2))
    else:
        fig = ax.figure
    vmin, vmax = vlim if vlim else color_limits([a], field)
    xs = slice(None) if xlim is None else (x >= xlim[0] - 0.1) & (x <= xlim[1] + 0.1)
    ys = slice(None) if ylim is None else (y >= ylim[0] - 0.1) & (y <= ylim[1] + 0.1)
    A = np.clip(a[np.ix_(np.atleast_1d(np.arange(len(y))[ys]), np.atleast_1d(np.arange(len(x))[xs]))],
                vmin, vmax)
    lev = np.linspace(vmin, vmax, int(levels) + 1)
    cs = ax.contourf(x[xs], y[ys] + body_y, A, levels=lev, cmap=cmap, extend="both")
    if lines:
        ax.contour(x[xs], y[ys] + body_y, A, levels=lev[::4], colors="k", linewidths=0.3)
    _body_at(ax, c, body_y)
    ax.set_aspect("equal")
    if xlim:
        ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(ylim[0] + body_y * 0, ylim[1])
    ax.set_xlabel("x / D"); ax.set_ylabel("y / D")
    if title:
        ax.set_title(title, fontsize=10)
    if colorbar:
        fig.colorbar(cs, ax=ax, label=FIELD_LABELS.get(field, field), shrink=0.9, pad=0.02)
    if own:
        fig.tight_layout()
    return fig


def _body_at(ax, c, y):
    w, hgt = c["body_width"], c["body_height"]
    ax.add_patch(RectPatch((-w / 2, -hgt / 2 + y), w, hgt, fc="#555", ec="k", zorder=5))


def fig_png(fig, dpi=150):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return b.getvalue()


def animation_gif(snaps, x, y, c, field, cmap, xlim, ylim, levels=30, fps=8, max_frames=120, lab_frame=False):
    """Animated GIF of one field over the snapshots (fixed colour scale)."""
    from PIL import Image
    if len(snaps) > max_frames:
        snaps = [snaps[int(i)] for i in np.linspace(0, len(snaps) - 1, max_frames)]
    zs = [np.load(s) for s in snaps]
    arrs = [derived(z, field) for z in zs]
    vlim = color_limits(arrs[:: max(1, len(arrs) // 10)], field)
    frames = []
    for z, a in zip(zs, arrs):
        fig, ax = plt.subplots(figsize=(8, 3.6), dpi=90)
        contour(x, y, a, c, field, cmap, levels, vlim, xlim, ylim, ax=ax,
                title=f"{FIELD_LABELS.get(field, field)}   t* = {float(z['t']):.2f}   CL = {float(z['CL']):.3f}",
                body_y=float(z["Y"]) if lab_frame else 0.0)
        fig.tight_layout()
        b = io.BytesIO()
        fig.savefig(b, format="png")
        plt.close(fig)
        frames.append(Image.open(io.BytesIO(b.getvalue())).convert("P", palette=Image.ADAPTIVE, colors=200))
    out = io.BytesIO()
    frames[0].save(out, format="GIF", save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
    return out.getvalue()


# ------------------------------------------------------------------ signals
def spectrum(t, s, t_start):
    k = t >= t_start
    t, s = t[k], s[k]
    if len(t) < 16:
        return np.array([]), np.array([]), np.nan
    s = s - s.mean()
    w = np.hanning(len(s))
    dt = float(np.median(np.diff(t)))
    A = np.abs(np.fft.rfft(s * w)) * 2 / w.sum()
    f = np.fft.rfftfreq(len(s), dt)
    i = np.argmax(A[1:]) + 1 if len(A) > 1 else 0
    fpk = float(f[i])
    if 1 <= i < len(A) - 1 and min(A[i - 1], A[i + 1]) > 0:   # parabola through the peak: finer than one bin
        l, m, r = np.log(A[i - 1:i + 2])
        if l - 2 * m + r < 0:
            fpk += 0.5 * (l - r) / (l - 2 * m + r) * float(f[1])
    return f, A, fpk


def stats(F, mon, c, wall_s=None):
    t0 = c.get("stats_start", 0.0)
    rows = []
    if len(F):
        k = F["t_star"] >= t0
        if k.sum() < 5:
            k = F["t_star"] >= F["t_star"].iloc[-1] * 0.5
            rows.append(("Note", f"statistics from t* = {F['t_star'][k].iloc[0]:.1f} (run shorter than chosen start)"))
        cd, cl = F["CD"][k].values, F["CL"][k].values
        ts0 = F["t_star"][k].iloc[0]
        fcl_f, fcl_a, fcl = spectrum(F["t_star"].values, F["CL"].values, ts0)
        rows += [("Mean CD", f"{cd.mean():.4f}"), ("CD rms (fluctuation)", f"{cd.std():.4f}"),
                 ("Mean CL", f"{cl.mean():.4f}"), ("CL rms", f"{np.sqrt(np.mean(cl ** 2)):.4f}"),
                 ("CL amplitude (max-min)/2", f"{(cl.max() - cl.min()) / 2:.4f}"),
                 ("Shedding frequency f* (dominant CL peak)", f"{fcl:.4f}"),
                 ("Pressure part of mean CD", f"{F['CD_pressure'][k].mean():.4f}"),
                 ("Averaging window t*", f"{F['t_star'][k].iloc[0]:.1f} to {F['t_star'].iloc[-1]:.1f}")]
        if c.get("motion") == "heave" and c.get("frequency"):
            _, _, fy = spectrum(F["t_star"].values, F["Y"].values, ts0)
            rows.append(("Heave frequency f* (input)", f"{c['frequency']:.4f}"))
            rows.append(("Heave frequency f* (measured from body motion)", f"{fy:.4f}"))
            if len(fcl_f):
                j = np.abs(fcl_f - c["frequency"]) <= 1.5 * (fcl_f[1] - fcl_f[0])
                rows.append(("CL amplitude at heave f*", f"{fcl_a[j].max():.4f}" if j.any() else "n/a"))
    if len(mon):
        rows += [("Max divergence (last monitor)", f"{mon['div_max'].iloc[-1]:.2e}"),
                 ("Max |Δu| per step (last)", f"{mon['du_max'].iloc[-1]:.2e}"),
                 ("Max CFL seen", f"{mon['cfl'].max():.3f}")]
    if wall_s:
        rows.append(("Wall time", f"{wall_s / 60:.1f} min"))
    return rows
