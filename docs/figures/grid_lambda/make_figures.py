"""Figures of docs/grid_lambda_scan.rst: rema grid-lambda on the DR11 south domain
(dr11/south/rema/rema_dr11_v0.2.0_grid_lambda), the richness λ at fixed positions and redshifts.

    python docs/figures/grid_lambda/make_figures.py [GRID_DIR]

Default GRID_DIR: $REMA_DATA/rema_dr11_v0.2.0_grid_lambda, REMA_DATA = ~/data/legacysurvey/dr11/south/rema.
Also reads rema_dr11_v0.2.0_randoms/zvlim_dr11.fits (depth) and rema_dr11_v0.2.0/clusters_dr11*.fits
(production clusters and members). Writes PNGs next to this script.
"""

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import fitsio
import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("REMA_DATA", Path.home() / "data/legacysurvey/dr11/south/rema"))
GRID = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "rema_dr11_v0.2.0_grid_lambda"
FILES = ["grid_l64_128.fits", "grid_l256.fits", "grid_l512.fits", "grid_l1024.fits"]
CMAP = plt.get_cmap("Reds")
LAM_MAX = 40.0  # top of the colour scale (3D map)
WEDGE_MAX = 6.0  # top of the colour scale (wedges)
HALF = 0.5  # half-width in Dec of a wedge strip (deg)
SPAN = 60.0  # RA extent of a wedge (deg)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def load_grid():
    ra, dec, pix, lam = [], [], [], []
    for f in FILES:
        g = fitsio.read(GRID / f, "GRID", columns=["PIX", "RA", "DEC", "SCANNED", "LAMBDA_STEPS"])
        g = g[g["SCANNED"]]
        ra.append(g["RA"]), dec.append(g["DEC"]), pix.append(g["PIX"])
        lam.append(np.clip(g["LAMBDA_STEPS"], 0, None).astype(np.float32))
        print(f, len(g), flush=True)
    z = fitsio.read(GRID / FILES[0], "ZSTEPS")["Z"]
    return np.concatenate(ra), np.concatenate(dec), np.concatenate(pix), np.vstack(lam), z


def sky_maps(pix, lam, z):
    nside = 128
    p = pix >> (2 * int(np.log2(4096 // nside)))
    n = np.bincount(p, minlength=hp.nside2npix(nside)).astype(float)
    fig = plt.figure(figsize=(11, 7.4))
    for i, zz in enumerate([0.2, 0.4, 0.6, 0.8]):
        k = int(np.argmin(abs(z - zz)))
        m = np.bincount(p, weights=lam[:, k], minlength=n.size) / np.where(n > 0, n, 1)
        m[n == 0] = hp.UNSEEN
        hp.mollview(m, nest=True, fig=fig, sub=(2, 2, i + 1), cmap=CMAP, min=0, max=[3, 3, 4, 6][i],
                    rot=(120, 0, 0), title=f"z = {z[k]:.2f}", unit="mean λ", badcolor="white", bgcolor="white")
        hp.graticule(dpar=30, dmer=60, alpha=0.3, verbose=False)
    fig.savefig(HERE / "sky_mean_lambda.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def pick_fields(ra, dec):
    """Deepest and shallowest fully covered SPAN x 2 HALF deg strips, by median z_vlim."""
    zv = fitsio.read(DATA / "rema_dr11_v0.2.0_randoms/zvlim_dr11.fits", columns=["PIX", "ZVLIM"])
    zmap = np.full(hp.nside2npix(1024), np.nan)
    zmap[zv["PIX"]] = zv["ZVLIM"]
    zpt = zmap[hp.ang2pix(1024, ra, dec, nest=True, lonlat=True)]
    ib, jb = np.floor(ra).astype(int), np.floor(dec + 90).astype(int)
    cnt = np.zeros((360, 180)); zs = np.zeros((360, 180))
    good = np.isfinite(zpt)
    cg = np.zeros((360, 180))
    np.add.at(cnt, (ib, jb), 1)
    np.add.at(cg, (ib[good], jb[good]), 1)
    np.add.at(zs, (ib[good], jb[good]), zpt[good])
    full = 3600 / 3.44**2 * np.cos(np.radians(np.arange(180) - 89.5))  # points per 1 deg cell
    best = []
    for j in range(180):
        for i in range(0, 360 - int(SPAN)):
            c = cnt[i:i + int(SPAN), j]
            g = cg[i:i + int(SPAN), j]
            if np.all(c > 0.8 * full[j]) and np.all(g > 0.8 * full[j]):
                best.append((zs[i:i + int(SPAN), j].sum() / g.sum(), i, j - 90 + 0.5))
    best.sort()
    return [best[-1], best[0]], zpt


BG, FG, GRIDC = "#0b0b0b", "white", "#555555"
DARK_REDS = LinearSegmentedColormap.from_list(
    "dark_reds", [BG, "#3b0404", "#8b0d0d", "#d7301f", "#fc9272", "#fff1ea"])
COSMO = FlatLambdaCDM(H0=70.0, Om0=0.3)  # the catalogue's OMEGAM, HUBBLE


def _dc(z):
    return COSMO.comoving_distance(np.asarray(z, float)).value  # Mpc


def _xy(d, ra_deg, ref):
    t = np.radians(np.asarray(ra_deg) - ref)
    return d * np.cos(t), d * np.sin(t)


def _strip_image(ra, dec, lam, z, ra0, dec0, step=0.2):
    """Mean grid λ across the strip width, per RA bin and redshift step."""
    s = (abs(dec - dec0) < HALF) & (ra >= ra0) & (ra < ra0 + SPAN)
    edges = np.arange(ra0, ra0 + SPAN + 1e-9, step)
    ib = np.digitize(ra[s], edges) - 1
    n = np.bincount(ib, minlength=len(edges) - 1).astype(float)
    img = np.stack([np.bincount(ib, weights=lam[s, k], minlength=len(edges) - 1) for k in range(len(z))], 1)
    img = img / np.where(n > 0, n, 1)[:, None]
    return edges, np.ma.masked_where(np.repeat(n[:, None] == 0, len(z), 1), img)


def _frame(ax, ra0, ref, zmax):
    """Arcs labelled with z, distance and look-back time; RA spokes; observer."""
    r_out = _dc(zmax)
    th = np.linspace(ra0, ra0 + SPAN, 400)
    age0 = COSMO.age(0).value
    for zz in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        d = _dc(zz)
        ax.plot(*_xy(d, th, ref), color=GRIDC, lw=0.6, zorder=3)
        x, y = _xy(d, ra0 + SPAN, ref)
        ax.text(x, y + 0.015 * r_out, f"z={zz:.1f}\n{d:.0f} Mpc", color=FG, fontsize=7,
                ha="center", va="bottom", zorder=12)
        x, y = _xy(d, ra0, ref)
        ax.text(x, y - 0.015 * r_out, f"{age0 - COSMO.age(zz).value:.1f} Gyr", color=FG,
                fontsize=7, ha="center", va="top", zorder=12)
    ax.plot(*_xy(r_out, th, ref), color=FG, lw=1.0, zorder=5)
    for r in np.arange(np.ceil(ra0 / 10) * 10, ra0 + SPAN + 0.1, 10):
        ax.plot(*_xy(np.array([0, r_out]), [r, r], ref), color=GRIDC, lw=0.5, zorder=3)
        ax.text(*_xy(r_out * 1.05, r, ref), f"{r:.0f}°", color=FG, fontsize=8,
                ha="center", va="center", zorder=12)
    ax.scatter([0], [0], s=40, c=FG, marker="*", zorder=20)


def wedge(ra, dec, lam, z, field, members, clusters, name, label):
    zmed, ra0, dec0 = field
    ref = ra0 + SPAN / 2
    edges, img = _strip_image(ra, dec, lam, z, ra0, dec0)
    zedges = np.r_[z - 0.01, z[-1] + 0.01]
    D, R = np.meshgrid(_dc(zedges), edges, indexing="xy")
    X, Y = _xy(D, R, ref)
    zmax = zedges[-1]
    fig, ax = plt.subplots(figsize=(13, 7.2), facecolor=BG)
    ax.set_facecolor(BG), ax.axis("off")
    pc = ax.pcolormesh(X, Y, img, cmap=DARK_REDS, vmin=0, vmax=WEDGE_MAX, shading="flat",
                       rasterized=True, zorder=1)
    sel = lambda t, zc: (abs(t["DEC"] - dec0) < HALF) & (t["RA"] >= ra0) & (t["RA"] < ra0 + SPAN) & (t[zc] < zmax)
    m = members[sel(members, "ZRED")]
    ax.scatter(*_xy(_dc(m["ZRED"]), m["RA"], ref), s=0.4, c="#b8c4d6", lw=0, alpha=0.35, zorder=6, rasterized=True)
    c = clusters[sel(clusters, "Z_LAMBDA")]
    ax.scatter(*_xy(_dc(c["Z_LAMBDA"]), c["RA"], ref), s=c["LAMBDA"] * 1.2, facecolors="none",
               edgecolors="#7fd8ff", lw=0.8, zorder=7)
    _frame(ax, ra0, ref, zmax)
    r_out = _dc(zmax)
    hw = np.radians(SPAN / 2)
    ax.set_xlim(-0.04 * r_out, 1.12 * r_out)
    ax.set_ylim(-r_out * np.sin(hw) - 0.1 * r_out, r_out * np.sin(hw) + 0.1 * r_out)
    ax.set_aspect("equal")
    ax.set_title(f"{label}: Dec = {dec0:.1f}° ± {HALF:.1f}°, RA = [{ra0:.0f}°–{ra0 + SPAN:.0f}°], "
                 f"median z_vlim = {zmed:.2f}", color=FG, fontsize=11)
    cb = fig.colorbar(pc, ax=ax, fraction=0.02, pad=0.01, aspect=28, shrink=0.7)
    cb.set_label("grid λ, mean across the strip width", color=FG, fontsize=9)
    cb.ax.yaxis.set_tick_params(color=FG, labelsize=8)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=FG)
    cb.outline.set_edgecolor(FG)
    h = [Line2D([], [], ls="", marker="o", ms=3, color="#b8c4d6", label=f"cluster members, P > 0.5 (N = {len(m):,})"),
         Line2D([], [], ls="", marker="o", ms=8, mfc="none", mec="#7fd8ff", label=f"clusters, λ > 20 (N = {len(c):,})")]
    ax.legend(handles=h, loc="upper left", fontsize=8, framealpha=0.3, labelcolor=FG, facecolor=BG, edgecolor=GRIDC)
    fig.savefig(HERE / name, dpi=200, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def map3d(ra, dec, lam, z, field, members):
    """Comoving 3D view of a 20 x 20 deg cone: x along the line of sight to the field centre."""
    _, ra0, dec0 = field
    rc, dc = ra0 + SPAN / 2, dec0
    half = 10.0
    s = (abs(ra - rc) < half) & (abs(dec - dc) < half)
    L = lam[s]
    peak = (L > 15) & (L >= np.roll(L, 1, 1)) & (L >= np.roll(L, -1, 1))  # local maxima in z
    peak[:, 0] &= L[:, 0] > L[:, 1]
    peak[:, -1] &= L[:, -1] > L[:, -2]
    i, k = np.nonzero(peak)
    v = lam[s][i, k]
    o = np.argsort(v)
    d = _dc(z)[k][o]
    cosd = np.cos(np.radians(dc))
    x = d
    y = d * np.radians(ra[s][i][o] - rc) * cosd
    w = d * np.radians(dec[s][i][o] - dc)
    fig = plt.figure(figsize=(14, 10), facecolor=BG)
    ax = fig.add_subplot(projection="3d", facecolor=BG)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#1e1e1e")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.label.set_color(FG)
        axis._axinfo["grid"]["color"] = "#262626"
    ax.tick_params(colors="#888888", labelsize=7, pad=2)
    sc = ax.scatter(x, y, w, c=v[o], s=2 + v[o] / 2, cmap=DARK_REDS, vmin=0, vmax=LAM_MAX, lw=0,
                    alpha=0.9, rasterized=True)
    r_out = _dc(0.9)
    for sy in (-1, 1):  # edges of the cone
        for sz in (-1, 1):
            ax.plot([0, r_out], [0, sy * r_out * np.radians(half) * cosd], [0, sz * r_out * np.radians(half)],
                    color=GRIDC, lw=0.6)
    ax.set_xlabel("line-of-sight distance (Mpc)", labelpad=10)
    ax.set_ylabel("transverse, RA (Mpc)", labelpad=10)
    ax.set_zlabel("transverse, Dec (Mpc)", labelpad=10)
    ax.set_box_aspect([2.6, 1, 1])
    ax.view_init(elev=24, azim=-48)
    ax.set_title(f"Red overdensities in a 20° × 20° cone around RA {rc:.0f}°, Dec {dc:.1f}°, z < 0.9",
                 color=FG, fontsize=12)
    cb = fig.colorbar(sc, ax=ax, fraction=0.018, pad=0.1, shrink=0.45)
    cb.set_label("grid λ", color=FG, fontsize=9)
    cb.ax.yaxis.set_tick_params(color=FG, labelsize=8)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=FG)
    cb.outline.set_edgecolor(FG)
    h = [Line2D([], [], ls="", marker="o", ms=6, color="#d7301f", label=f"grid points at their peak redshift, λ > 15 (N = {len(v):,})")]
    ax.legend(handles=h, loc="upper left", fontsize=8, framealpha=0.25, labelcolor=FG, facecolor=BG, edgecolor=GRIDC)
    fig.savefig(HERE / "map3d_lambda.png", dpi=170, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def depth_figure():
    d = json.load(open(GRID / "summary.json"))["depth_dependence_frac_lambda_gt_10"]
    zc = [np.mean(r["z"]) for r in d["rows"]]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    cols = [CMAP(x) for x in (0.35, 0.55, 0.75, 0.95)]
    names = ["Q1 (shallowest)", "Q2", "Q3", "Q4 (deepest)"]
    for q, col, nm in zip(["Q1", "Q2", "Q3", "Q4"], cols, names):
        ax.plot(zc, [r[q] for r in d["rows"]], "o-", color=col, lw=2, ms=6, label=nm)
    ax.set_xlabel("z"), ax.set_ylabel("fraction of grid points with λ > 10")
    ax.grid(alpha=0.25), ax.legend(frameon=False, title="z_vlim quartile")
    fig.savefig(HERE / "depth_frac_lambda10.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    depth_figure()
    ra, dec, pix, lam, z = load_grid()
    sky_maps(pix, lam, z)
    flat = np.median(lam, 1) > 8  # λ high at every redshift: edge artefacts, not clusters
    print("points with median λ(z) > 8:", flat.sum(), flush=True)
    (deep, shallow), _ = pick_fields(ra, dec)
    print("deep", deep, "shallow", shallow, flush=True)
    members = fitsio.read(DATA / "rema_dr11_v0.2.0/clusters_dr11_members.fits", columns=["RA", "DEC", "ZRED", "P"])
    members = members[members["P"] > 0.5]
    clusters = fitsio.read(DATA / "rema_dr11_v0.2.0/clusters_dr11.fits", columns=["RA", "DEC", "Z_LAMBDA", "LAMBDA"])
    clusters = clusters[clusters["LAMBDA"] > 20]
    wedge(ra, dec, lam, z, deep, members, clusters, "wedge_deep.png", "Deep field")
    wedge(ra, dec, lam, z, shallow, members, clusters, "wedge_shallow.png", "Shallow field")
    map3d(ra[~flat], dec[~flat], lam[~flat], z, deep, members)


if __name__ == "__main__":
    main()
