"""QA of a blind run on a Euclid field: lambda/z distributions, edge distance, matches to known clusters and to
the rema DR11 catalogue.

    python scripts/euclid/blind_qa.py --blind CAT --galaxies TABLE --clusters CL --dr11 DR11 --out PREFIX
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.spatial import cKDTree


def xyz(r, d):
    r, d = np.radians(np.asarray(r, float)), np.radians(np.asarray(d, float))
    return np.stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)], 1)


def match(ra1, de1, ra2, de2, rad_arcmin):
    d, i = cKDTree(xyz(ra2, de2)).query(xyz(ra1, de1), distance_upper_bound=np.radians(rad_arcmin / 60))
    return np.isfinite(d), i, np.degrees(d) * 60


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--blind", required=True)
    p.add_argument("--galaxies", required=True)
    p.add_argument("--clusters", required=True)
    p.add_argument("--dr11")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    c = Table.read(a.blind, hdu="CLUSTERS")
    lam, zl, ra, de = (np.asarray(c[k], float) for k in ("LAMBDA", "Z_LAMBDA", "RA", "DEC"))
    rows = [f"{len(c)} clusters; lambda >= 20: {(lam >= 20).sum()}, >= 40: {(lam >= 40).sum()}"]

    # Edge distance: galaxies on a 0.5' grid; distance from each cluster to the nearest empty cell.
    g = fits.getdata(a.galaxies, 1, memmap=True)
    gr, gd = np.asarray(g["RA"], float), np.asarray(g["DEC"], float)
    d0 = np.median(gd)
    cs = 0.5 / 60
    ix = np.floor((gr - gr.min()) * np.cos(np.radians(d0)) / cs).astype(int)
    iy = np.floor((gd - gd.min()) / cs).astype(int)
    occ = np.zeros((ix.max() + 3, iy.max() + 3), bool)
    occ[ix + 1, iy + 1] = True
    ex, ey = np.nonzero(~occ)
    ecx = (ex - 1 + 0.5) * cs / np.cos(np.radians(d0)) + gr.min()
    ecy = (ey - 1 + 0.5) * cs + gd.min()
    dedge = cKDTree(np.stack([ecx * np.cos(np.radians(d0)), ecy], 1)).query(
        np.stack([ra * np.cos(np.radians(d0)), de], 1))[0] * 60
    rlam = np.asarray(c["R_LAMBDA"], float)
    from astropy.cosmology import FlatLambdaCDM
    cos = FlatLambdaCDM(70, 0.3)
    rl_arcmin = rlam / cos.angular_diameter_distance(np.clip(zl, 0.05, None)).value * 180 / np.pi * 60
    inner = dedge > rl_arcmin
    rows.append(f"clusters with R_lambda inside the coverage: {inner.sum()} ({inner.mean():.2f})")

    # Redshift distribution
    for lo, up in ((0.1, 0.4), (0.4, 0.75), (0.75, 1.0), (1.0, 1.25), (1.25, 1.5)):
        m = (zl >= lo) & (zl < up)
        rows.append(f"z {lo:.2f}-{up:.2f}: {m.sum():5d} clusters, lambda>=20 {(m & (lam >= 20)).sum():4d} "
                    f"(inner {(m & (lam >= 20) & inner).sum():4d})")

    # Known clusters: completeness of secure clusters, redshift agreement
    k = Table.read(a.clusters)
    for col in k.colnames:
        if k[col].dtype.kind == "S":
            k[col] = np.char.strip(np.asarray(k[col]).astype(str))
    kz = np.asarray(k["Z"], float)
    ok, i, sep = match(k["RA"], k["DEC"], ra, de, 1.5)
    src = np.asarray(k["SOURCE"]).astype(str)
    secure = np.asarray(k["SECURE"], bool)
    # inside coverage: >= 100 galaxies within 2'
    tr = cKDTree(xyz(gr, gd))
    ng = np.array([len(x) for x in tr.query_ball_point(xyz(k["RA"], k["DEC"]), np.radians(2 / 60))])
    cov = ng >= 100
    for name, s in (("secure", secure), ("MaDCoWS2", src == "MaDCoWS2"), ("WH24", src == "WH24"),
                    ("DES-Y1-RM", src == "DES-Y1-RM")):
        for lo, up in ((0.1, 0.75), (0.75, 1.0), (1.0, 1.6)):
            m = s & cov & (kz >= lo) & (kz < up)
            if m.sum() == 0:
                continue
            mm = m & ok
            line = f"{name:10s} z {lo:.2f}-{up:.2f}: {m.sum():4d} in coverage, matched within 1.5' {mm.sum():4d} ({mm.sum() / m.sum():.2f})"
            if mm.sum():
                dz = (zl[i[mm]] - kz[mm]) / (1 + kz[mm])
                nmad = 1.4826 * np.median(np.abs(dz - np.median(dz)))
                line += (f"; matched lambda median {np.median(lam[i[mm]]):.1f}; dz/(1+z) median {np.median(dz):+.3f} "
                         f"NMAD {nmad:.3f} |dz|>0.1: {np.mean(np.abs(dz) > 0.1):.2f}")
            rows.append(line)
    # Purity proxy: rich blind clusters (lambda >= 40, inner) with a known counterpart within 1.5'
    ok2, i2, _ = match(ra, de, k["RA"], k["DEC"], 1.5)
    ok3 = match(ra, de, k["RA"][secure], k["DEC"][secure], 1.5)[0]
    for lo, up in ((0.1, 0.75), (0.75, 1.0), (1.0, 1.5)):
        m = (lam >= 40) & inner & (zl >= lo) & (zl < up)
        if m.sum():
            rows.append(f"blind lambda>=40 inner z {lo:.2f}-{up:.2f}: {m.sum():4d}, with a known counterpart "
                        f"{(m & ok2).sum():4d} ({(m & ok2).sum() / m.sum():.2f}); secure "
                        f"{(m & ok3).sum()}")

    # DR11 rema
    if a.dr11:
        r = fits.getdata(a.dr11, 1)
        box = (r["RA"] > ra.min()) & (r["RA"] < ra.max()) & (r["DEC"] > de.min()) & (r["DEC"] < de.max())
        r = r[box]
        okr, ir, _ = match(r["RA"], r["DEC"], ra, de, 1.0)
        rl, rz = r["LAMBDA"].astype(float), r["Z_LAMBDA"].astype(float)
        for lo, up in ((0.1, 0.4), (0.4, 0.6), (0.6, 0.8)):
            m = (rl >= 20) & (rz >= lo) & (rz < up)
            mm = m & okr
            if mm.sum():
                ratio = lam[ir[mm]] / rl[mm]
                dz = (zl[ir[mm]] - rz[mm]) / (1 + rz[mm])
                rows.append(f"DR11 rema lambda>=20 z {lo:.1f}-{up:.1f}: {m.sum():4d}, matched {mm.sum():4d} "
                            f"({mm.sum() / m.sum():.2f}); lambda_Euclid/lambda_DR11 median {np.median(ratio):.2f}; "
                            f"dz/(1+z) median {np.median(dz):+.3f} NMAD {1.4826 * np.median(np.abs(dz - np.median(dz))):.3f}")

    print("\n".join(rows))
    open(a.out + "_summary.txt", "w").write("\n".join(rows) + "\n")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    zb = np.arange(0.1, 1.55, 0.05)
    for lmin in (10, 20, 40):
        ax[0].hist(zl[(lam >= lmin) & inner], zb, histtype="step", label=f"lambda >= {lmin}, inner")
    ax[0].set_xlabel("z_lambda"); ax[0].set_ylabel("N"); ax[0].legend(); ax[0].set_yscale("log")
    s = (lam >= 20)
    ax[1].scatter(ra[s], de[s], s=np.clip(lam[s] / 5, 1, 40), c=zl[s], cmap="viridis", vmin=0.1, vmax=1.5)
    mk = secure & cov
    ax[1].scatter(k["RA"][mk], k["DEC"][mk], s=30, facecolors="none", edgecolors="r", lw=0.7, label="secure (SZ/X-ray)")
    ax[1].set_xlabel("RA"); ax[1].set_ylabel("Dec"); ax[1].invert_xaxis(); ax[1].legend(fontsize=8)
    m = secure & cov & ok
    ax[2].scatter(kz[m], zl[i[m]], s=np.clip(lam[i[m]] / 2, 4, 60), c="C3", label="secure")
    m2 = (src == "MaDCoWS2") & cov & ok
    ax[2].scatter(kz[m2], zl[i[m2]], s=6, c="C0", alpha=0.6, label="MaDCoWS2")
    ax[2].plot([0, 1.7], [0, 1.7], "k-", lw=0.7)
    ax[2].set_xlabel("catalogue z"); ax[2].set_ylabel("blind z_lambda"); ax[2].legend()
    fig.suptitle(a.blind.split("/")[-1])
    fig.tight_layout()
    fig.savefig(a.out + ".png", dpi=110)


if __name__ == "__main__":
    main()
