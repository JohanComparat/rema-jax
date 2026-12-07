"""Euclid blind clusters against DR11 rema in the same field: why the match fraction is low at z < 0.6, and why
lambda_Euclid / lambda_DR11 ~ 1.2.

    python scripts/euclid/dr11_compare.py --blind CAT --galaxies TABLE --dr11 DIR --out PREFIX

A. Match fraction: DR11 clusters (lambda >= 20, 0.1 <= z < 0.8) inside the Euclid coverage (edge distance from
   a 0.5' occupancy grid larger than R_lambda), matched to any blind cluster within 1' and 2', and within 2'
   and |dz|/(1+z) < 0.05. The unmatched inner ones are listed with their nearest blind cluster.
B. Richness: for pairs matched within 1' with |dz|/(1+z) < 0.05, members cross-matched within 1"; the
   richness (sum of P x THETA_I x THETA_R, as lambda) is split into common members and members of one
   catalogue only. For each member in common, z_DR11 - H_Euclid gives the DR11 magnitude of Euclid-only
   members (per-cluster median), placed against the DR11 limit m*_DR11(z) + 1.75; Euclid members are placed
   against m*_H(z) + 1.75.
"""
import argparse
import os
import sys

import numpy as np
import fitsio
from astropy.cosmology import FlatLambdaCDM
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blind_qa import match, xyz  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rema.model.profiles import MStar  # noqa: E402

COS = FlatLambdaCDM(70, 0.3)
DLIM = -2.5 * np.log10(0.2)


def edge_distance(gr, gd, ra, de):
    d0 = np.median(gd)
    cs = 0.5 / 60
    ix = np.floor((gr - gr.min()) * np.cos(np.radians(d0)) / cs).astype(int)
    iy = np.floor((gd - gd.min()) / cs).astype(int)
    occ = np.zeros((ix.max() + 3, iy.max() + 3), bool)
    occ[ix + 1, iy + 1] = True
    ex, ey = np.nonzero(~occ)
    ecx = (ex - 1 + 0.5) * cs / np.cos(np.radians(d0)) + gr.min()
    ecy = (ey - 1 + 0.5) * cs + gd.min()
    return cKDTree(np.stack([ecx * np.cos(np.radians(d0)), ecy], 1)).query(
        np.stack([np.asarray(ra) * np.cos(np.radians(d0)), np.asarray(de)], 1))[0] * 60


def rl_arcmin(rl, z):
    return rl / COS.angular_diameter_distance(np.clip(z, 0.05, None)).value * 180 / np.pi * 60


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--blind", required=True)
    p.add_argument("--galaxies", required=True)
    p.add_argument("--dr11", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = []

    e = fitsio.read(a.blind, "CLUSTERS", columns=["RA", "DEC", "LAMBDA", "Z_LAMBDA", "R_LAMBDA", "MEM_MATCH_ID",
                                                  "SCALEVAL"])
    em = fitsio.read(a.blind, "MEMBERS", columns=["RA", "DEC", "P", "THETA_I", "THETA_R", "PMEM", "REFMAG",
                                                  "R", "MEM_MATCH_ID", "ZSPEC"])
    g = fitsio.read(a.galaxies, columns=["RA", "DEC"])
    gr, gd = g["RA"].astype(float), g["DEC"].astype(float)
    d = fitsio.read(os.path.join(a.dr11, "clusters_dr11.fits"), 1,
                    columns=["RA", "DEC", "LAMBDA", "Z_LAMBDA", "R_LAMBDA", "MEM_MATCH_ID", "SCALEVAL", "MASKFRAC"])
    box = (d["RA"] > gr.min()) & (d["RA"] < gr.max()) & (d["DEC"] > gd.min()) & (d["DEC"] < gd.max())
    d = d[box & (d["LAMBDA"] >= 20) & (d["Z_LAMBDA"] >= 0.1) & (d["Z_LAMBDA"] < 0.8)]
    dedge = edge_distance(gr, gd, d["RA"], d["DEC"])
    inner = dedge > rl_arcmin(d["R_LAMBDA"], d["Z_LAMBDA"])
    outside = dedge < 0.5   # centre in an empty cell or on the edge
    rows.append(f"A. DR11 rema lambda >= 20, 0.1 <= z < 0.8 in the box: {len(d)}; centre outside or on the edge of "
                f"the Euclid coverage: {outside.sum()}; R_lambda inside the coverage: {inner.sum()}")
    ok1, i1, s1 = match(d["RA"], d["DEC"], e["RA"], e["DEC"], 1.0)
    ok2, i2, s2 = match(d["RA"], d["DEC"], e["RA"], e["DEC"], 2.0)
    # best within 2' and |dz| < 0.05
    tr = cKDTree(xyz(e["RA"], e["DEC"]))
    near = tr.query_ball_point(xyz(d["RA"], d["DEC"]), np.radians(2 / 60))
    okz = np.zeros(len(d), bool)
    iz = np.full(len(d), -1)
    for k, nb in enumerate(near):
        nb = np.asarray(nb, int)
        if nb.size == 0:
            continue
        dz = np.abs(e["Z_LAMBDA"][nb] - d["Z_LAMBDA"][k]) / (1 + d["Z_LAMBDA"][k])
        nb = nb[dz < 0.05]
        if nb.size:
            okz[k] = True
            iz[k] = nb[np.argmax(e["LAMBDA"][nb])]
    for lo, up in ((0.1, 0.4), (0.4, 0.6), (0.6, 0.8)):
        zs = (d["Z_LAMBDA"] >= lo) & (d["Z_LAMBDA"] < up)
        for nm, s in (("all in box", zs), ("inner", zs & inner)):
            if s.sum() == 0:
                continue
            rows.append(f"  z {lo:.1f}-{up:.1f} {nm:10s}: {s.sum():3d}; matched 1' {ok1[s].mean():.2f}, 2' {ok2[s].mean():.2f}, "
                        f"2' & |dz|<0.05 {okz[s].mean():.2f}")
    un = inner & ~okz
    rows.append(f"  inner DR11 clusters without a blind counterpart (2', |dz| < 0.05): {un.sum()}")
    for k in np.nonzero(un)[0]:
        j = i2[k] if ok2[k] else -1
        near_s = f"nearest within 2': {s2[k]:.2f}' lambda {e['LAMBDA'][j]:.1f} z {e['Z_LAMBDA'][j]:.3f}" if j >= 0 else \
            "no blind cluster within 2'"
        rows.append(f"    RA {d['RA'][k]:.4f} Dec {d['DEC'][k]:.4f} lambda {d['LAMBDA'][k]:.1f} z {d['Z_LAMBDA'][k]:.3f} "
                    f"maskfrac {d['MASKFRAC'][k]:.2f} edge {dedge[k]:.1f}'; {near_s}")

    # B. richness decomposition
    ms_h, ms_d = MStar("euclid_h_ezgal"), MStar("des_z03")
    with fitsio.FITS(os.path.join(a.dr11, "clusters_dr11_members.fits")) as F:
        rd = F[1].read(columns=["RA", "DEC"])
        rows_box = np.nonzero((rd["RA"] > gr.min() - 0.2) & (rd["RA"] < gr.max() + 0.2)
                              & (rd["DEC"] > gd.min() - 0.2) & (rd["DEC"] < gd.max() + 0.2))[0]
        del rd
        dm = F[1].read(rows=rows_box, columns=["RA", "DEC", "P", "THETA_I", "THETA_R", "PMEM", "REFMAG", "R",
                                               "MEM_MATCH_ID", "ZSPEC"])
    pair = inner & okz & ok1 & (i1 == iz)
    ids_d = set(d["MEM_MATCH_ID"][pair].tolist())
    dm = dm[np.isin(dm["MEM_MATCH_ID"], list(ids_d))]
    rows.append(f"B. pairs (1', |dz| < 0.05, DR11 inner): {pair.sum()}")
    out = []
    spec = {}
    for k in np.nonzero(pair)[0]:
        j = i1[k]
        z = float(d["Z_LAMBDA"][k])
        A = em[em["MEM_MATCH_ID"] == e["MEM_MATCH_ID"][j]]
        B = dm[dm["MEM_MATCH_ID"] == d["MEM_MATCH_ID"][k]]
        wa = A["P"] * A["THETA_I"] * A["THETA_R"]
        wb = B["P"] * B["THETA_I"] * B["THETA_R"]
        oka, ia, _ = match(A["RA"], A["DEC"], B["RA"], B["DEC"], 1 / 60)
        okb = np.zeros(len(B), bool)
        okb[ia[oka]] = True
        zh = np.median(B["REFMAG"][ia[oka]] - A["REFMAG"][oka]) if oka.sum() >= 3 else np.nan
        mlim_h = float(ms_h(z)) + DLIM
        mlim_d = float(ms_d(z)) + DLIM
        a_only = ~oka
        a_pred_d = A["REFMAG"] + zh               # DR11 z magnitude predicted for Euclid members
        for grp, zs, ww in (("common", A["ZSPEC"][oka], wa[oka]), ("Euclid-only", A["ZSPEC"][a_only], wa[a_only]),
                            ("DR11-only", B["ZSPEC"][~okb], wb[~okb])):
            h = zs > 0
            spec.setdefault(grp, []).append(np.stack([(zs[h] - z) / (1 + z), ww[h], np.full(h.sum(), z)], 1))
        out.append(dict(z=z, lam_e=e["LAMBDA"][j], lam_d=d["LAMBDA"][k], sum_e=wa.sum(), sum_d=wb.sum(),
                        sv_e=e["SCALEVAL"][j], sv_d=d["SCALEVAL"][k],
                        rl_e=e["R_LAMBDA"][j], rl_d=d["R_LAMBDA"][k],
                        com_e=wa[oka].sum(), com_d=wb[okb].sum(), only_e=wa[a_only].sum(), only_d=wb[~okb].sum(),
                        only_e_faint=wa[a_only & (a_pred_d > mlim_d)].sum(),
                        only_e_out=wa[a_only & (A["R"] > d["R_LAMBDA"][k])].sum(),
                        zh=zh, dlim=mlim_d - mlim_h))
    if not out:
        print("\n".join(rows)); return
    T = {k: np.array([o[k] for o in out]) for k in out[0]}
    r = T["lam_e"] / T["lam_d"]
    rows.append(f"  lambda_E / lambda_D median {np.median(r):.2f}; sum(P theta) / lambda: Euclid "
                f"{np.median(T['sum_e'] / T['lam_e']):.2f}, DR11 {np.median(T['sum_d'] / T['lam_d']):.2f}; "
                f"SCALEVAL median E {np.median(T['sv_e']):.2f} D {np.median(T['sv_d']):.2f}")
    for lo, up in ((0.1, 0.4), (0.4, 0.6), (0.6, 0.8)):
        s = (T["z"] >= lo) & (T["z"] < up)
        if s.sum() == 0:
            continue
        f = lambda x: np.median(x[s])
        rows.append(
            f"  z {lo:.1f}-{up:.1f} ({s.sum()} pairs): ratio {f(r):.2f}; per cluster: common members weight E "
            f"{f(T['com_e']):.1f} D {f(T['com_d']):.1f}; Euclid-only {f(T['only_e']):.1f} (predicted fainter than the "
            f"DR11 limit {f(T['only_e_faint']):.1f}, beyond R_lambda(DR11) {f(T['only_e_out']):.1f}); DR11-only "
            f"{f(T['only_d']):.1f}; z_DR11 - H {f(T['zh']):.2f}; limit (m*_D+1.75) - (m*_H+1.75) {f(T['dlim']):.2f}; "
            f"R_lambda E/D {f(T['rl_e'] / T['rl_d']):.2f}")
    rows.append("  spec-z of members (weighted by P theta): fraction within |dz|/(1+z) < 0.01 of the cluster z")
    for grp, v in spec.items():
        v = np.concatenate(v)
        if len(v):
            ad, w_ = np.abs(v[:, 0]), v[:, 1]
            rows.append(f"    {grp:12s}: {len(v):4d} with spec-z, weighted fraction {np.sum(w_ * (ad < 0.01)) / w_.sum():.2f}"
                        f" (unweighted {np.mean(ad < 0.01):.2f}), within 0.03: {np.sum(w_ * (ad < 0.03)) / w_.sum():.2f}")
            o = ad >= 0.01
            if o.sum():
                rows.append(f"      outside 0.01: {o.sum()}, behind {np.mean(v[o, 0] > 0):.2f}; |dz|/(1+z) quartiles "
                            f"{np.percentile(ad[o], [25, 50, 75]).round(3).tolist()}")
            for lo, up in ((0.1, 0.4), (0.4, 0.6), (0.6, 0.8)):
                zz = (v[:, 2] >= lo) & (v[:, 2] < up)
                if zz.sum():
                    rows.append(f"      cluster z {lo:.1f}-{up:.1f}: {zz.sum():3d}, within 0.01: {np.sum(w_[zz] * (ad[zz] < 0.01)) / w_[zz].sum():.2f}")
    txt = "\n".join(rows)
    print(txt)
    open(a.out + "_summary.txt", "w").write(txt + "\n")
    np.save(a.out + "_pairs.npy", T)


if __name__ == "__main__":
    main()
