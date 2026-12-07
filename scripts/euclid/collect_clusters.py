"""Collect the known galaxy clusters in the Euclid Q1 fields EDF-F and EDF-S into one table per field.

    python collect_clusters.py    ->  $EUCLID_Q1/clusters/clusters_<FIELD>.fits and a summary

Sources (2026-12-03):
  SZ      ACT DR6 (ACT-DES-HSC 2026), ACT DR5 (Hilton+2021), SPT-SZ 2500d (Bocquet+2019), SPT-ECS (Bleem+2020,
          VizieR J/ApJS/247/25/cand, only confirmed clusters with a redshift), PSZ2 (Planck 2016)
  X-ray   MCXC (Piffaretti+2011), eRASS1 (Bulbul+2024, P_CONT < 0.5), ECDF-S groups (Finoguenov+2015,
          VizieR J/A+A/576/A130, spectroscopically identified)
  IR      MaDCoWS2 DR2 (Thongkham+2024, CatWISE + Legacy Surveys, IRSA table madcows2; S/N_P >= 5)
  optical DES Y1 redMaPPer (McClintock+2019), Wen & Han 2024 (DESI Legacy Surveys)
The SZ, X-ray and DES files are the inputs of the DR11 public-catalogue scan (rema_dr11_v0.2.0_scan_public,
INPUT_* columns). Not found as public tables: the Euclid Q1 cluster detections (Q1 paper XXXIV, 426
AMICO+PZWav clusters; no data link), SpARCS-South in CDFS (no catalogue released).
SECURE = SZ or X-ray detection (eRASS1 with P_CONT < 0.2, ECDF-S groups with quality flag Qf <= 2).
Z_SPEC = 1 when the catalogue gives a spectroscopic redshift (Finoguenov groups; MaDCoWS2 zspec; WH24
flag; DES Y1 ZSPEC; SZ/X-ray catalogues mix spectroscopic and photometric redshifts: Z_SPEC = -1, unknown).
"""

import os
import sys

import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack

# Root of the Euclid Q1 work directory.
Q1 = os.path.expanduser(os.environ.get("EUCLID_Q1", "~/data/Euclid/Q1"))

SCAN = os.path.join(os.path.expanduser(os.environ.get("REMA_DATA", "~/data/legacysurvey/dr11/south/rema")),
                    "rema_dr11_v0.2.0_scan_public")
HERE = os.path.join(Q1, "clusters")
BOXES = {"EDF-F": (50.4, 55.5, -30.6, -25.6), "EDF-S": (55.0, 67.3, -51.6, -45.2),
         "EDF-N": (262.0, 277.1, 63.0, 69.0)}


def tsv(path):
    lines = [s for s in open(path) if s.strip() and not s.startswith("#")]
    head = [h.strip() for h in lines[0].rstrip("\n").split("\t")]
    rows = [s.rstrip("\n").split("\t") for s in lines[3:]]
    return {h: np.array([r[i].strip() if i < len(r) else "" for r in rows]) for i, h in enumerate(head)}


def num(a):
    return np.array([float(x) if x not in ("", "-") else np.nan for x in a])


def table(source, sel, name, ra, dec, z, zspec, snr, mass, secure):
    n = len(ra)
    full = lambda v, dt: np.full(n, v, dt) if np.isscalar(v) else np.asarray(v, dt)
    return Table({"SOURCE": full(source, "U12"), "SELECTION": full(sel, "U7"), "NAME": full(name, "U32"),
                  "RA": full(ra, float), "DEC": full(dec, float), "Z": full(z, float),
                  "Z_SPEC": full(zspec, np.int16), "SNR": full(snr, float), "M500": full(mass, float),
                  "SECURE": full(secure, bool)})


def scan_input(name, source, sel, secure_fn=None, zspec_col=None, snr_col="INPUT_SNR", mass_col="INPUT_M500"):
    d = fits.getdata(os.path.join(SCAN, f"{name}.fits.gz"), 1)
    c = d.columns.names
    g = lambda k: np.asarray(d[k], float) if k in c else np.full(len(d), np.nan)
    nm = np.asarray(d["INPUT_NAME"]).astype(str) if "INPUT_NAME" in c else np.array([f"{source}_{i}" for i in d["INPUT_ROW"]])
    sec = secure_fn(d) if secure_fn else (sel in ("SZ", "X-ray"))
    zs = (np.asarray(d[zspec_col]) > 0).astype(int) if zspec_col else -1
    return table(source, sel, nm, g("INPUT_RA"), g("INPUT_DEC"), g("INPUT_Z"), zs, g(snr_col), g(mass_col), sec)


def main():
    import argparse

    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    parts = [
        scan_input("act_dr6", "ACT-DR6", "SZ"),
        scan_input("act_dr5", "ACT-DR5", "SZ"),
        scan_input("spt_2500d", "SPT-2500d", "SZ"),
        scan_input("psz2", "PSZ2", "SZ"),
        scan_input("mcxc", "MCXC", "X-ray", snr_col="INPUT_LX"),
        scan_input("erass1", "eRASS1", "X-ray", secure_fn=lambda d: np.asarray(d["INPUT_PCONT"]) < 0.2,
                   snr_col="INPUT_EXT_LIKE"),
        scan_input("des_y1", "DES-Y1-RM", "optical", zspec_col="INPUT_ZSPEC", snr_col="INPUT_LAMBDA", mass_col="none"),
        scan_input("wen_han_2024", "WH24", "optical", zspec_col="INPUT_ZSPEC_FLAG", snr_col="INPUT_LAMBDA"),
    ]
    s = tsv(os.path.join(HERE, "spt_ecs.tsv"))
    z = num(s["z"])
    ok = np.isfinite(z)
    parts.append(table("SPT-ECS", "SZ", s["SPT-CL"][ok], num(s["RAJ2000"])[ok], num(s["DEJ2000"])[ok], z[ok], -1,
                       num(s["Xi"])[ok], num(s["M500c"])[ok], True))
    f = tsv(os.path.join(HERE, "finoguenov2015_ecdfs_groups.tsv"))
    qf = num(f["Qf"])
    parts.append(table("ECDFS-groups", "X-ray", f["Name"], num(f["RAJ2000"]), num(f["DEJ2000"]), num(f["z"]), 1,
                       num(f["Nz"]), num(f["M200"]) * 1e13, qf <= 2))
    m = Table.read(os.path.join(HERE, "madcows2_edff_edfs.csv"), format="ascii.csv")
    zsp = np.asarray(m["zspec"].filled(np.nan) if hasattr(m["zspec"], "filled") else m["zspec"], float)
    zph = np.asarray(m["zphot"], float)
    parts.append(table("MaDCoWS2", "IR", np.asarray(m["name"]).astype(str), np.asarray(m["ra"], float),
                       np.asarray(m["dec"], float), np.where(np.isfinite(zsp), zsp, zph), np.isfinite(zsp).astype(int),
                       np.asarray(m["snr_p"], float), np.nan, False))
    allc = vstack(parts)
    summary = []
    for fld, (a0, a1, b0, b1) in BOXES.items():
        t = allc[(allc["RA"] >= a0) & (allc["RA"] < a1) & (allc["DEC"] >= b0) & (allc["DEC"] < b1)]
        t.meta["FIELD"] = fld
        t.write(os.path.join(HERE, f"clusters_{fld}.fits"), overwrite=True)
        summary.append(f"{fld}: {len(t)} entries, {t['SECURE'].sum()} secure (SZ / X-ray)")
        for src in dict.fromkeys(t["SOURCE"]):
            u = t[t["SOURCE"] == src]
            zz = u["Z"]
            summary.append(f"  {src:12s} {u['SELECTION'][0]:7s} {len(u):5d}  secure {u['SECURE'].sum():4d}  "
                           f"z>0.8 {(zz > 0.8).sum():4d}  z>1 {(zz > 1).sum():4d}  z>1.3 {(zz > 1.3).sum():4d}  "
                           f"with spec-z {(u['Z_SPEC'] == 1).sum():4d}")
        sec = t[t["SECURE"]]
        summary.append(f"  secure total: {len(sec)}; z>0.8 {(sec['Z'] > 0.8).sum()}, z>1 {(sec['Z'] > 1).sum()}")
    print("\n".join(summary))
    open(os.path.join(HERE, "clusters_summary.txt"), "w").write("\n".join(summary) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
