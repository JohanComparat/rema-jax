"""Collect public spectroscopic redshifts in a sky box from VizieR (Harvard mirror) and the ESO catalogue archive.

    python specz_archives.py [--box 50.4 55.5 -30.6 -25.6] [--out $EUCLID_Q1/specz/archives_EDF-F.fits]

Each catalogue is read in the box, its secure redshifts kept (``GOOD`` below), and the union written
with RA, DEC, Z, SURVEY, QUAL (the catalogue's own flag, as text). Duplicates between catalogues are
removed afterwards (dedup()): within 1 arcsec the entry of the catalogue earliest in PRIORITY wins.
Z = cz / c for 6dFGS. Catalogues and secure grades (2026-12-03):
  2dFGRS VII/250/2dfgrs              q_z >= 3
  6dFGS VII/259/6dfgs                q_cz in (3, 4)
  OzDES DR2 J/MNRAS/496/19           q_z in (3, 4)
  ACES J/MNRAS/425/2116/table2       Q in (3, 4)
  VVDS-CDFS J/A+A/428/1043           f_z % 10 in (3, 4)
  VUDS J/A+A/600/A110                zflags % 10 in (3, 4)
  MUSE-Wide J/A+A/624/A141/photid    zconf >= 2
  ESO GOODS_FORS2_V1                 QUALITY in (A, B)
  ESO GOODS_VIMOS_SPEC_V1            QF in (A, B)           (the campaign of Balestra et al. 2010)
  DR11 south (--dr11 FILE, dr11_specz_boxes.py): surveys not above (2dFLenS); OzDES is taken from DR2
  ESO VANDELS_SPECTRO_V4             zflg % 10 in (3, 4)
  ESO AMUSED_MAIN_SOURCE_CAT_V1      zconf >= 2             (MUSE HUDF)
Added 2026-12-03 for z > 1 (see SPECZ_LITERATURE.md):
  GMASS J/A+A/549/A63/tablea1        q_zsp == 1 (1 = good)
  K20 J/A+A/437/883/catalog          q_z == 1 (secure); Class 1 = early-type spectrum -> PASSIVE
  KMOS3D J/ApJ/886/124/table5        q_z == 0 (134 of 152 at z > 1; meaning of the flag not read: assumed 0 = secure)
  ALESS field J/ApJ/840/78/table1    q_zspec == 1 (1 = secure)
  ALESS SMGs J/ApJ/840/78/table2     q_zspec == 1
  CDFS-7Ms J/ApJS/228/2/sources      q_zspec == "Secure" (compiled spec-z of the X-ray sources)
  3D-HST grism J/ApJS/225/27/3dhst_sp  zpk with Use == 1 (most reliable grism redshifts; ZTYPE grism)
  GOODS FORS2 v3.0 J/A+A/478/83/table1: not a redshift source here; its Class "abs." marks PASSIVE
    on the entry within 1 arcsec (the redshifts come from the ESO GOODS_FORS2 table).
Columns: RA, DEC, Z, SURVEY, QUAL, ZTYPE (slit, ifu, grism, fibre), PASSIVE (bool).
Left out: Silverman+2010 and Treister+2009 (AGN; flag meanings not readable; the secure ones are in
CDFS-7Ms), Ravikumar+2007 (flags not readable), MOSDEF, JADES (not in VizieR; to add from their sites).
CDS itself (vizier.cds.unistra.fr) answered "Page unavailable" on 2026-12-03, hence the mirror.
"""

import argparse
import io
import os
import sys

import numpy as np
import requests
from astropy.table import Table, vstack

# Root of the Euclid Q1 work directory.
Q1 = os.path.expanduser(os.environ.get("EUCLID_Q1", "~/data/Euclid/Q1"))

VIZ = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
ESO = "https://archive.eso.org/tap_cat/sync"
C_KMS = 299792.458

# name: (VizieR table, z, flag, function(flag, z) -> good)
VIZIER = {
    "2dFGRS": ("VII/250/2dfgrs", "z", "q_z", lambda q, z: q >= 3),
    "6dFGS": ("VII/259/6dfgs", "cz", "q_cz", lambda q, z: np.isin(q, (3, 4))),
    "OzDES": ("J/MNRAS/496/19", "z", "q_z", lambda q, z: np.isin(q, (3, 4))),
    "ACES": ("J/MNRAS/425/2116/table2", "z", "Q", lambda q, z: np.isin(q, (3, 4))),
    "VVDS-CDFS": ("J/A+A/428/1043", "z", "f_z", lambda q, z: np.isin(np.mod(q, 10), (3, 4))),
    "VUDS": ("J/A+A/600/A110", "zspec", "zflags", lambda q, z: np.isin(np.mod(q, 10), (3, 4))),
    "MUSE-Wide": ("J/A+A/624/A141/photid", "z", "zconf", lambda q, z: q >= 2),
    "GMASS": ("J/A+A/549/A63/tablea1", "zsp", "q_zsp", lambda q, z: q == 1),
    "K20": ("J/A+A/437/883/catalog", "z", "q_z", lambda q, z: q == 1),
    "KMOS3D": ("J/ApJ/886/124/table5", "z", "q_z", lambda q, z: q == 0),
    "ALESS-field": ("J/ApJ/840/78/table1", "zspec", "q_zspec", lambda q, z: q == 1),
    "ALESS-SMG": ("J/ApJ/840/78/table2", "zspec", "q_zspec", lambda q, z: q == 1),
    "CDFS-7Ms": ("J/ApJS/228/2/sources", "zspec", "q_zspec", lambda q, z: q == "Secure"),
    "3DHST-grism": ("J/ApJS/225/27/3dhst_sp", "zpk", "Use", lambda q, z: q == 1),
}
ZTYPE = {"MUSE-HUDF": "ifu", "MUSE-Wide": "ifu", "KMOS3D": "ifu", "3DHST-grism": "grism",
         "OzDES": "fibre", "2dFGRS": "fibre", "6dFGS": "fibre", "2dFLenS": "fibre"}   # others: slit
# Extra column read with the redshift, and the test marking a passive (absorption-line) spectrum.
PASSIVE_COL = {"K20": ("Class", lambda c: c == "1")}
# name: (ESO table, RA, DEC, z, flag, good)
ESOCAT = {
    "GOODS-FORS2": ("safcat.GOODS_FORS2_V1", "RAJ2000", "DEJ2000", "SPEC_Z", "QUALITY",
                    lambda q, z: np.isin(np.char.strip(q.astype(str)), ("A", "B"))),
    "GOODS-VIMOS": ("safcat.GOODS_VIMOS_SPEC_V1", "RAJ2000_VIMOS", "DEJ2000_VIMOS", "SPEC_Z", "QF",
                    lambda q, z: np.isin(np.char.strip(q.astype(str)), ("A", "B"))),
    "VANDELS": ("safcat.VANDELS_SPECTRO_V4", "alpha", "delta", "zspec", "zflg",
                lambda q, z: np.isin(np.mod(np.round(q.astype(float)), 10), (3, 4))),
    "MUSE-HUDF": ("safcat.AMUSED_MAIN_SOURCE_CAT_V1", "RAJ2000", "DEJ2000", "z", "zconf",
                  lambda q, z: q.astype(float) >= 2),
}
PRIORITY = ["MUSE-HUDF", "VANDELS", "GMASS", "GOODS-FORS2", "K20", "GOODS-VIMOS", "VUDS", "MUSE-Wide",
            "KMOS3D", "ALESS-SMG", "ALESS-field", "ACES", "VVDS-CDFS", "CDFS-7Ms", "OzDES", "2dFGRS", "6dFGS",
            "2dFLenS", "3DHST-grism"]


def vizier(name, box):
    src, zc, qc, good = VIZIER[name]
    ra0, ra1, de0, de1 = box
    p = {"-source": src, "-c": f"{(ra0 + ra1) / 2} {(de0 + de1) / 2}", "-c.geom": "b",
         "-c.bd": f"{(ra1 - ra0) * np.cos(np.radians((de0 + de1) / 2)):.3f}x{de1 - de0:.3f}",
         "-out": ",".join(["_RA", "_DE", zc, qc] + ([PASSIVE_COL[name][0]] if name in PASSIVE_COL else [])),
         "-out.max": "unlimited", "-oc.form": "d"}
    r = requests.get(VIZ, params=p, timeout=900)
    r.raise_for_status()
    lines = [s for s in r.text.splitlines() if s.strip() and not s.startswith("#")]
    if len(lines) < 4:
        return None
    rows = [s.split("\t") for s in lines[3:]]          # after header, units, dashes
    col = {h.strip(): i for i, h in enumerate(lines[0].split("\t"))}

    def get(name, num=True):
        v = [r[col[name]].strip() if col[name] < len(r) else "" for r in rows]
        if not num:
            return np.array(v)
        return np.array([float(x) if x else np.nan for x in v])

    ra, dec, z = get("_RAJ2000"), get("_DEJ2000"), get(zc)
    qs = get(qc, num=False)
    try:
        q = np.array([float(x) if x else -1.0 for x in qs])
    except ValueError:
        q = qs
    if name == "6dFGS":
        z = z / C_KMS
    passive = np.zeros(z.size, bool)
    if name in PASSIVE_COL:
        c, test = PASSIVE_COL[name]
        passive = np.array([test(x) for x in get(c, num=False)])
    return ra, dec, z, q, good(q, z), passive


def eso(name, box):
    tab, rc, dc, zc, qc, good = ESOCAT[name]
    ra0, ra1, de0, de1 = box
    q = (f"SELECT {rc}, {dc}, {zc}, {qc} FROM {tab} WHERE {rc} BETWEEN {ra0} AND {ra1} "
         f"AND {dc} BETWEEN {de0} AND {de1}")
    r = requests.post(ESO, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "MAXREC": "1000000",
                                 "QUERY": q}, timeout=900)
    r.raise_for_status()
    t = Table.read(r.text, format="ascii.csv")
    if len(t) == 0:
        return None

    def arr(c, fill):
        v = t[c]
        return np.asarray(v.filled(fill) if hasattr(v, "filled") else v)

    ra, dec, z = (arr(c, np.nan).astype(float) for c in (rc, dc, zc))
    qv = arr(qc, "" if t[qc].dtype.kind in "US" else -1)
    return ra, dec, z, qv, good(qv, z), np.zeros(z.size, bool)


def mark_fors2_passive(u, box, radius_arcsec=1.0):
    """Set PASSIVE on the entries within ``radius_arcsec`` of a GOODS FORS2 v3.0 absorption-line spectrum
    (Vanzella et al. 2008, Class "abs."), when the redshifts agree within 0.01 (1 + z)."""
    from scipy.spatial import cKDTree

    ra0, ra1, de0, de1 = box
    p = {"-source": "J/A+A/478/83/table1", "-c": f"{(ra0 + ra1) / 2} {(de0 + de1) / 2}", "-c.geom": "b",
         "-c.bd": f"{(ra1 - ra0) * np.cos(np.radians((de0 + de1) / 2)):.3f}x{de1 - de0:.3f}",
         "-out": "_RA,_DE,zspec,Class", "-out.max": "unlimited", "-oc.form": "d"}
    lines = [x for x in requests.get(VIZ, params=p, timeout=900).text.splitlines() if x.strip() and not x.startswith("#")]
    rows = [x.split("\t") for x in lines[3:]]
    f = lambda x: float(x) if x.strip() else np.nan
    ra = np.array([f(r[0]) for r in rows]); de = np.array([f(r[1]) for r in rows])
    z = np.array([f(r[2]) for r in rows]); cl = np.array([r[3].strip() if len(r) > 3 else "" for r in rows], dtype=str)
    ab = np.char.startswith(cl, "abs") if cl.size else np.zeros(0, bool)
    if ab.sum() == 0:
        print("GOODS FORS2 v3.0: no absorption-line spectra in the box", flush=True)
        return
    xyz = lambda r, d: np.stack([np.cos(np.radians(d)) * np.cos(np.radians(r)), np.cos(np.radians(d)) * np.sin(np.radians(r)),
                                 np.sin(np.radians(d))], 1)
    dist, idx = cKDTree(xyz(ra[ab], de[ab])).query(xyz(np.asarray(u["RA"]), np.asarray(u["DEC"])),
                                                    distance_upper_bound=np.radians(radius_arcsec / 3600))
    ok = np.isfinite(dist)
    ok[ok] &= np.abs(np.asarray(u["Z"])[ok] - z[ab][idx[ok]]) < 0.01 * (1 + z[ab][idx[ok]])
    u["PASSIVE"][ok] = True
    print(f"GOODS FORS2 v3.0: {ab.sum()} absorption-line spectra, {ok.sum()} entries marked PASSIVE", flush=True)


def dedup(t, radius_arcsec=1.0):
    """Keep one entry per object: within the radius, the catalogue earliest in PRIORITY."""
    from scipy.spatial import cKDTree

    rank = np.array([PRIORITY.index(s) for s in t["SURVEY"]])
    t = t[np.lexsort((-np.asarray(t["Z"]), rank))]
    r, d = np.radians(t["RA"]), np.radians(t["DEC"])
    xyz = np.stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)], axis=1)
    tree = cKDTree(xyz)
    keep = np.ones(len(t), bool)
    for i, nb in enumerate(tree.query_ball_point(xyz, np.radians(radius_arcsec / 3600))):
        if keep[i]:
            for j in nb:
                if j > i:
                    keep[j] = False
    return t[keep]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--box", nargs=4, type=float, default=(50.4, 55.5, -30.6, -25.6))
    p.add_argument("--dr11", default=os.path.join(Q1, "specz/dr11_specz_euclid_q1.fits"),
                   help="DR11 spec-z table (dr11_specz_boxes.py): its 2dFLenS redshifts are added")
    p.add_argument("--out", default=os.path.join(Q1, "specz/specz_EDF-F_v2.fits"))
    a = p.parse_args()
    parts = []
    for name in list(VIZIER) + list(ESOCAT):
        try:
            res = vizier(name, a.box) if name in VIZIER else eso(name, a.box)
        except Exception as e:  # noqa: BLE001 - report and go on with the other catalogues
            print(f"{name}: failed: {e!r:.200}", flush=True)
            continue
        if res is None:
            print(f"{name}: no rows in the box", flush=True)
            continue
        ra, dec, z, q, good, passive = res
        good = np.asarray(good, bool) & np.isfinite(z) & (z > 0.001) & (z < 7)
        ra0, ra1, de0, de1 = a.box
        good &= (ra >= ra0) & (ra < ra1) & (dec >= de0) & (dec < de1)
        print(f"{name}: {ra.size} rows, {good.sum()} secure", flush=True)
        parts.append(Table({"RA": ra[good], "DEC": dec[good], "Z": z[good],
                            "SURVEY": np.full(good.sum(), name, "U16"), "QUAL": q[good].astype("U8"),
                            "ZTYPE": np.full(good.sum(), ZTYPE.get(name, "slit"), "U6"),
                            "PASSIVE": passive[good]}))
    if a.dr11 and os.path.exists(a.dr11):
        d = Table.read(a.dr11)
        s2 = np.char.strip(np.asarray(d["SURVEY"]).astype(str)) == "2dFLenS"
        ra0, ra1, de0, de1 = a.box
        s2 &= (d["RA"] >= ra0) & (d["RA"] < ra1) & (d["DEC"] >= de0) & (d["DEC"] < de1)
        print(f"2dFLenS (DR11): {s2.sum()} rows", flush=True)
        parts.append(Table({"RA": np.asarray(d["RA"][s2], float), "DEC": np.asarray(d["DEC"][s2], float),
                            "Z": np.asarray(d["Z_SPEC"][s2], float), "SURVEY": np.full(s2.sum(), "2dFLenS", "U16"),
                            "QUAL": np.full(s2.sum(), "DR11", "U8"), "ZTYPE": np.full(s2.sum(), "fibre", "U6"),
                            "PASSIVE": np.zeros(s2.sum(), bool)}))
    t = vstack(parts)
    u = dedup(t)
    mark_fors2_passive(u, a.box)
    hi = u["Z"] > 1
    print(f"z > 1: {hi.sum()} unique ({(hi & (u['ZTYPE'] != 'grism')).sum()} not grism); passive: {u['PASSIVE'].sum()} "
          f"({(hi & u['PASSIVE']).sum()} at z > 1)")
    for s_ in np.unique(u["SURVEY"]):
        m = u["SURVEY"] == s_
        print(f"  {s_:12s} {m.sum():6d}  z>1 {(m & hi).sum():5d}")
    print(f"total {len(t)} secure, {len(u)} unique objects (1 arcsec); per survey after dedup:",
          dict(zip(*np.unique(u["SURVEY"], return_counts=True))))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    u.write(a.out, overwrite=True)
    print("->", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
