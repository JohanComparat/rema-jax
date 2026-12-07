"""Spec-z subset for the calibration: all spec-z below ZCUT; above it only cluster members (within RAD
arcmin of a known cluster of clusters_<FIELD>.fits, SECURE or MaDCoWS2, with |dz| < DZ (1 + z)) and
passive galaxies (PASSIVE). Writes $EUCLID_Q1/specz/specz_<FIELD>_calibseeds.fits.

    python specz_cluster_seeds.py [--field EDF-F] [--zcut 0.75] [--rad 1.0] [--dz 0.02] [--no-madcows]
"""
import argparse
import os
import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree

# Root of the Euclid Q1 work directory.
Q1 = os.path.expanduser(os.environ.get("EUCLID_Q1", "~/data/Euclid/Q1"))


def xyz(r, d):
    r, d = np.radians(r), np.radians(d)
    return np.stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)], 1)


p = argparse.ArgumentParser()
p.add_argument("--field", default="EDF-F")
p.add_argument("--zcut", type=float, default=0.75)
p.add_argument("--rad", type=float, default=1.0, help="arcmin")
p.add_argument("--dz", type=float, default=0.02)
p.add_argument("--no-madcows", action="store_true")
a = p.parse_args()
D = Q1
s = Table.read(f"{D}/specz/specz_{a.field}_v2.fits")
c = Table.read(f"{D}/clusters/clusters_{a.field}.fits")
c["SOURCE"] = np.char.strip(np.asarray(c["SOURCE"]).astype(str))
use = np.asarray(c["SECURE"], bool)
if not a.no_madcows:
    use |= c["SOURCE"] == "MaDCoWS2"
c = c[use & np.isfinite(c["Z"])]
tree = cKDTree(xyz(np.asarray(c["RA"]), np.asarray(c["DEC"])))
member = np.zeros(len(s), bool)
src = np.full(len(s), "", "U12")
zs, zc = np.asarray(s["Z"], float), np.asarray(c["Z"], float)
for i, nb in enumerate(tree.query_ball_point(xyz(np.asarray(s["RA"], float), np.asarray(s["DEC"], float)), np.radians(a.rad / 60))):
    for j in nb:
        if abs(zs[i] - zc[j]) < a.dz * (1 + zc[j]):
            member[i] = True
            src[i] = c["SOURCE"][j]
            break
hi = np.asarray(s["Z"]) >= a.zcut
keep = ~hi | member | np.asarray(s["PASSIVE"])
s["IN_CLUSTER"] = member
s["CLUSTER_SRC"] = src
out = s[keep]
out.write(f"{D}/specz/specz_{a.field}_calibseeds.fits", overwrite=True)
print(f"{a.field}: {len(c)} clusters used; spec-z {len(s)}, of which z >= {a.zcut}: {hi.sum()}; kept above: "
      f"{(hi & keep).sum()} (cluster members {(hi & member).sum()}, passive {(hi & np.asarray(s['PASSIVE'])).sum()})")
for lo, up in ((0.75, 0.9), (0.9, 1.1), (1.1, 1.3), (1.3, 1.6)):
    m = (s["Z"] >= lo) & (s["Z"] < up)
    print(f"  {lo:.2f}-{up:.2f}: members {(m & member).sum():4d}  passive {(m & np.asarray(s['PASSIVE'])).sum():3d}  "
          f"by source {dict(zip(*np.unique(src[m & member], return_counts=True)))}")
