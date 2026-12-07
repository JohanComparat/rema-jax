"""DESI DR1 spectroscopic redshifts in a sky box (NOIRLab Data Lab TAP, table desi_dr1.zpix) as a Euclid spec-z table.

    python scripts/euclid/specz_desi.py --box 262 277.1 63 69 --out $EUCLID_Q1/specz/specz_EDF-N_v2.fits

Downloads (or reads with --csv) targetid, RA, Dec, z, deltachi2, survey, program and the main/SV1/SV3 target bits of
galaxies with zwarn = 0 and spectype GALAXY; keeps zcat_primary entries with deltachi2 > 25 (the DESI criterion for
a secure redshift). Output columns as specz_archives.py: RA, DEC, Z, SURVEY ("DESI-DR1-<survey>"), QUAL (deltachi2 as
text), ZTYPE "fibre", PASSIVE = LRG target (bit 0 of desi_target, sv1_desi_target or sv3_desi_target).
"""
import argparse
import os
import subprocess

import numpy as np
from astropy.table import Table

TAP = "https://datalab.noirlab.edu/tap/sync"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--box", nargs=4, type=float, required=True, metavar=("RA0", "RA1", "DEC0", "DEC1"))
    p.add_argument("--out", required=True)
    p.add_argument("--csv", help="read this CSV instead of querying (written next to --out otherwise)")
    a = p.parse_args()
    r0, r1, d0, d1 = a.box
    csv = a.csv or os.path.splitext(os.path.expanduser(a.out))[0] + "_desi_dr1.csv"
    if not a.csv:
        q = ("SELECT targetid, mean_fiber_ra AS ra, mean_fiber_dec AS dec, z, zerr, deltachi2, survey, program, "
             "desi_target, sv1_desi_target, sv3_desi_target, zcat_primary FROM desi_dr1.zpix "
             f"WHERE mean_fiber_ra BETWEEN {r0} AND {r1} AND mean_fiber_dec BETWEEN {d0} AND {d1} "
             "AND zwarn=0 AND spectype='GALAXY'")
        subprocess.run(["curl", "-s", "-m", "900", "--data-urlencode", f"QUERY={q}", "--data-urlencode", "LANG=ADQL",
                        "--data-urlencode", "FORMAT=csv", "--data-urlencode", "REQUEST=doQuery", TAP, "-o", csv],
                       check=True)
    d = Table.read(csv, format="ascii.csv")
    prim = np.asarray(d["zcat_primary"]).astype(str) == "t"
    ok = prim & (np.asarray(d["deltachi2"], float) > 25)
    d = d[ok]
    lrg = np.zeros(len(d), bool)
    for c in ("desi_target", "sv1_desi_target", "sv3_desi_target"):
        lrg |= (np.asarray(d[c]).astype(np.int64) & 1) > 0
    out = Table({"RA": np.asarray(d["ra"], float), "DEC": np.asarray(d["dec"], float), "Z": np.asarray(d["z"], float),
                 "SURVEY": np.array([f"DESI-DR1-{s}" for s in np.asarray(d["survey"]).astype(str)]),
                 "QUAL": np.array([f"{x:.0f}" for x in np.asarray(d["deltachi2"], float)]),
                 "ZTYPE": np.full(len(d), "fibre"), "PASSIVE": lrg})
    out.write(os.path.expanduser(a.out), overwrite=True)
    print(f"{prim.sum()} primary, {len(out)} with deltachi2 > 25; LRG targets {lrg.sum()}; z > 0.8: "
          f"{(out['Z'] > 0.8).sum()} (LRG {(lrg & (out['Z'] > 0.8)).sum()}), z > 1: {(out['Z'] > 1).sum()} "
          f"(LRG {(lrg & (out['Z'] > 1)).sum()})")


if __name__ == "__main__":
    main()
