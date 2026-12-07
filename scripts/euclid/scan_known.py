"""Scan mode at the known clusters of a Euclid field with a given calibration, without footprint.

    PYTHONPATH=<repo> python scripts/euclid/scan_known.py --calib CAL --galaxies TABLE --targets T --out OUT

One region holds the whole field (EDF-F is one contiguous area); without a footprint rema takes the
coverage as complete (mask fractions 0), as in the calibration. rema.modes.scan.run_scan at the target
positions; the output joins the target columns (INPUT_*) with the scan columns (LAMBDA, Z_LAMBDA, ...).
Then prints, per source and redshift range, the median and NMAD of (z_lambda - z)/(1 + z) for targets with
LAMBDA >= 10.
"""

import argparse
import logging
import sys

import numpy as np
from astropy.table import Table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--calib", required=True)
    p.add_argument("--galaxies", required=True)
    p.add_argument("--targets", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=128)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    from rema.calibration import Calibration
    from rema.io.legacy import read_galaxies
    from rema.modes.common import Region
    from rema.modes.positions import join_to_input
    from rema.modes.scan import run_scan

    cal = Calibration.read(a.calib)
    cfg = cal.config
    t = Table.read(a.targets)
    for k in t.colnames:
        if t[k].dtype.kind == "S":
            t[k] = np.char.strip(np.asarray(t[k]).astype(str))
    gal = read_galaxies(a.galaxies, None, cfg)
    reg = Region.build(gal, cal.rs, cfg, footprint=None, zredcorr=cal.zredcorr, bkg=cal.bkg,
                       zlcorr=cal.zlcorr, zbkg=cal.zbkg, wcen_params=cal.wcen)
    ra, dec = np.asarray(t["RA"], float), np.asarray(t["DEC"], float)
    cat, mem = run_scan(reg, ra, dec, ids=np.arange(len(t)), batch=a.batch)
    joined = join_to_input({k: np.asarray(t[k]) for k in t.colnames}, cat, len(t))
    out = Table({k: v for k, v in joined.items() if np.ndim(v) <= 2})
    out.write(a.out, overwrite=True)

    lam, zl, z = np.asarray(out["LAMBDA"], float), np.asarray(out["Z_LAMBDA"], float), np.asarray(out["INPUT_Z"], float)
    src = np.asarray(out["INPUT_SOURCE"]).astype(str)
    ok = np.asarray(out["SCANNED"], bool) & (lam >= 10) & (zl > 0)
    rows = []
    for name in ["secure", "MaDCoWS2", "WH24", "DES-Y1-RM"]:
        s = np.asarray(out["INPUT_SECURE"], bool) if name == "secure" else src == name
        for lo, up in ((0.1, 0.75), (0.75, 1.0), (1.0, 1.6)):
            m = ok & s & (z >= lo) & (z < up)
            n_all = (s & (z >= lo) & (z < up)).sum()
            if m.sum() == 0:
                rows.append(f"{name:10s} {lo:.2f}-{up:.2f}: {n_all:4d} targets, 0 with lambda >= 10")
                continue
            dz = (zl[m] - z[m]) / (1 + z[m])
            nmad = 1.4826 * np.median(np.abs(dz - np.median(dz)))
            rows.append(f"{name:10s} {lo:.2f}-{up:.2f}: {n_all:4d} targets, {m.sum():4d} with lambda >= 10; "
                        f"dz/(1+z) median {np.median(dz):+.3f} NMAD {nmad:.3f} |dz|>0.15: {np.mean(np.abs(dz) > 0.15):.2f}")
    print("\n".join(rows))
    open(a.out.replace(".fits", "_summary.txt"), "w").write("\n".join(rows) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
