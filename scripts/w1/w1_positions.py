"""Positions for the scan test of the W1 study: the public cluster catalogues cut to the test
blocks, and random positions over the blocks.

    python scripts/w1/w1_positions.py OUTDIR --inputs DIR --box "RA0 RA1 DEC0 DEC1" [--box ...]
        [--only act_dr6 act_dr5 spt_2500d erass1] [--nrandom-factor 3] [--seed 1]

Writes ``OUTDIR/<name>.fits`` (the rows of ``DIR/<name>.fits``, made by
scripts/scan/public_catalogues.py, inside the boxes) and ``OUTDIR/random.fits`` (RA, DEC, uniform on
the sphere within the boxes, ``--nrandom-factor`` times the number of clusters of all the
catalogues; Z = -1).
"""

import argparse
import sys
from pathlib import Path

import numpy as np


def main(argv=None):
    from rema.io.tables import read_table, write_table
    from rema.sky.regions import Box

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("outdir")
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--box", action="append", required=True)
    ap.add_argument("--only", nargs="+", default=["act_dr6", "act_dr5", "spt_2500d", "erass1"])
    ap.add_argument("--nrandom-factor", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    boxes = [Box(*map(float, s.split())) for s in a.box]
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    ntot = 0
    for name in a.only:
        t = read_table(Path(a.inputs) / f"{name}.fits")
        keep = np.zeros(t["RA"].size, bool)
        for b in boxes:
            keep |= b.contains(t["RA"], t["DEC"])
        write_table(out / f"{name}.fits", {k: v[keep] for k, v in t.items()}, extname="POSITIONS")
        ntot += int(keep.sum())
        print(f"{name}: {keep.sum()} of {keep.size}")
    rng = np.random.default_rng(a.seed)
    area = np.array([b.area_deg2() for b in boxes])
    n = rng.multinomial(int(a.nrandom_factor * ntot), area / area.sum())
    ra, dec = [], []
    for b, k in zip(boxes, n):
        ra.append(rng.uniform(b.ra_min, b.ra_max, k) % 360.0)
        s0, s1 = np.sin(np.radians(b.dec_min)), np.sin(np.radians(b.dec_max))
        dec.append(np.degrees(np.arcsin(rng.uniform(s0, s1, k))))
    ra, dec = np.concatenate(ra), np.concatenate(dec)
    write_table(out / "random.fits", {"RA": ra, "DEC": dec, "Z": np.full(ra.size, -1.0),
                                      "ROW": np.arange(ra.size, dtype=float)}, extname="POSITIONS")
    print(f"random: {ra.size}")


if __name__ == "__main__":
    sys.exit(main())
