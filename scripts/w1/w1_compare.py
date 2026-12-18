"""Compare the W1 scan test with the griz scan of the public catalogues, per redshift bin.

    python scripts/w1/w1_compare.py RUNDIR --baseline DIR [--external DIR] [--out DIR]

RUNDIR holds ``scan/<variant>/<catalogue>.fits`` (scripts/w1/w1_test.sh); the baseline is the
production griz scan, ``rema_dr11_v0.2.0_scan_public/<catalogue>.fits.gz``, restricted to the
clusters of the W1 positions (matched on INPUT_ROW). A cluster is good when SCANNED, LAMBDA > 0
and MASKFRAC < 0.2. Spectroscopic cluster redshifts are those typed ``spec`` in the ACT DR5 and
DR6 catalogues (``redshiftType``); the other catalogues enter only the richness fractions.

Writes ``compare.json`` and ``compare.png`` in ``--out`` (default RUNDIR/compare) and prints:

1. per catalogue, variant and bin of literature redshift: good clusters, the fraction with
   LAMBDA >= 20, and for spectroscopic redshifts the median and NMAD of (Z_LAMBDA - z)/(1 + z) and
   the fraction beyond 0.1;
2. below z = 0.85, the median ratio of LAMBDA to the griz LAMBDA;
3. at the random positions, the fraction with LAMBDA >= 10 and >= 20 per bin of Z_LAMBDA.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ZB = [0.1, 0.3, 0.6, 0.9, 1.0, 1.1, 1.2, 1.4, 1.8]
CATS = ("act_dr6", "act_dr5", "spt_2500d", "erass1")
SPEC_SRC = {"act_dr6": ("DR6_cluster-catalog_v1.0.fits", "redshiftType"),
            "act_dr5": ("ACT_DR5_cluster-catalog_v1.1.fits", "redshiftType")}
COLOURS = {"griz": "#52514e", "w1_z09": "#1baf7a", "w1_z14": "#2a78d6", "w1_z14s": "#6250d6",
           "w1_z14_nopsf": "#eb6834"}


def _read(path):
    from astropy.io import fits

    with fits.open(path) as h:
        d = h["CLUSTERS"].data
        cols = ("INPUT_ROW", "INPUT_Z", "LAMBDA", "Z_LAMBDA", "MASKFRAC", "SCANNED")
        return {c: np.asarray(d[c]) for c in cols}


def _nmad(x):
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else float("nan")


def _spec(cat, ext):
    """Return the mask of spectroscopic redshifts per original row, or None."""
    if cat not in SPEC_SRC:
        return None
    from astropy.table import Table

    f, col = SPEC_SRC[cat]
    return np.char.strip(np.asarray(Table.read(Path(ext) / f)[col]).astype(str)) == "spec"


def stats(t, spec):
    good = t["SCANNED"].astype(bool) & (t["LAMBDA"] > 0) & (t["MASKFRAC"] < 0.2)
    z = t["INPUT_Z"].astype(float)
    rows = []
    for lo, hi in zip(ZB[:-1], ZB[1:]):
        m = good & (z >= lo) & (z < hi)
        r = {"z_lo": lo, "z_hi": hi, "n": int(m.sum()),
             "f20": float(np.mean(t["LAMBDA"][m] >= 20)) if m.sum() else None}
        if spec is not None:
            s = m & spec[t["INPUT_ROW"].astype(int)]
            dz = (t["Z_LAMBDA"][s] - z[s]) / (1 + z[s])
            r.update(n_spec=int(s.sum()), bias=float(np.median(dz)) if s.sum() else None,
                     nmad=_nmad(dz) if s.sum() else None,
                     f_out=float(np.mean(np.abs(dz) > 0.1)) if s.sum() else None)
        rows.append(r)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("rundir")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--external", required=True, help="the external catalogues (ACT redshift types)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    run = Path(a.rundir)
    out = Path(a.out or run / "compare")
    out.mkdir(parents=True, exist_ok=True)
    variants = sorted(p.name for p in (run / "scan").iterdir() if p.is_dir())
    res = {"clusters": {}, "ratio": {}, "random": {}}
    f = lambda v, fmt: "   -  " if v is None else format(v, fmt)
    for cat in CATS:
        spec = _spec(cat, a.external)
        tabs = {v: _read(run / "scan" / v / f"{cat}.fits") for v in variants}
        rows_in = tabs[variants[0]]["INPUT_ROW"]
        base = _read(Path(a.baseline) / f"{cat}.fits.gz")
        idx = np.searchsorted(base["INPUT_ROW"], rows_in)
        tabs = {"griz": {k: v[idx] for k, v in base.items()}, **tabs}
        res["clusters"][cat] = {v: stats(t, spec) for v, t in tabs.items()}
        print(f"\n== {cat}: {rows_in.size} positions")
        print("   z bin      " + "".join(f"{v:>34s}" for v in tabs))
        print("              " + "".join(f"{'n  f20  bias   nmad  fout':>34s}" for _ in tabs))
        for k in range(len(ZB) - 1):
            line = f"   {ZB[k]:.1f}-{ZB[k + 1]:.1f}   "
            for v in tabs:
                r = res["clusters"][cat][v][k]
                line += (f"   {r['n']:4d} {f(r['f20'], '.2f')} {f(r.get('bias'), '+.3f')} "
                         f"{f(r.get('nmad'), '.3f')} {f(r.get('f_out'), '.2f')}").rjust(34)
            print(line)
        # Richness against griz below z = 0.85.
        g = tabs["griz"]
        ok0 = g["SCANNED"].astype(bool) & (g["LAMBDA"] >= 10) & (g["MASKFRAC"] < 0.2) & (g["INPUT_Z"] < 0.85)
        res["ratio"][cat] = {}
        for v in variants:
            ok = ok0 & (tabs[v]["LAMBDA"] > 0)
            lr = np.log(tabs[v]["LAMBDA"][ok] / g["LAMBDA"][ok])
            res["ratio"][cat][v] = [float(np.exp(np.median(lr))), _nmad(lr), int(ok.sum())]
        print("   lambda / lambda_griz at z < 0.85 (griz lambda >= 10): " + ", ".join(
            f"{v} {r[0]:.3f} (scatter {r[1]:.2f} dex_e, {r[2]})" for v, r in res["ratio"][cat].items()))
    print("\n== random positions: fraction with LAMBDA >= 10 / >= 20 per bin of Z_LAMBDA")
    for v in variants:
        t = _read(run / "scan" / v / "random.fits")
        good = t["SCANNED"].astype(bool) & (t["LAMBDA"] > 0) & (t["MASKFRAC"] < 0.2)
        n = int((t["SCANNED"].astype(bool) & (t["MASKFRAC"] < 0.2)).sum())
        rows = []
        for lo, hi in zip(ZB[:-1], ZB[1:]):
            m = good & (t["Z_LAMBDA"] >= lo) & (t["Z_LAMBDA"] < hi)
            rows.append([lo, hi, float(np.sum(m & (t["LAMBDA"] >= 10)) / n), float(np.sum(m & (t["LAMBDA"] >= 20)) / n)])
        res["random"][v] = {"n": n, "rows": rows}
        print(f"   {v:14s} n={n}: " + "  ".join(f"{r[0]:.1f}-{r[1]:.1f} {r[2]:.4f}/{r[3]:.4f}" for r in rows))
    (out / "compare.json").write_text(json.dumps(res, indent=1))
    figure(res, out)
    print(f"\nwrote {out}")


def figure(res, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = res["clusters"]["act_dr6"]
    zc = [0.5 * (r["z_lo"] + r["z_hi"]) for r in d["griz"]]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for v, rows in d.items():
        kw = dict(color=COLOURS.get(v, "#888"), lw=2 if v in ("griz", "w1_z14") else 1.3, marker="o", ms=4, label=v)
        ax[0].plot(zc, [r["f20"] for r in rows], **kw)
        ax[1].plot(zc, [np.nan if r["bias"] is None else r["bias"] for r in rows], **kw)
        ax[2].plot(zc, [np.nan if r["nmad"] is None else r["nmad"] for r in rows], **kw)
    ax[0].set(xlabel="ACT DR6 redshift", ylabel="fraction with lambda >= 20")
    ax[1].set(xlabel="ACT DR6 spectroscopic redshift", ylabel="median (z_lambda - z)/(1+z)")
    ax[1].axhline(0, color="#52514e", lw=0.8)
    ax[2].set(xlabel="ACT DR6 spectroscopic redshift", ylabel="NMAD of (z_lambda - z)/(1+z)")
    ax[0].legend(frameon=False, fontsize=9)
    for x in ax:
        x.grid(True, color="#e4e3df", lw=0.6)
        for s in ("top", "right"):
            x.spines[s].set_visible(False)
    fig.savefig(out / "compare.png", dpi=150)


if __name__ == "__main__":
    sys.exit(main())
