"""Diagnostics of the WISE W1 forced photometry of DR11 for red-sequence cluster finding above z = 0.9.

    python scripts/w1/w1_diagnostics.py measure OUTDIR --box "RA0 RA1 DEC0 DEC1" [--box ...]
        [--dr11 DIR] [--config scripts/w1/w1_dr11.yaml] [--clusters FILE ...]
    python scripts/w1/w1_diagnostics.py report OUTDIR [--no-forecast]

``measure`` reads the sweeps overlapping the boxes, selects the galaxies as ``rema ingest`` does
with the configuration (g, r, i, z, W1; z-band S/N >= 5) and writes in OUTDIR:

- ``depth.fits``: per sweep, the number of galaxies, the 5th, 50th and 95th percentiles of the
  5-sigma W1 depth of a point source (AB mag, from PSFDEPTH_W1) and the ecliptic latitude of the
  sweep centre;
- ``snr.npz``: counts of galaxies in bins of z magnitude and W1 S/N, and of z magnitude and
  FRACFLUX_W1 (the flux of the neighbours in units of the galaxy's own flux, the blending);
- ``specz.fits``: the galaxies with a spectroscopic redshift above ``--zspec-min``;
- ``cluster_galaxies.fits``: the objects within ``--rmax`` h^-1 Mpc of the clusters of the
  ``--clusters`` tables (columns RA, DEC, Z; the inputs of scripts/scan/public_catalogues.py),
  with the cluster row, the projected distance and TYPE (0 for PSF: these objects pass every
  other cut, and are kept here only), and ``clusters.fits``, the clusters used.

``report`` prints the tables of the four diagnostics, writes them to ``summary.json`` and draws
``snr.png``, ``specz_colours.png``, ``cluster_stacks.png`` and ``forecast.png``:

1. W1 S/N and blending against z magnitude;
2. i-z and z-W1 of the spectroscopic red galaxies against redshift, with the template;
3. the excess of galaxies around the clusters in z-W1, relative to the template colour at the
   cluster redshift, in bins of cluster redshift, and the share of that excess typed PSF;
4. the zred of mock red-sequence galaxies at the measured depths, with and without W1.

Magnitudes are AB and dereddened; lengths are in h^-1 Mpc (Omega_m = 0.3).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

MAG_EDGES = np.arange(18.0, 24.01, 0.5)
SNR_EDGES = np.concatenate([[-np.inf], np.arange(-2.0, 3.01, 0.05)])      # log10 S/N; first bin: S/N <= 0.01
FRAC_EDGES = np.concatenate([[-np.inf], np.arange(-2.0, 2.01, 0.05), [np.inf]])   # log10 FRACFLUX_W1
ZBINS = np.round(np.arange(0.3, 1.501, 0.1), 2)
RED_TOL = 0.3            # red galaxies: r - z within this of the template
R_IN, R_BKG = 0.5, (1.5, 3.0)       # h^-1 Mpc: cluster aperture and background annulus
# Categorical colours (blue, orange, aqua) and the neutrals of the figures.
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"


def _boxes(items):
    from rema.sky.regions import Box, sky_union

    boxes = [Box(*map(float, s.split())) for s in items]
    return sky_union(boxes)


def _mags(flux):
    """Return AB magnitudes of dereddened fluxes in nanomaggies (NaN for non-positive fluxes)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(flux > 0, 22.5 - 2.5 * np.log10(flux), np.nan)


def _template(cfg):
    """Return the redshifts and adjacent colours (g-r, r-i, i-z, z-W1) of the configured template."""
    from importlib import resources

    from astropy.io import fits

    name = cfg.model.template
    path = name if name.endswith((".fits", ".fit")) else str(
        resources.files("rema.data").joinpath(f"colors_{name}.fits"))
    with fits.open(path) as h:
        return np.asarray(h[1].data["Z"], float), np.asarray(h[1].data["COLOR"], float)


def _template_colour(cfg, z, j):
    tz, tc = _template(cfg)
    return np.interp(z, tz, tc[:, j])


def load_sweep(sweep, cfg):
    """Return the table of one sweep (``rema ingest`` selection, PSF types kept) with FRACFLUX_W1 and PSFDEPTH_W1 added."""
    from rema.io import legacy as L
    from rema.io.tables import read_table

    t = L.ingest_sweep(sweep, cfg.replace(survey={"reject_psf": False}))
    x = read_table(sweep, ["RELEASE", "BRICKID", "OBJID", "FRACFLUX_W1", "PSFDEPTH_W1"])
    ids = L.ls_id(x["RELEASE"], x["BRICKID"], x["OBJID"])
    rows = np.flatnonzero(np.isin(ids, t["ID"]))
    if not np.array_equal(ids[rows], t["ID"]):
        raise ValueError(f"{sweep}: the galaxy table is not in sweep order")
    t["FRACFLUX_W1"] = x["FRACFLUX_W1"][rows].astype(np.float32)
    t["PSFDEPTH_W1"] = x["PSFDEPTH_W1"][rows].astype(np.float32)
    return t


def measure(a):
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    from rema.config import RemaConfig
    from rema.io.legacy import concat
    from rema.io.tables import read_table, write_table
    from rema.model.cosmo import CosmoTable
    from rema.sky.regions import sweep_box, sweeps_overlapping

    cfg = RemaConfig.from_yaml(a.config)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    sky = _boxes(a.box)
    sweeps = [p for p in sweeps_overlapping(sky, Path(a.dr11) / "sweep" / "11.0")
              if not p.name.endswith("-pz.fits")]
    if not sweeps:
        raise FileNotFoundError(f"no sweep of {a.dr11} overlaps {a.box}")
    cosmo = CosmoTable.create()

    # Clusters of the input tables inside the boxes, with the radius of their galaxy cut-out.
    cl = {k: [] for k in ("RA", "DEC", "Z", "CAT", "ROW")}
    for k, f in enumerate(a.clusters or []):
        c = read_table(f)
        z = np.asarray(c["Z"], float)
        keep = np.isfinite(z) & (z >= a.zcl_min) & (z < a.zcl_max) & sky.contains(c["RA"], c["DEC"])
        for name, v in (("RA", c["RA"]), ("DEC", c["DEC"]), ("Z", z), ("ROW", np.arange(z.size))):
            cl[name].append(np.asarray(v, float)[keep])
        cl["CAT"].append(np.full(int(keep.sum()), k))
    cl = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cl.items()}
    cl_rad = a.rmax / np.asarray(cosmo.mpc_per_deg(cl["Z"]), float) if cl["Z"].size else np.zeros(0)
    print(f"{len(sweeps)} sweeps, {cl['Z'].size} clusters at {a.zcl_min} <= z < {a.zcl_max}", flush=True)

    depth, spec, clgal = [], [], []
    h_snr = np.zeros((MAG_EDGES.size - 1, SNR_EDGES.size - 1))
    h_frac = np.zeros((MAG_EDGES.size - 1, FRAC_EDGES.size - 1))
    for s in sweeps:
        everything = load_sweep(s, cfg)
        inside = sky.contains(everything["RA"], everything["DEC"])
        everything = {k: v[inside] for k, v in everything.items()}
        galaxy = everything["TYPE"] != 0 if cfg.survey.reject_psf else np.ones(inside.sum(), bool)
        t = {k: v[galaxy] for k, v in everything.items()}
        n = t["ID"].size
        b = sweep_box(s)
        centre = SkyCoord(0.5 * (b.ra_min + b.ra_max) * u.deg, 0.5 * (b.dec_min + b.dec_max) * u.deg)
        pd = t["PSFDEPTH_W1"][t["PSFDEPTH_W1"] > 0]
        d5 = 22.5 - 2.5 * np.log10(5.0 / np.sqrt(pd)) if pd.size else np.full(1, np.nan)
        depth.append((s.name, n, *np.nanpercentile(d5, [5, 50, 95]),
                      float(centre.barycentrictrueecliptic.lat.deg)))
        snr = t["FLUX"][:, 4] * np.sqrt(t["FLUX_IVAR"][:, 4])
        with np.errstate(divide="ignore", invalid="ignore"):
            ls = np.where(snr > 0.01, np.log10(snr), -np.inf)
            lf = np.where(t["FRACFLUX_W1"] > 0, np.log10(t["FRACFLUX_W1"]), -np.inf)
        h_snr += np.histogram2d(t["REFMAG"], ls, bins=[MAG_EDGES, SNR_EDGES])[0]
        h_frac += np.histogram2d(t["REFMAG"], lf, bins=[MAG_EDGES, FRAC_EDGES])[0]
        keep = t["ZSPEC"] > a.zspec_min
        spec.append({k: v[keep] for k, v in t.items()})
        # Galaxies around the clusters whose cut-out reaches this sweep.
        near = np.flatnonzero(b.buffered(float(cl_rad.max()) if cl_rad.size else 0.0)
                              .contains(cl["RA"], cl["DEC"])) if cl_rad.size else []
        cosd = np.cos(np.radians(everything["DEC"]))
        for j in near:
            dra = (everything["RA"] - cl["RA"][j] + 180.0) % 360.0 - 180.0
            sep = np.hypot(dra * cosd, everything["DEC"] - cl["DEC"][j])
            m = np.flatnonzero(sep < cl_rad[j])
            if m.size:
                g = {k: everything[k][m] for k in ("ID", "FLUX", "FLUX_IVAR", "REFMAG", "FRACFLUX_W1", "TYPE")}
                g["CLUSTER"] = np.full(m.size, j, np.int32)
                g["R"] = (sep[m] * float(cosmo.mpc_per_deg(cl["Z"][j]))).astype(np.float32)
                clgal.append(g)
        print(f"{s.name}: {n} galaxies, {int(keep.sum())} with ZSPEC > {a.zspec_min}, "
              f"{len(near)} clusters", flush=True)

    names = ("NAME", "NGAL", "W1DEPTH05", "W1DEPTH50", "W1DEPTH95", "ECL_LAT")
    cols = {k: np.asarray(v) for k, v in zip(names, zip(*depth))}
    cols["NAME"] = cols["NAME"].astype(str)
    write_table(out / "depth.fits", cols, extname="DEPTH")
    np.savez(out / "snr.npz", snr=h_snr, frac=h_frac)
    write_table(out / "specz.fits", concat(spec), header={"CONFIG": str(a.config)}, extname="SPECZ")
    if cl["Z"].size:
        write_table(out / "clusters.fits", cl, header={"FILES": " ".join(Path(f).name for f in a.clusters)[:60]},
                    extname="CLUSTERS")
        write_table(out / "cluster_galaxies.fits", concat(clgal), extname="GALAXIES")
    (out / "measure.json").write_text(json.dumps(
        {"config": str(a.config), "boxes": a.box, "nsweeps": len(sweeps), "rmax": a.rmax,
         "clusters": [str(f) for f in a.clusters or []]}, indent=1))


# --------------------------------------------------------------------------- report
def _hist_quantile(h, edges, q):
    """Return the quantile ``q`` of each row of the histogram ``h`` (bin centres; first and open bins at their finite edge)."""
    c = np.cumsum(h, axis=1)
    tot = c[:, -1]
    lo = np.where(np.isfinite(edges[:-1]), edges[:-1], edges[1:])
    hi = np.where(np.isfinite(edges[1:]), edges[1:], edges[:-1])
    mid = 0.5 * (lo + hi)
    idx = np.array([np.searchsorted(c[i], q * tot[i]) if tot[i] > 0 else 0 for i in range(h.shape[0])])
    return np.where(tot > 0, mid[np.clip(idx, 0, mid.size - 1)], np.nan)


def _nmad(x):
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if np.size(x) else float("nan")


def report_snr(out):
    """Return the table of W1 S/N and blending per bin of z magnitude."""
    from rema.io.tables import read_table

    h = np.load(out / "snr.npz")
    hs, hf = h["snr"], h["frac"]
    n = hs.sum(axis=1)
    above = lambda x: hs[:, SNR_EDGES[:-1] >= np.log10(x) - 1e-9].sum(axis=1) / np.maximum(n, 1)
    d = read_table(out / "depth.fits")
    rows = {"mag_lo": MAG_EDGES[:-1].tolist(), "n": n.tolist(),
            "snr_median": (10 ** _hist_quantile(hs, SNR_EDGES, 0.5)).tolist(),
            "frac_snr3": above(3.0).tolist(), "frac_snr5": above(5.0).tolist(),
            "fracflux_median": (10 ** _hist_quantile(hf, FRAC_EDGES, 0.5)).tolist()}
    w = d["NGAL"] / max(d["NGAL"].sum(), 1)
    res = {"table": rows, "ngal": int(d["NGAL"].sum()),
           "w1_depth_median": float(np.sum(w * d["W1DEPTH50"])),
           "w1_depth_sweeps_min_max": [float(d["W1DEPTH50"].min()), float(d["W1DEPTH50"].max())]}
    print(f"\n1. W1 S/N of {res['ngal']} galaxies with z-band S/N >= 5; median 5-sigma W1 depth "
          f"{res['w1_depth_median']:.2f} (sweeps: {res['w1_depth_sweeps_min_max'][0]:.2f} to "
          f"{res['w1_depth_sweeps_min_max'][1]:.2f})")
    print("   z mag        N   med S/N  S/N>3  S/N>5  med FRACFLUX_W1")
    for i in range(n.size):
        print(f"   {MAG_EDGES[i]:.1f}-{MAG_EDGES[i + 1]:.1f} {int(n[i]):9d} {rows['snr_median'][i]:7.1f} "
              f"{rows['frac_snr3'][i]:6.2f} {rows['frac_snr5'][i]:6.2f} {rows['fracflux_median'][i]:8.2f}")
    return res


def report_specz(out, cfg):
    """Return the colours of the spectroscopic red galaxies per redshift bin, against the template."""
    from rema.io.legacy import SURVEYS
    from rema.io.tables import read_table
    from rema.model.profiles import MStar

    t = read_table(out / "specz.fits")
    mag = _mags(t["FLUX"].astype(float))
    z = t["ZSPEC"].astype(float)
    ms = np.asarray(MStar(cfg.model.mstar)(np.clip(z, 0.01, 1.5)), float)
    rz = mag[:, 1] - mag[:, 3]
    rz_t = _template_colour(cfg, z, 1) + _template_colour(cfg, z, 2)
    red = np.isfinite(rz) & (np.abs(rz - rz_t) < RED_TOL) & (t["REFMAG"] < ms + 1.75)
    snr_w1 = t["FLUX"][:, 4] * np.sqrt(t["FLUX_IVAR"][:, 4])
    desi = t["ZSPEC_SRC"] == SURVEYS.index("DESI") + 1
    rows = []
    print("\n2. Spectroscopic red galaxies (r-z within "
          f"{RED_TOL} of the template, brighter than m* + 1.75): observed minus template")
    print("   z         N(all)  N(red)   i-z: med  NMAD   z-W1: med  NMAD  NMAD(blend<0.2) NMAD(>1)  "
          "med W1 S/N  DESI")
    for lo, hi in zip(ZBINS[:-1], ZBINS[1:]):
        m = (z >= lo) & (z < hi)
        r = m & red
        row = {"z_lo": float(lo), "z_hi": float(hi), "n_all": int(m.sum()), "n_red": int(r.sum())}
        if r.sum() >= 10:
            d_iz = (mag[r, 2] - mag[r, 3]) - _template_colour(cfg, z[r], 2)
            d_zw = (mag[r, 3] - mag[r, 4]) - _template_colour(cfg, z[r], 3)
            ok = np.isfinite(d_zw)
            fr = t["FRACFLUX_W1"][r][ok]
            row.update(iz_median=float(np.nanmedian(d_iz)), iz_nmad=_nmad(d_iz[np.isfinite(d_iz)]),
                       zw1_median=float(np.median(d_zw[ok])), zw1_nmad=_nmad(d_zw[ok]),
                       zw1_nmad_isolated=_nmad(d_zw[ok][fr < 0.2]) if np.sum(fr < 0.2) >= 10 else None,
                       zw1_nmad_blended=_nmad(d_zw[ok][fr > 1.0]) if np.sum(fr > 1.0) >= 10 else None,
                       zw1_template=float(_template_colour(cfg, 0.5 * (lo + hi), 3)),
                       iz_template=float(_template_colour(cfg, 0.5 * (lo + hi), 2)),
                       w1_snr_median=float(np.median(snr_w1[r])), frac_desi=float(np.mean(desi[r])))
            f = lambda v: "   -  " if v is None else f"{v:6.3f}"
            print(f"   {lo:.1f}-{hi:.1f} {row['n_all']:8d} {row['n_red']:7d}   {row['iz_median']:+.3f} "
                  f"{row['iz_nmad']:.3f}     {row['zw1_median']:+.3f} {row['zw1_nmad']:.3f}  "
                  f"{f(row['zw1_nmad_isolated'])}     {f(row['zw1_nmad_blended'])}   "
                  f"{row['w1_snr_median']:8.1f}  {row['frac_desi']:.2f}")
        else:
            print(f"   {lo:.1f}-{hi:.1f} {row['n_all']:8d} {row['n_red']:7d}")
        rows.append(row)
    return {"bins": rows}


def report_clusters(out, cfg, dmag=1.0):
    """Return the excess of galaxies around the clusters in z-W1 and i-z, relative to the template, per redshift bin."""
    from rema.io.tables import read_table
    from rema.model.profiles import MStar

    if not (out / "cluster_galaxies.fits").exists():
        return None
    cl = read_table(out / "clusters.fits")
    g = read_table(out / "cluster_galaxies.fits")
    zc = cl["Z"][g["CLUSTER"]]
    ms = np.asarray(MStar(cfg.model.mstar)(np.clip(zc, 0.01, 1.5)), float)
    mag = _mags(g["FLUX"].astype(float))
    psf = g["TYPE"] == 0
    bright = (g["REFMAG"] < ms + dmag) & ~psf
    bright_psf = (g["REFMAG"] < ms + dmag) & psf
    inner = g["R"] < R_IN
    outer = (g["R"] >= R_BKG[0]) & (g["R"] < R_BKG[1])
    scale = R_IN**2 / (R_BKG[1] ** 2 - R_BKG[0] ** 2)
    edges = np.arange(-1.5, 1.501, 0.1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    res = {"edges": edges.tolist(), "dmag": dmag, "bins": []}
    print(f"\n3. Galaxies brighter than m* + {dmag} within {R_IN} h^-1 Mpc of the clusters, minus the "
          f"{R_BKG[0]}-{R_BKG[1]} h^-1 Mpc annulus (per cluster); colours relative to the template")
    print("   z_cl      N_cl  excess  S/N  PSF share   z-W1: peak  median  width(68%)   i-z: peak  median  width(68%)")
    for lo, hi in zip(ZBINS[:-1], ZBINS[1:]):
        incl = np.flatnonzero((cl["Z"] >= lo) & (cl["Z"] < hi))
        row = {"z_lo": float(lo), "z_hi": float(hi), "n_clusters": int(incl.size)}
        if incl.size >= 3:
            m = np.isin(g["CLUSTER"], incl) & bright
            n_in, n_out = np.sum(m & inner), np.sum(m & outer)
            exc = n_in - scale * n_out
            mp = np.isin(g["CLUSTER"], incl) & bright_psf
            exc_psf = np.sum(mp & inner) - scale * np.sum(mp & outer)
            row.update(excess_per_cluster=float(exc / incl.size),
                       snr=float(exc / np.sqrt(n_in + scale**2 * n_out)) if n_in else 0.0,
                       psf_excess_per_cluster=float(exc_psf / incl.size),
                       psf_excess_err=float(np.sqrt(np.sum(mp & inner) + scale**2 * np.sum(mp & outer)) / incl.size),
                       psf_share=float(exc_psf / (exc + exc_psf)) if exc + exc_psf > 0 else None)
            txt = ""
            for name, j in (("zw1", 3), ("iz", 2)):
                d = (mag[:, j] - mag[:, j + 1]) - _template_colour(cfg, zc, j)
                h = (np.histogram(d[m & inner], edges)[0] - scale * np.histogram(d[m & outer], edges)[0])
                row[f"{name}_hist"] = (h / incl.size).tolist()
                c = np.cumsum(np.maximum(h, 0.0))
                if c[-1] > 0:
                    q = np.interp([0.16, 0.5, 0.84], c / c[-1], centres)
                    peak = centres[np.argmax(np.convolve(h, np.ones(3) / 3.0, mode="same"))]
                    row[f"{name}_peak"], row[f"{name}_median"] = float(peak), float(q[1])
                    row[f"{name}_width"] = float(0.5 * (q[2] - q[0]))
                    txt += f"     {peak:+.2f}   {q[1]:+.2f}     {0.5 * (q[2] - q[0]):.2f}    "
            share = "   -  " if row["psf_share"] is None else f"{row['psf_share']:6.2f}"
            print(f"   {lo:.1f}-{hi:.1f} {incl.size:6d} {row['excess_per_cluster']:7.2f} {row['snr']:5.1f}  "
                  f"{share}  {txt}")
        res["bins"].append(row)
    return res


def report_forecast(cfg, depth5, sigma_zw1, zs=(0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4), n=4000, seed=1):
    """Return the bias, NMAD and outlier fraction of the zred of mock red-sequence galaxies, with and without W1.

    The galaxies follow the template model, with a z-W1 scatter ``sigma_zw1`` and Gaussian noise
    of 5-sigma depths ``depth5`` (g, r, i, z, W1). Two magnitude ranges: m* - 1 to m*, and m* to
    m* + 1.
    """
    import dataclasses

    import jax.numpy as jnp

    from rema.core.zred import ZredGrid, compute_zred
    from rema.model.cosmo import CosmoTable
    from rema.model.profiles import MStar
    from rema.model.redsequence import RSModel
    from rema.validate import mocks

    bands, zr = cfg.survey.bands, cfg.model.zrange
    rs5 = RSModel.from_template(bands=bands, ref_band="z", template=cfg.model.template,
                                zrange=(zr[0], zr[1] + 0.05), mstar=cfg.model.mstar)
    ls = np.array(rs5.log_sigma)
    ls[:, 3] = np.log(sigma_zw1)
    rs5 = dataclasses.replace(rs5, log_sigma=jnp.asarray(ls))
    rs4 = RSModel.from_template(bands=bands[:4], ref_band="z", template=cfg.model.template,
                                zrange=(zr[0], zr[1] + 0.05), mstar=cfg.model.mstar)
    ms, cosmo = MStar(cfg.model.mstar), CosmoTable.create()
    grids = {"grizw1": (rs5, ZredGrid.create(rs5, ms, cosmo, zr), slice(0, 5)),
             "griz": (rs4, ZredGrid.create(rs4, ms, cosmo, zr), slice(0, 4))}
    rows = []
    print(f"\n4. zred of mock red-sequence galaxies (z-W1 scatter {sigma_zw1:.2f}; 5-sigma depths "
          f"{np.round(depth5, 2).tolist()}): bias, NMAD, fraction with |dz| > 0.15")
    print("   z     magnitudes        grizW1                 griz")
    for dm in ((-1.0, 0.0), (0.0, 1.0)):
        for zt in zs:
            rng = np.random.default_rng(seed)
            refmag = float(ms(zt)) + rng.uniform(*dm, n)
            mags = mocks.red_sequence_mags(rng, rs5, np.full(n, zt), refmag)
            flux, ivar = mocks.noisy_fluxes(rng, mags, depth5)
            row = {"z": zt, "dmag": list(dm)}
            for name, (rs, grid, sl) in grids.items():
                r = compute_zred(flux[:, sl], ivar[:, sl], grid, rs.iref)
                dz = r.zred[r.zred > 0] - zt
                row[name] = [float(np.median(dz)), _nmad(dz), float(np.mean(np.abs(dz) > 0.15))]
            a, b = row["grizw1"], row["griz"]
            print(f"   {zt:.1f}  m*{dm[0]:+.0f} to m*{dm[1]:+.0f}   {a[0]:+.3f} {a[1]:.3f} {a[2]:.2f}     "
                  f"{b[0]:+.3f} {b[1]:.3f} {b[2]:.2f}")
            rows.append(row)
    return {"sigma_zw1": sigma_zw1, "depth5": np.asarray(depth5, float).tolist(), "rows": rows}


def _axes(fig, ax):
    fig.patch.set_facecolor(SURFACE)
    for a in np.atleast_1d(ax).ravel():
        a.set_facecolor(SURFACE)
        a.grid(True, color=GRID, lw=0.6)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(MUTED)
        a.tick_params(colors=MUTED, labelsize=9)
        a.xaxis.label.set_color(INK)
        a.yaxis.label.set_color(INK)
        a.title.set_color(INK)


def figures(out, res):
    """Draw the four figures of the report from its tables."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    legend = dict(frameon=False, fontsize=9, labelcolor=MUTED)
    t = res["snr"]["table"]
    x = np.asarray(t["mag_lo"]) + 0.25
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].plot(x, t["snr_median"], color=C1, lw=2, marker="o", ms=4)
    ax[0].axhline(5.0, color=MUTED, lw=1, ls=":")
    ax[0].set(yscale="log", xlabel="z magnitude (AB)", ylabel="median W1 S/N",
              title="W1 S/N of z-selected galaxies")
    ax[1].plot(x, t["fracflux_median"], color=C1, lw=2, marker="o", ms=4)
    ax[1].axhline(1.0, color=MUTED, lw=1, ls=":")
    ax[1].set(yscale="log", xlabel="z magnitude (AB)", ylabel="median FRACFLUX_W1",
              title="W1 flux of the neighbours / own flux")
    _axes(fig, ax)
    fig.tight_layout()
    fig.savefig(out / "snr.png", dpi=150)
    plt.close(fig)

    bins = [b for b in res["specz"]["bins"] if "zw1_median" in b]
    if bins:
        zc = np.array([0.5 * (b["z_lo"] + b["z_hi"]) for b in bins])
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
        for a, key, name in ((ax[0], "iz", "i - z"), (ax[1], "zw1", "z - W1")):
            tpl = np.array([b[f"{key}_template"] for b in bins])
            med = tpl + np.array([b[f"{key}_median"] for b in bins])
            err = np.array([b[f"{key}_nmad"] for b in bins])
            a.plot(zc, tpl, color=MUTED, lw=2, label="BC03 template")
            a.errorbar(zc, med, yerr=err, color=C1, lw=0, elinewidth=1.5, marker="o", ms=5,
                       label="spectroscopic red galaxies (median, NMAD)")
            a.set(xlabel="spectroscopic redshift", ylabel=name)
            a.legend(loc="upper left", **legend)
        _axes(fig, ax)
        fig.tight_layout()
        fig.savefig(out / "specz_colours.png", dpi=150)
        plt.close(fig)

    if res.get("clusters"):
        cb = [b for b in res["clusters"]["bins"] if "zw1_hist" in b and b["z_lo"] >= 0.6]
        if cb:
            e = np.asarray(res["clusters"]["edges"])
            ncol = min(4, len(cb))
            nrow = int(np.ceil(len(cb) / ncol))
            fig, ax = plt.subplots(nrow, ncol, figsize=(2.8 * ncol, 2.3 * nrow + 0.9), sharex=True,
                                   squeeze=False, layout="constrained")
            for a, b in zip(ax.ravel(), cb):
                a.stairs(b["zw1_hist"], e, color=C1, lw=1.6, label="z - W1")
                a.stairs(b["iz_hist"], e, color=C2, lw=1.6, label="i - z")
                a.axhline(0.0, color=MUTED, lw=0.8)
                a.set_title(f"{b['z_lo']:.1f} < z < {b['z_hi']:.1f}  ({b['n_clusters']} clusters)", fontsize=9)
            for a in ax.ravel()[len(cb):]:
                a.set_visible(False)
            ax[0, 0].legend(**legend)
            fig.supxlabel("colour minus template colour at the cluster redshift", fontsize=10, color=INK)
            fig.supylabel("excess galaxies per cluster\nper 0.1 mag", fontsize=10, color=INK)
            _axes(fig, ax)
            fig.savefig(out / "cluster_stacks.png", dpi=150)
            plt.close(fig)

    if res.get("forecast"):
        rows = res["forecast"]["rows"]
        fig, ax = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey="row")
        for k, dm in enumerate(((-1.0, 0.0), (0.0, 1.0))):
            sel = [r for r in rows if tuple(r["dmag"]) == dm]
            zz = [r["z"] for r in sel]
            for name, col, lab in (("grizw1", C1, "g, r, i, z, W1"), ("griz", C2, "g, r, i, z")):
                ax[0, k].plot(zz, [r[name][1] for r in sel], color=col, lw=2, marker="o", ms=4, label=lab)
                ax[1, k].plot(zz, [r[name][2] for r in sel], color=col, lw=2, marker="o", ms=4, label=lab)
            ax[0, k].set_title(f"m* {dm[0]:+.0f} to m* {dm[1]:+.0f}", fontsize=10)
            ax[1, k].set_xlabel("redshift")
        ax[0, 0].set_ylabel("NMAD of zred - z")
        ax[1, 0].set_ylabel("fraction with |zred - z| > 0.15")
        ax[0, 0].legend(**legend)
        _axes(fig, ax)
        fig.tight_layout()
        fig.savefig(out / "forecast.png", dpi=150)
        plt.close(fig)


def report(a):
    from rema.config import RemaConfig
    from rema.io.tables import read_table

    out = Path(a.outdir)
    meta = json.loads((out / "measure.json").read_text())
    cfg = RemaConfig.from_yaml(a.config or meta["config"])
    res = {"measure": meta, "snr": report_snr(out), "specz": report_specz(out, cfg),
           "clusters": report_clusters(out, cfg)}
    if not a.no_forecast:
        # Depths: the production strip in griz (docs/design.md, Sect. 3) and the measured W1 depth;
        # z-W1 scatter: the spectroscopic red galaxies at 0.8 < z < 1.1 (noise included).
        sig = [b["zw1_nmad"] for b in res["specz"]["bins"] if "zw1_nmad" in b and 0.8 <= b["z_lo"] < 1.1]
        depth5 = np.array([24.65, 24.29, 23.83, 23.40, res["snr"]["w1_depth_median"]])
        res["forecast"] = report_forecast(cfg, depth5, float(np.median(sig)) if sig else 0.15)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    figures(out, res)
    print(f"\nwrote {out / 'summary.json'} and the figures in {out}")


def main(argv=None):
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("measure")
    s.add_argument("outdir")
    s.add_argument("--dr11", default="/sps/lsst/datasets/desi/legacysurveys/dr11/south")
    s.add_argument("--config", default=str(here / "w1_dr11.yaml"))
    s.add_argument("--box", action="append", required=True, metavar='"RA0 RA1 DEC0 DEC1"')
    s.add_argument("--clusters", nargs="*", help="tables with RA, DEC, Z")
    s.add_argument("--zcl-min", type=float, default=0.3)
    s.add_argument("--zcl-max", type=float, default=1.5)
    s.add_argument("--rmax", type=float, default=R_BKG[1], help="h^-1 Mpc around each cluster")
    s.add_argument("--zspec-min", type=float, default=0.3)
    s.set_defaults(func=measure)
    s = sub.add_parser("report")
    s.add_argument("outdir")
    s.add_argument("--config", help="default: that of measure")
    s.add_argument("--no-forecast", action="store_true")
    s.set_defaults(func=report)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
