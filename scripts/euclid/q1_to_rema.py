"""Convert the Euclid-only Q1 strips (q1_download.py) of a field into one rema galaxy table.

    python q1_to_rema.py FIELD [--in DIR] [--out FILE] [--flux templfit_y|templfit|aper] [--ref h] [--mag-max 23.3]

Output columns (as rema.io.legacy, bands vis, y, j, h): ID (object_id), RA, DEC, FLUX[4] and
FLUX_IVAR[4] in nanomaggies (1 nmgy = 3.631 uJy, zeropoint 22.5), corrected for Galactic
extinction, REFMAG, REFMAG_ERR, EBV, TYPE (0), MASKBITS (det_quality_flag), ZSPEC = -1,
ZSPEC_SRC = 0, ZPHOT = -1, ZPHOT_STD = -1 (spec-z and photo-z are added later).

Fluxes (``--flux``):
  templfit_y  (default) VIS = flux_vis_to_y_templfit, Y/J/H = flux_<b>_templfit: the VIS flux of
            the template fit matched to the Y PSF, so VIS-Y is PSF-matched for extended galaxies.
            Its error is fluxerr_detection_total x flux_vis_to_y / flux_detection_total, because
            fluxerr_vis_to_y_templfit gives S/N ~ 1 for galaxies with S/N ~ 40 (unusable).
  templfit  VIS = flux_detection_total, Y/J/H = flux_<b>_templfit. On LDN1641 (mostly compact)
            flux_detection_total / flux_vis_to_<b>_templfit = 0.998-0.999, but for bright EDF-F
            galaxies at 0.75 < z_spec < 0.95 it is 1.056: VIS-Y ~0.06-0.1 too blue. Do not use.
  aper      flux_<b>_2fwhm_aper in every band (not PSF-matched: the VIS aperture is 0.3 arcsec).
Extinction: A_b = R_b E(B-V) with gal_ebv of the MER catalogue and R_b the Fitzpatrick (1999)
R_V = 3.1 law averaged over the Euclid passbands (speclite Euclid-*.ecsv, photon weights for a
flat f_nu source): VIS 2.139, Y 1.039, J 0.707, H 0.470.
Selection: det_quality_flag with no bit other than 2 (blended) and 512 (extended object area)
(``--quality-any`` to keep all), flag_<b> in {0, 2} in every band (``--flags-any``), not point-like
(point_like_flag != 1 and point_like_prob < 0.9), finite fluxes and errors in every band,
reference-band S/N >= 5, REFMAG < --mag-max (default: m*_ref(1.5) + 2.5 from rema's ezgal table).
Blended sources are kept because a cut at det_quality_flag == 0 removes 35-75% of the members of
rich clusters, the brightest most.
"""

import argparse
import glob
import os
import sys

import numpy as np
from astropy.io import fits

# Root of the Euclid Q1 work directory.
Q1 = os.path.expanduser(os.environ.get("EUCLID_Q1", "~/data/Euclid/Q1"))

BANDS = ("vis", "y", "j", "h")
R_EBV = {"vis": 2.139, "y": 1.039, "j": 0.707, "h": 0.470}
UJY_PER_NMGY = 3.631


def col(d, name):
    v = d[name]
    v = np.ma.filled(v, np.nan) if np.ma.isMaskedArray(v) else np.asarray(v)
    return v.astype(np.float64)


def flux_names(scheme, b):
    if scheme == "templfit_y":
        return ("flux_vis_to_y_templfit", "fluxerr_vis_to_y_templfit") if b == "vis" else \
            (f"flux_{b}_templfit", f"fluxerr_{b}_templfit")
    if scheme == "templfit":
        return ("flux_detection_total", "fluxerr_detection_total") if b == "vis" else \
            (f"flux_{b}_templfit", f"fluxerr_{b}_templfit")
    return f"flux_{b}_2fwhm_aper", f"fluxerr_{b}_2fwhm_aper"


def default_mag_max(ref, zmax=1.5):
    from importlib import resources
    path = str(resources.files("rema.data").joinpath(f"mstar_euclid_{ref}_ezgal.fits"))
    d = fits.getdata(path)
    return float(np.interp(zmax, d["Z"], d["MSTAR"])) + 2.5


QUAL_OK = 2 | 512


def convert(files, scheme, ref, mag_max, quality_any, flags_any):
    parts = []
    stats = {}
    for f in files:
        with fits.open(f, memmap=True) as h:
            d = h[1].data
            n = len(d)
            ebv = col(d, "gal_ebv")
            flux = np.empty((n, 4))
            ivar = np.empty((n, 4))
            ok = np.ones(n, bool)
            for j, b in enumerate(BANDS):
                fn, en = flux_names(scheme, b)
                trans = 10 ** (-0.4 * R_EBV[b] * np.nan_to_num(ebv))
                fl, er = col(d, fn) / UJY_PER_NMGY, col(d, en) / UJY_PER_NMGY
                if scheme == "templfit_y" and b == "vis":
                    # fluxerr_vis_to_y_templfit gives S/N ~ 1 for H = 20-21 galaxies (detection_total:
                    # S/N ~ 40): unusable. Use the detection error scaled by the flux ratio.
                    tot = col(d, "flux_detection_total")
                    with np.errstate(divide="ignore", invalid="ignore"):
                        er = col(d, "fluxerr_detection_total") / UJY_PER_NMGY * np.abs(fl / (tot / UJY_PER_NMGY))
                ok &= np.isfinite(fl) & np.isfinite(er) & (er > 0)
                if not flags_any:
                    # value 2 = blended / deblended (PARENT_ID != -1): normal in cluster cores, kept
                    ok &= (np.asarray(d[f"flag_{b}"]).astype(np.int32) & ~2) == 0
                flux[:, j] = fl / trans
                with np.errstate(divide="ignore", invalid="ignore"):
                    ivar[:, j] = np.where(er > 0, trans ** 2 / er ** 2, 0.0)
            stats["finite_flags"] = stats.get("finite_flags", 0) + int(ok.sum())
            qual = np.asarray(d["det_quality_flag"]).astype(np.int32)
            if not quality_any:
                # keep 2 (blended) and 512 (inside an extended object area, e.g. a BCG halo); reject
                # 1 (contaminated / bad pixels), 4 (saturated), 8 (border), 128/256 (bright-star masks),
                # 1024 (skipped by the deblender). Bits from the Q1 MER photometry cookbook.
                ok &= (qual & ~QUAL_OK) == 0
            plp = col(d, "point_like_prob")
            ok &= (np.asarray(d["point_like_flag"]) != 1) & ~(plp >= 0.9)
            iref = BANDS.index(ref)
            snr = flux[:, iref] * np.sqrt(ivar[:, iref])
            ok &= snr >= 5
            with np.errstate(divide="ignore", invalid="ignore"):
                refmag = 22.5 - 2.5 * np.log10(np.where(ok, flux[:, iref], 1.0))
            ok &= refmag < mag_max
            s = np.flatnonzero(ok)
            stats["rows"] = stats.get("rows", 0) + n
            stats["kept"] = stats.get("kept", 0) + s.size
            parts.append({
                "ID": np.asarray(d["object_id"])[s].astype(np.int64),
                "RA": col(d, "right_ascension")[s], "DEC": col(d, "declination")[s],
                "FLUX": flux[s].astype(np.float32), "FLUX_IVAR": ivar[s].astype(np.float32),
                "REFMAG": refmag[s].astype(np.float32),
                "REFMAG_ERR": (2.5 / np.log(10) / snr[s]).astype(np.float32),
                "EBV": ebv[s].astype(np.float32), "TYPE": np.zeros(s.size, np.uint8),
                "MASKBITS": qual[s],
                "ZSPEC": np.full(s.size, -1.0, np.float32), "ZSPEC_SRC": np.zeros(s.size, np.uint8),
                "ZPHOT": np.full(s.size, -1.0, np.float32), "ZPHOT_STD": np.full(s.size, -1.0, np.float32),
            })
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    # Strips are cut at fixed declinations, so an object appears once; check it.
    if np.unique(out["ID"]).size != out["ID"].size:
        raise ValueError("duplicate object_id across strips")
    return out, stats


def add_specz(t, path, field, radius_arcsec=1.0, exclude=("COSMOS2015",)):
    """Fill ZSPEC and ZSPEC_SRC from a spec-z table (RA, DEC, Z_SPEC, SURVEY, FIELD; dr11_specz_boxes.py).

    Nearest spec-z within ``radius_arcsec`` of each galaxy; ZSPEC_SRC = 1 + index of the survey in
    the returned list (header SPECSRC). Surveys in ``exclude`` (photometric reference redshifts) are
    left out. Returns (survey names, number matched).
    """
    from scipy.spatial import cKDTree

    s = fits.getdata(path, 1)
    zcol = "Z_SPEC" if "Z_SPEC" in s.columns.names else "Z"
    keep = np.asarray(s[zcol]) > 0.001
    if "FIELD" in s.columns.names:
        keep &= np.char.strip(np.asarray(s["FIELD"]).astype(str)) == field
    surv = np.char.strip(np.asarray(s["SURVEY"]).astype(str))
    keep &= ~np.isin(surv, list(exclude))
    ra, dec, zs, surv = np.asarray(s["RA"])[keep], np.asarray(s["DEC"])[keep], np.asarray(s[zcol])[keep], surv[keep]

    def xyz(r, d):
        r, d = np.radians(r), np.radians(d)
        return np.stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)], axis=1)

    if zs.size == 0:
        return [], 0
    dist, idx = cKDTree(xyz(ra, dec)).query(xyz(t["RA"], t["DEC"]), distance_upper_bound=np.radians(radius_arcsec / 3600))
    ok = np.isfinite(dist)
    # A spec-z matched to several galaxies goes to the nearest only.
    order = np.argsort(np.where(ok, dist, np.inf))
    seen = np.zeros(zs.size, bool)
    names = sorted(set(surv))
    lookup = {n: i + 1 for i, n in enumerate(names)}
    n = 0
    for i in order:
        if not ok[i]:
            break
        j = idx[i]
        if seen[j]:
            continue
        seen[j] = True
        t["ZSPEC"][i] = zs[j]
        t["ZSPEC_SRC"][i] = lookup[surv[j]]
        n += 1
    return names, n


def write(t, path, header):
    cols = []
    for k, v in t.items():
        if v.ndim == 2:
            fmt = f"{v.shape[1]}E"
        else:
            fmt = {np.dtype(np.int64): "K", np.dtype(np.int32): "J", np.dtype(np.uint8): "B",
                   np.dtype(np.float32): "E", np.dtype(np.float64): "D"}[v.dtype]
        cols.append(fits.Column(name=k, format=fmt, array=v))
    hdu = fits.BinTableHDU.from_columns(cols, name="GALAXIES")
    for k, v in header.items():
        hdu.header[k] = v
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    hdu.writeto(path, overwrite=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("field")
    p.add_argument("--in", dest="indir", default=os.path.join(Q1, "mer_euclid_only"))
    p.add_argument("--out")
    p.add_argument("--flux", choices=("templfit_y", "templfit", "aper"), default="templfit_y")
    p.add_argument("--ref", choices=BANDS, default="h")
    p.add_argument("--mag-max", type=float)
    p.add_argument("--quality-any", action="store_true")
    p.add_argument("--flags-any", action="store_true")
    p.add_argument("--specz", help="spec-z table from specz_archives.py or specz_desi.py (matched within 1 arcsec)")
    a = p.parse_args()
    files = sorted(glob.glob(os.path.join(a.indir, a.field, "strip_*.fits")))
    if not files:
        raise SystemExit(f"no strips in {os.path.join(a.indir, a.field)}")
    mag_max = a.mag_max if a.mag_max is not None else default_mag_max(a.ref)
    out = a.out or os.path.join(Q1, f"rema_galaxies/{a.field}_{a.flux}.fits")
    t, st = convert(files, a.flux, a.ref, mag_max, a.quality_any, a.flags_any)
    hdr = {"FIELD": a.field, "BANDS": ",".join(BANDS), "REFBAND": a.ref, "FLUXSCH": a.flux,
           "MAGMAX": round(mag_max, 3), "NSTRIP": len(files)}
    nz = 0
    if a.specz:
        names, nz = add_specz(t, a.specz, a.field)
        hdr.update({"SPECZ": os.path.basename(a.specz), "NZSPEC": nz})
        for i, n in enumerate(names):
            hdr[f"SPECSR{i + 1:02d}"] = n
    write(t, out, hdr)
    print(f"{a.field}: {st['rows']} rows, {st['finite_flags']} with finite fluxes and clean band flags, "
          f"{st['kept']} kept (mag_{a.ref} < {mag_max:.2f}), {nz} with spec-z -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
