"""Download the Euclid-only VIS/Y/J/H photometry of Euclid Q1 (q1.mer_catalogue) from the ESAC archive.

    python q1_download.py FIELD [--out DIR] [--strip 0.025]
    FIELD: EDF-N, EDF-F, EDF-S, LDN1641 or all

Columns: no external (``*_ext_*``) band. Rows: spurious_flag = 0. Each field is cut in
declination strips of ``--strip`` deg (default 0.025, ~10 MB: transfers drop at random, more often when large), one asynchronous TAP job per strip (anonymous, public
Q1), saved as FITS in DIR/<FIELD>/strip_<dec0>_<dec1>.fits; existing strips are skipped, so a
rerun resumes. Fluxes in uJy (AB mag = 23.9 - 2.5 log10 flux).
"""

import argparse
import glob
import os
import sys
import time

import numpy as np
import requests
from astropy.io import fits

# Root of the Euclid Q1 work directory.
Q1 = os.path.expanduser(os.environ.get("EUCLID_Q1", "~/data/Euclid/Q1"))

TAP = "https://eas.esac.esa.int/tap-server/tap"
MAXREC = 20_000_000

# Dec range of each Q1 field in q1.mer_catalogue (min/max of the catalogue, 2026-12-03, rounded out),
# and the WHERE clause selecting it.
FIELDS = {
    "EDF-N": (63.0, 69.0, "declination > 55"),
    "EDF-F": (-30.5, -25.5, "declination BETWEEN -35 AND -20"),
    "EDF-S": (-51.5, -45.0, "declination < -40"),
    "LDN1641": (-9.0, -7.5, "declination BETWEEN -15 AND 0"),
}

COLUMNS = [
    "object_id", "right_ascension", "declination", "segmentation_map_id",
    # VIS
    "flux_vis_psf", "fluxerr_vis_psf", "flux_vis_sersic", "fluxerr_vis_sersic",
    "flux_vis_to_y_templfit", "fluxerr_vis_to_y_templfit", "flux_vis_to_j_templfit",
    "fluxerr_vis_to_j_templfit", "flux_vis_to_h_templfit", "fluxerr_vis_to_h_templfit",
    "flux_vis_2fwhm_aper", "fluxerr_vis_2fwhm_aper",
    # NISP
    *[f"{p}_{b}_{k}" for b in ("y", "j", "h") for k in ("templfit", "2fwhm_aper", "sersic")
      for p in ("flux", "fluxerr")],
    "flux_detection_total", "fluxerr_detection_total",
    # quality and classification
    "flag_vis", "flag_y", "flag_j", "flag_h", "det_quality_flag", "deblended_flag",
    "spurious_prob", "point_like_flag", "point_like_prob", "mag_stargal_sep", "gal_ebv",
    "segmentation_area",
]


def count(cond):
    """Return the number of q1.mer_catalogue rows matching ``cond`` (synchronous query)."""
    r = requests.post(f"{TAP}/sync", data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
                                          "QUERY": f"SELECT COUNT(*) FROM q1.mer_catalogue WHERE {cond}"},
                      timeout=900)
    r.raise_for_status()
    return int(r.text.strip().splitlines()[-1])


def run_job(query, out, poll=10.0, timeout=7200):
    """Run one asynchronous TAP job and write its FITS result to ``out``."""
    # The service advertises outputLimit 50000 rows (default and hard), and truncates silently at
    # 50000 without MAXREC; async jobs with a larger MAXREC return everything (checked 2026-12-03).
    r = requests.post(f"{TAP}/async", data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "fits",
                                           "PHASE": "RUN", "MAXREC": str(MAXREC), "QUERY": query},
                      allow_redirects=False, timeout=120)
    r.raise_for_status()
    job = r.headers.get("Location") or r.url
    t0 = time.time()
    while True:
        phase = requests.get(f"{job}/phase", timeout=60).text.strip()
        if phase == "COMPLETED":
            break
        if phase in ("ERROR", "ABORTED"):
            err = requests.get(f"{job}/error", timeout=60).text
            raise RuntimeError(f"{job}: {phase}\n{err[:2000]}")
        if time.time() - t0 > timeout:
            raise TimeoutError(job)
        time.sleep(poll)
    # Transfers of the result drop at random ("Response ended prematurely", more often the larger
    # they are; 2026-12-03): fetch the finished job's result again rather than resubmitting it.
    tmp = out + ".part"
    for attempt in range(6):
        try:
            with requests.get(f"{job}/results/result", stream=True, timeout=600) as res:
                res.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in res.iter_content(1 << 22):
                        f.write(chunk)
            break
        except requests.RequestException as e:
            print(f"  result transfer {attempt + 1} failed: {e!r:.100}", flush=True)
            time.sleep(15)
    else:
        raise RuntimeError(f"{job}: result transfer failed 6 times")
    os.replace(tmp, out)
    return time.time() - t0


def covered(fielddir):
    """Return the (dec0, dec1) ranges of the finished strips (any strip width)."""
    out = []
    for f in glob.glob(os.path.join(fielddir, "strip_*.fits")):
        a, b = os.path.basename(f)[6:-5].split("_")
        out.append((float(a), float(b)))
    return out


def download(field, outdir, strip):
    d0, d1, where = FIELDS[field]
    os.makedirs(os.path.join(outdir, field), exist_ok=True)
    edges = np.round(np.arange(d0, d1 + strip / 2, strip), 4)
    done = covered(os.path.join(outdir, field))
    for lo, hi in zip(edges[:-1], edges[1:]):
        out = os.path.join(outdir, field, f"strip_{lo:+08.3f}_{hi:+08.3f}.fits")
        if os.path.exists(out) or any(a <= lo + 1e-6 and hi <= b + 1e-6 for a, b in done):
            continue
        cond = f"{where} AND declination >= {lo} AND declination < {hi} AND spurious_flag = 0"
        q = f"SELECT {', '.join(COLUMNS)} FROM q1.mer_catalogue WHERE {cond}"
        for attempt in range(3):
            try:
                expected = count(cond)
                dt = run_job(q, out)
                got = fits.getheader(out, 1)["NAXIS2"]
                if got != expected:
                    os.remove(out)
                    raise RuntimeError(f"{got} rows written, {expected} expected")
                break
            except Exception as e:  # noqa: BLE001 - retry any network or service error
                print(f"{field} {lo}..{hi}: attempt {attempt + 1} failed: {e}", flush=True)
                time.sleep(60)
        else:
            raise SystemExit(f"{field} {lo}..{hi}: giving up")
        print(f"{field} {lo:+.2f}..{hi:+.2f}: {got} rows, {os.path.getsize(out) / 1e6:.0f} MB in {dt:.0f} s",
              flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("field", choices=[*FIELDS, "all"])
    p.add_argument("--out", default=os.path.join(Q1, "mer_euclid_only"))
    p.add_argument("--strip", type=float, default=0.025, help="declination strip per TAP job [deg]")
    a = p.parse_args()
    for f in (FIELDS if a.field == "all" else [a.field]):
        download(f, a.out, a.strip)
    return 0


if __name__ == "__main__":
    sys.exit(main())
