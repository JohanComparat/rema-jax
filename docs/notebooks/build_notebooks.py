"""Build, execute and check the DR11 notebooks of the documentation.

    python docs/notebooks/build_notebooks.py [names]                        # write (no outputs)
    python docs/notebooks/build_notebooks.py --execute [names] [--kernel K]  # write and execute
    python docs/notebooks/build_notebooks.py --check [names]                 # check executed ones

The seven notebooks are blind, pipeline, scan, redmapper, calibrate, grid_lambda and
cluster_randoms (``<name>_dr11.ipynb`` next to this file).
The last three read the per-sweep galaxy tables of ``blind`` when they exist, and share one
footprint per set of sweeps (``REMA_WORK/footprints``).
Execution needs the DR11 data and the ``rema`` Jupyter kernel
(``python -m ipykernel install --user --name rema``, or another one with ``--kernel``); run it on a
GPU with ``JAX_PLATFORMS=cuda``.
``redmapper`` is assembled from the figure scripts of ``docs/figures/redmapper_dr11`` (their
``# %%`` cells) and reads the production catalogues only.
The order matters: ``pipeline`` compares its merged catalogue with the one-region catalogue of
``blind`` (same sweeps, same calibration).

Every notebook reads REMA_DATA, the DR11 south directory (shared, read only: sweeps, randoms, and
in rema/ the production run and the external catalogues; default the DR11 data system at CC-IN2P3
when /sps is mounted, else ~/data/legacysurvey/dr11/south).
It writes only to REMA_WORK (default /sps/lsst/users/$USER/rema_work when that user space exists,
else ~/rema_work).
The markdown avoids run numbers; the cells print them.
"""

import argparse
import sys
import textwrap
import time
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ORDER = ("blind", "pipeline", "scan", "redmapper", "calibrate", "grid_lambda", "cluster_randoms")


def md(text):
    return new_markdown_cell(textwrap.dedent(text).strip("\n"))


def code(text):
    return new_code_cell(textwrap.dedent(text).strip("\n"))


def notebook(cells):
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "rema", "display_name": "rema", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    return nb


# --------------------------------------------------------------------------- shared code
SETUP_COMMON = '''
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # before importing jax

import dataclasses
import getpass
import logging
import re
import sys
import time
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
from matplotlib.colors import LinearSegmentedColormap

# Your space: /sps/lsst/users/$USER at CC-IN2P3 when it exists (the $HOME there is small), else $HOME.
SPS = Path("/sps/lsst/users") / getpass.getuser()
MINE = SPS if SPS.is_dir() else Path.home()

# Persistent compilation cache (the rema command line uses the same one when
# JAX_COMPILATION_CACHE_DIR is set).
jax.config.update("jax_compilation_cache_dir",
                  os.environ.get("JAX_COMPILATION_CACHE_DIR") or str(MINE / ".cache" / "rema" / "jax"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)

# The two directories of the notebooks, from two environment variables:
#   REMA_DATA  shared, read only: the DR11 south directory (sweep/, randoms/) with the rema
#              production run in rema/. Default: the DR11 data system at CC-IN2P3 when /sps is
#              mounted, else ~/data/legacysurvey/dr11/south.
#   REMA_WORK  yours, writable: everything the notebooks write. Default: rema_work in your space
#              (/sps/lsst/users/$USER/rema_work at CC-IN2P3, else ~/rema_work).
CC = Path("/sps/lsst/datasets/desi/legacysurveys/dr11/south")
REMA_DATA = Path(os.environ.get("REMA_DATA", CC if CC.exists() else Path.home() / "data" / "legacysurvey" / "dr11" / "south"))
REMA_WORK = Path(os.environ.get("REMA_WORK", MINE / "rema_work"))
if not REMA_DATA.is_dir():
    raise SystemExit(f"REMA_DATA = {REMA_DATA} not found: set REMA_DATA to the DR11 south directory")
try:
    REMA_WORK.mkdir(parents=True, exist_ok=True)
except OSError:
    pass
if not os.access(REMA_WORK, os.W_OK):
    raise SystemExit(f"cannot write to REMA_WORK = {REMA_WORK}: set REMA_WORK to a directory of yours")

# In REMA_DATA: the DR11 south production run (rema 0.2.0), two parts that meet at RA 0 and
# 240 deg and at Dec -85 deg, with one calibration; and every randoms file present.
PRODUCTS = REMA_DATA / "rema"
RUNS = [PRODUCTS / "rema_dr11_v0.2.0_ra0-240", PRODUCTS / "rema_dr11_v0.2.0_ra240-360"]
CALIB = RUNS[0] / "calib" / "calib.fits"
RANDOMS = sorted((REMA_DATA / "randoms").glob("randoms-south-1-*.fits"))


def read_all_randoms(cfg, box):
    """The randoms of every file in RANDOMS inside ``box``, and their density per deg²."""
    from rema.sky.maps import read_randoms

    parts = [read_randoms(f, cfg, box) for f in RANDOMS]
    return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}, cfg.mask.randoms_density * len(parts)
'''

SWEEPS_DEFAULT = '''
# At most 10 sweeps (5 x 5 deg tiles of DR11 south), not necessarily contiguous. The default is
# the 75 deg^2 strip RA 0-5, Dec -15 to 0 (three sweeps).
SWEEPS = ["sweep-000m005-005p000.fits", "sweep-000m010-005m005.fits", "sweep-000m015-005m010.fits"]
assert 1 <= len(SWEEPS) <= 10, "up to 10 sweeps (larger areas: the HPC pipeline)"
'''

STYLE = '''
class StageSummaries(logging.Filter):
    """Drop rema's per-batch progress lines; keep the stage summaries."""

    progress = re.compile(r"seeds \\(K=|round \\d+,")

    def filter(self, record):
        return not self.progress.search(record.getMessage())


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                    datefmt="%H:%M:%S", stream=sys.stdout, force=True)
for handler in logging.getLogger().handlers:
    handler.addFilter(StageSummaries())

# Figures: hairline grid, a one-hue sequential ramp, three categorical colours.
plt.rcParams.update({"figure.dpi": 100, "font.size": 9, "axes.grid": True,
                     "axes.axisbelow": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6,
                     "legend.frameon": False})
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#a3a29d"
RAMP = LinearSegmentedColormap.from_list(
    "ramp", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])


def outline(ax, box, **kw):
    """Draw a Box (or each box of a BoxUnion) on RA/Dec axes."""
    for b in box.boxes:
        ax.plot([b.ra_min, b.ra_max, b.ra_max, b.ra_min, b.ra_min],
                [b.dec_min, b.dec_min, b.dec_max, b.dec_max, b.dec_min], **kw)


def label_candidates(ax, x, y, p_cen, r=26):
    """Circle the centre candidates and label them with P_CEN.

    Call after the axis limits are set. Labels point away from the plot centre and are
    turned, when needed, so that they do not overlap.
    """
    ax.scatter(x, y, s=160, facecolor="none", edgecolor=ORANGE, lw=1.5, label="centre candidates")
    ax.apply_aspect()
    to_pt = 72 / ax.figure.dpi
    cx, cy = ax.transData.transform((0, 0)) * to_pt
    placed = []
    for xk, yk, pk in zip(x, y, p_cen):
        px, py = ax.transData.transform((xk, yk)) * to_pt
        base = np.arctan2(py - cy, px - cx) if np.hypot(px - cx, py - cy) > 3 else np.pi / 4
        for turn in (0, 0.6, -0.6, 1.2, -1.2, 1.8, -1.8, 2.4, -2.4, np.pi):
            dx, dy = r * np.cos(base + turn), r * np.sin(base + turn)
            if all(np.hypot(px + dx - qx, py + dy - qy) > 18 for qx, qy in placed):
                break
        placed.append((px + dx, py + dy))
        ax.annotate(f"{pk:.2f}", (xk, yk), xytext=(dx, dy), textcoords="offset points",
                    ha="center", va="center", fontsize=8,
                    arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6, shrinkA=0, shrinkB=7))


T = {}   # wall-clock time of each step [s]
'''


# --------------------------------------------------------------------------- blind notebook
def blind_cells():
    c = []
    c.append(md("""
    # Blind cluster finding on a set of DR11 sweeps, with spectroscopic post-processing

    The blind mode of `rema` runs here on up to 10 DR11 south sweeps (5° × 5° tiles), processed as
    **one region**, and its clusters receive spectroscopic redshifts and velocity dispersions.
    The set has no internal boundaries, and the footprint handles its outer edges: apertures that
    leave the data get MASKFRAC > 0, and clusters with MASKFRAC ≥ 0.2 are dropped.

    The inputs are the sweeps with their row-matched photo-z sweeps (for Z_SPEC), the DR11 randoms
    files and the DR11 griz calibration of the production run.
    The steps are:

    - the galaxy selection, written as one table per sweep, as in the high-performance computing
      (HPC) pipeline;
    - the mask and depth maps from the randoms;
    - zred for every galaxy;
    - the blind run: redMaPPer's first pass, likelihood pass and percolation, with redMaPPer's wcen
      centring;
    - spectroscopic post-processing (Clerc et al. 2016): cluster redshift and velocity dispersion
      from the members' Z_SPEC.

    Larger areas run as many regions on an HPC cluster (`scripts/slurm/rema_dr11_blind.sh`).
    The pipeline notebook runs the same sweeps that way and compares the two catalogues; the last
    section here compares this catalogue with the DR11 south production catalogue.
    Three more notebooks run on the same sweeps: the red-sequence calibration (`calibrate_dr11`),
    the richness on a sky grid (`grid_lambda_dr11`) and the random catalogue of a volume-limited
    sample (`cluster_randoms_dr11`).
    """))

    c.append(md("""
    ## Setup and parameters

    `SWEEPS` lists the sweep files, by name.
    The notebooks use two directories, given by two environment variables:

    - `REMA_DATA`, shared and read only: the DR11 south directory, with the sweeps, the randoms and,
      in `rema/` (`PRODUCTS`), the calibration and catalogues of the production run.
      At CC-IN2P3 the default is the DR11 data system.
    - `REMA_WORK`, yours: everything the notebooks write (default `rema_work` in your space:
      `/sps/lsst/users/$USER/rema_work` at CC-IN2P3, else `~/rema_work`).
      Run products go to `WORK`, and the per-sweep galaxy tables to `GALDIR`, which the pipeline
      notebook shares.
    """))

    c.append(code(SETUP_COMMON + SWEEPS_DEFAULT + '''
import rema
from rema.calibration import Calibration
from rema.config import RemaConfig
from rema.io.legacy import SURVEYS, default_mag_max, ingest_sweeps, read_galaxies
from rema.io.tables import write_catalog
from rema.modes import specpost
from rema.modes.blind import run_blind
from rema.modes.common import Region
from rema.pipeline import file_sha1
from rema.sky.maps import build_footprint, read_randoms
from rema.sky.regions import sweep_union

WORK = REMA_WORK / "blind"
GALDIR = REMA_WORK / "galaxies"
WORK.mkdir(parents=True, exist_ok=True)

SKY = sweep_union(SWEEPS)          # a Box when the sweeps tile a rectangle, else a BoxUnion
BOUND = SKY.bounding()
print(f"rema {rema.__version__}, jax {jax.__version__}, devices: {jax.devices()}")
print(f"{len(SWEEPS)} sweeps, {SKY.area_deg2():.1f} deg², sky: {SKY}")
print(f"data: {REMA_DATA}; work: {REMA_WORK}; {len(RANDOMS)} randoms files; calibration: {CALIB}")
'''))

    c.append(code(STYLE))

    c.append(md("""
    ## The calibration

    The calibration file holds the red-sequence model, the zred correction, the χ² and zred
    backgrounds, the z_λ correction (with the z → zred_uncorr mapping of LNCGLIKE), the wcen
    centring model and the configuration it was made with.
    Its primary header records how it was made:

    - NCLUSTER: the spectroscopically seeded clusters with λ ≥ 5;
    - NSPECGAL: the spectroscopic galaxies they came from;
    - ZLNMAD: the NMAD of their z_λ against the seeds' redshifts, before the z_λ correction;
    - NWCEN: the training clusters of wcen.

    The configuration read from the file drives every step below.
    The default calibration is that of the DR11 south production run, fitted on RA 160–180° and
    190–210°, Dec −10° to 10°.
    For sweeps in that area, the comparison of z_λ with spectroscopic redshifts below is not
    independent.
    """))

    c.append(code('''
cal = Calibration.read(CALIB)
cfg = cal.config

print(CALIB.name)
print("  " + ", ".join(f"{k} {cal.meta[k]}" for k in ("REMAVER", "BANDS", "REFBAND", "CHI2MODE",
                                                     "FLXFLOOR", "MSTAR")))
print(f"  NCLUSTER {cal.meta['NCLUSTER']}, NSPECGAL {cal.meta['NSPECGAL']}, "
      f"ZLNMAD {cal.meta['ZLNMAD']:.4f}, NWCEN {cal.meta['NWCEN']}")
w = cal.wcen
print(f"wcen: central magnitude m* {w['DELTA0']:+.3f} {w['DELTA1']:+.3f} ln(λ/{w['PIVOT']:.0f}), "
      f"σ_m {w['SIGMA_M']:.3f}")
print(f"z_lambda correction with a z -> zred_uncorr mapping: {cal.zlcorr.zred_uncorr is not None}")
print(f"model.zrange {cfg.model.zrange}, model.chisq_mode {cfg.model.chisq_mode!r}, "
      f"centering.method {cfg.centering.method!r}, survey.ebv_max {cfg.survey.ebv_max}")
'''))

    c.append(md("""
    ## Galaxy selection

    `ingest_sweeps` writes one compact table per sweep, named like the sweep.
    The HPC pipeline runs this stage once for all 1,600 sweeps, and existing tables made with the
    same survey configuration are kept.
    The selection is:

    - clean MASKBITS, with large galaxies kept;
    - TYPE ≠ PSF;
    - NOBS ≥ 1 in g, r, i and z;
    - z-band S/N ≥ 5;
    - a z-band magnitude below m*(z = 1) + 2.5.

    Fluxes are dereddened, and Z_SPEC comes from the row-matched photo-z sweep.
    `read_galaxies` then assembles the galaxies of any box, or union of boxes, from the tables.
    """))

    c.append(code('''
t0 = time.perf_counter()
ingest_sweeps([REMA_DATA / "sweep" / "11.0" / s for s in SWEEPS], GALDIR, cfg)
gal = read_galaxies(GALDIR, SKY, cfg)
T["ingest"] = time.perf_counter() - t0

n = gal["ID"].size
spec = gal["ZSPEC"] > 0
src, nsrc = np.unique(gal["ZSPEC_SRC"][spec], return_counts=True)
order = np.argsort(-nsrc)
print(f"{n:,} galaxies ({n / SKY.area_deg2():,.0f} per deg²) down to {default_mag_max(cfg):.2f} "
      f"mag in z, in {T['ingest']:.0f} s")
names = [SURVEYS[s - 1] if 0 < s <= len(SURVEYS) else "other" for s in src[order]]
print(f"{spec.sum():,} with ZSPEC > 0: " + ", ".join(f"{name} {k:,}"
                                                     for name, k in zip(names, nsrc[order])))
'''))

    c.append(md("""
    ## Footprint and depth

    The footprint replaces redMaPPer's mask and depth maps.
    It is built from the DR11 randoms, at 2,500 per deg² per file, on NESTED HEALPix pixels of nside
    1024 (3.4′):

    - FRACGOOD is the fraction of randoms that pass the galaxies' MASKBITS, NOBS and E(B−V) cuts,
      times the fraction of the pixel inside the sky of the run;
    - SIGF_<band> is the median dereddened 1σ flux error of a galaxy, from GALDEPTH.

    Together they set MASKFRAC and the depth correction (SCALEVAL) of λ.
    A pixel holds about eight randoms per file, so FRACGOOD is coarse per pixel, but λ uses it
    integrated over the cluster aperture.

    Every randoms file present is used, as in the production run, and the density scales with their
    number.
    The rows of a randoms file are in random sky order, so `read_randoms` scans the whole 23 GB
    file.
    The HPC pipeline indexes every file once (`rema randoms-index`), as the pipeline notebook shows.
    """))

    c.append(code('''
t0 = time.perf_counter()
rnd, density = read_all_randoms(cfg, BOUND)
fp = build_footprint(rnd, cfg, box=SKY, density=density)
fp.write(WORK / "footprint.fits")
T["footprint"] = time.perf_counter() - t0

v = fp.fine.values
good = v["FRACGOOD"] > 0.5
depth = {b.lower(): np.median(22.5 - 2.5 * np.log10(5 * v[f"SIGF_{b}"][good])) for b in fp.bands}
print(f"{rnd['RA'].size:,} randoms from {len(RANDOMS)} files in {fp.fine.pixels.size:,} pixels (nside {fp.nside}), "
      f"in {T['footprint']:.0f} s")
print(f"unmasked area {fp.area_deg2():.2f} deg² of {SKY.area_deg2():.2f} deg²")
print("median 5σ depth: " + ", ".join(f"{b} {d:.2f}" for b, d in depth.items()))
'''))

    c.append(code('''
# FRACGOOD and z-band 5σ depth, looked up on a 0.02° grid over the bounding box.
step = 0.02
ra_g, dec_g = np.meshgrid(np.arange(BOUND.ra_min, BOUND.ra_max, step) + step / 2,
                          np.arange(BOUND.dec_min, BOUND.dec_max, step) + step / 2)
frac = fp.fine.lookup_np(ra_g.ravel() % 360, dec_g.ravel(), "FRACGOOD").reshape(ra_g.shape)
sig_z = fp.fine.lookup_np(ra_g.ravel() % 360, dec_g.ravel(), "SIGF_Z").reshape(ra_g.shape)
with np.errstate(divide="ignore", invalid="ignore"):
    depth_z = np.where(frac > 0, 22.5 - 2.5 * np.log10(5 * sig_z), np.nan)

aspect = (BOUND.ra_max - BOUND.ra_min) / (BOUND.dec_max - BOUND.dec_min)
fig, axes = plt.subplots(1, 2, figsize=(9.5, min(6.5, max(3.5, 4.6 / aspect))), constrained_layout=True)
extent = (BOUND.ra_min, BOUND.ra_max, BOUND.dec_min, BOUND.dec_max)
panels = ((frac, "FRACGOOD", (0, 1)), (depth_z, "z-band 5σ depth [AB]", np.nanpercentile(depth_z, [2, 98])))
for ax, (img, label, (lo, hi)) in zip(axes, panels):
    im = ax.imshow(img, origin="lower", extent=extent, cmap=RAMP, vmin=lo, vmax=hi,
                   interpolation="nearest", aspect="auto")
    outline(ax, SKY, color=ORANGE, lw=1)
    ax.invert_xaxis()
    ax.grid(False)
    ax.set(xlabel="RA [deg]", ylabel="Dec [deg]")
    fig.colorbar(im, ax=ax, shrink=0.85, label=label)
axes[0].set_title("fraction of good randoms (sweeps in orange)", fontsize=9)
axes[1].set_title("depth of a canonical galaxy, from GALDEPTH", fontsize=9)
plt.show()
'''))

    c.append(md("""
    ## zred and the run context

    `Region.build` computes zred for every galaxy, with the calibrated zred correction.
    It also sets up:

    - the filter: red sequence, χ² background, m* and cosmology;
    - the footprint lookups;
    - the z_λ correction.

    The calibration holds a wcen model, so `centering.method: auto` resolves to wcen, redMaPPer's
    CenteringWcenZred with the calibration's zred background.
    """))

    c.append(code('''
t0 = time.perf_counter()
reg = Region.build(gal, cal.rs, cfg, footprint=fp, zredcorr=cal.zredcorr, bkg=cal.bkg,
                   zlcorr=cal.zlcorr, zbkg=cal.zbkg, wcen_params=cal.wcen)
T["zred"] = time.perf_counter() - t0
method = reg.centering_method()
print(f"zred for {reg.gal['ZRED'].size:,} galaxies in {T['zred']:.1f} s; centring: {method}")
'''))

    c.append(md("""
    ## Blind run

    `run_blind` follows redMaPPer's run mode:

    1. **Seeds:** galaxies with zred in the model range (0.05–0.90), zred χ² < 20 and m < m*(zred) +
       1.75.
    2. **First pass:** z_λ and λ in a 0.5 h⁻¹Mpc aperture centred on each seed; λ ≥ 3 is kept.
    3. **Likelihood pass:** λ with r0 = 1 h⁻¹Mpc and β = 0.2, and LNLIKE = LNLAMLIKE + LNCGLIKE.
       Candidates with λ < 3, or with fewer than 3 members besides the seed, are dropped.
    4. **Percolation**, in order of decreasing LNLIKE, with wcen centring and redMaPPer's
       rejections: λ/S < 3 at the seed or at the new centre, z_λ failure, or no free central galaxy.
    5. **Consolidation:** λ/S ≥ 3 and MASKFRAC < 0.2.
       With `own=None` every cluster is kept; a region of the HPC pipeline keeps those centred in
       its own box.

    The percolation is exact: it gives the result of the sequential loop, computed in batches of
    candidates that do not depend on each other.
    With a checkpoint directory, a rerun resumes after the first pass or the likelihood pass.

    The log keeps the stage summaries, with the time since the start of the run in parentheses.
    In the percolation summary, a skipped candidate is one whose seed was already claimed
    (pfree < 0.5).
    The dropped candidates are counted by rejection; "seed" means λ/S < 3 at the seed.
    """))

    c.append(code('''
t0 = time.perf_counter()
info = {}
cat, mem = run_blind(reg, own=None, region_id=0, checkpoint=WORK / "checkpoint", info=info)
T["blind"] = time.perf_counter() - t0
print(f"{cat['LAMBDA'].size:,} clusters, {mem['ID'].size:,} member rows, in {T['blind']:.0f} s")
print(f"{info['n_seeds']:,} seeds, {info['n_firstpass']:,} first-pass and {info['n_candidates']:,} "
      f"likelihood candidates, {info['n_dependencies']:,} percolation dependencies; "
      f"peak memory {info['peak_rss_gb']:.1f} GB")
'''))

    c.append(md("""
    ## Spectroscopic post-processing

    `specpost.process` implements the velocity clipping of Clerc et al. (2016):

    - it processes the clusters with at least 3 members with Z_SPEC;
    - the cluster redshift is the biweight location of the member redshifts;
    - members are clipped at 3σ in rest-frame velocity for 20 iterations, with the gapper σ below 15
      members and the biweight scale above;
    - the errors (SPEC_Z_BOOT, SPEC_ZERR_BOOT, VDISP_ERR) come from 64 bootstrap resamples;
    - BEST_Z is SPEC_Z_BOOT when available and not flagged, else the central galaxy's Z_SPEC, else
      z_λ.

    `write_catalog` then writes the catalogue as `rema blind` does, with CLUSTERS, MEMBERS and
    CONFIG HDUs.
    The header records the sweeps and the calibration, which the pipeline notebook checks before it
    compares catalogues.
    """))

    c.append(code('''
t0 = time.perf_counter()
cat, mem = specpost.process(cat, mem, **dataclasses.asdict(cfg.spec))
T["specpost"] = time.perf_counter() - t0
types, ntypes = np.unique(cat["BEST_Z_TYPE"], return_counts=True)
print(f"specpost in {T['specpost']:.1f} s: {np.isfinite(cat['SPEC_Z_BOOT']).sum()} clusters "
      f"with SPEC_Z_BOOT; BEST_Z_TYPE " + ", ".join(f"{t} {k}" for t, k in zip(types, ntypes)))

path = write_catalog(WORK / "clusters.fits", cat, mem, cfg,
                     {"MODE": "blind", "CENTRING": method, "SWEEPS": ",".join(sorted(SWEEPS))[:1000],
                      "CALIB": CALIB.name, "CALSHA1": file_sha1(CALIB), "TBLIND": round(T["blind"], 1)})
print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
'''))

    c.append(md("""
    ## The cluster catalogue

    The next cell prints the counts above λ = 5, 10 and 20 and draws the cumulative richness
    function, the z_λ distribution and, for comparison, the redshifts of the spectroscopic galaxies.
    Z_LAMBDA includes the calibrated z_λ correction; Z_LAMBDA_RAW does not.
    """))

    c.append(code('''
lam, zl = cat["LAMBDA"], cat["Z_LAMBDA"]
area = fp.area_deg2()
print(f"{lam.size:,} clusters over {area:.1f} deg² unmasked (λ ≥ {cfg.richness.minlambda:.0f}, "
      f"λ/S ≥ {cfg.richness.minlambda:.0f}, MASKFRAC < {cfg.mask.max_maskfrac})")
for lmin in (5, 10, 20):
    print(f"  λ ≥ {lmin:2d}: {np.sum(lam >= lmin):6,d}")

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10, 3.4), constrained_layout=True)
srt = np.sort(lam)[::-1]
ax1.step(srt, np.arange(1, srt.size + 1) / area, where="post", color=BLUE, lw=1.5)
ax1.set(xscale="log", yscale="log", xlabel=r"$\\lambda$", ylabel=r"$N(>\\lambda)$ per deg²")
bins = np.arange(0.05, 0.9501, 0.025)
for lmin, color in zip((5, 10, 20), ("#86b6ef", "#2a78d6", "#0d366b")):
    ax2.hist(zl[lam >= lmin], bins=bins, histtype="step", lw=1.5, color=color,
             label=rf"$\\lambda \\geq {lmin}$")
ax2.set(xlabel=r"$z_\\lambda$", ylabel=r"clusters per $\\Delta z = 0.025$", yscale="log")
ax2.legend(loc="upper left", ncol=3, handlelength=1.2, columnspacing=0.8)
zspec = gal["ZSPEC"][gal["ZSPEC"] > 0]
ax3.hist(zspec, bins=bins, color=GREY, edgecolor="white", lw=0.5)
ax3.set(xlabel="ZSPEC", ylabel=r"galaxies per $\\Delta z = 0.025$",
        title=f"{zspec.size:,} galaxies with ZSPEC", xlim=ax2.get_xlim())
ax3.title.set_fontsize(9)
plt.show()
'''))

    c.append(md("""
    Spikes in the z_λ histogram that line up with spikes of the spectroscopic redshifts are
    large-scale structure.
    At z_λ > 0.75, clusters with λ < 10 are mostly noise, as a null test shows (Sect. 14 of the
    design notes).
    """))

    c.append(code('''
# The λ ≥ 20 clusters, sized by λ and coloured by z_λ, over the sweeps.
ACT = SkyCoord(3.23333, -8.95419, unit="deg")      # ACT-CL J0012.9-0857, in the default strip
rich = lam >= 20
fig, ax = plt.subplots(figsize=(6.4, 6.0), constrained_layout=True)
sc = ax.scatter(cat["RA"][rich], cat["DEC"][rich], s=1.5 * lam[rich], c=zl[rich], cmap=RAMP,
                vmin=0.05, vmax=0.9, edgecolor="white", lw=0.8, zorder=3)
for size in (20, 50, 100):
    ax.scatter([], [], s=1.5 * size, color=GREY, edgecolor="white", label=rf"$\\lambda = {size}$")
if SKY.contains(ACT.ra.deg, ACT.dec.deg):
    ax.scatter(ACT.ra.deg, ACT.dec.deg, s=250, facecolor="none", edgecolor=ORANGE, lw=1.5,
               label="ACT-CL J0012.9-0857", zorder=4)
outline(ax, SKY, color=GREY, lw=1)
ax.set(xlim=(BOUND.ra_max + 0.2, BOUND.ra_min - 0.2), ylim=(BOUND.dec_min - 0.2, BOUND.dec_max + 0.2),
       xlabel="RA [deg]", ylabel="Dec [deg]", title=rf"{rich.sum()} clusters with $\\lambda \\geq 20$")
ax.set_aspect(1 / np.cos(np.radians(0.5 * (BOUND.dec_min + BOUND.dec_max))))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=4)
fig.colorbar(sc, cax=ax.inset_axes([1.03, 0.1, 0.035, 0.8]), label=r"$z_\\lambda$")
plt.show()
'''))

    c.append(md("""
    ### z_λ against the spectroscopic cluster redshifts

    The comparison uses the clusters with λ ≥ 20 and at least 3 spectroscopic members kept by the
    clipping (N_MEMBERS ≥ 3), with Δz = Z_LAMBDA − SPEC_Z_BOOT.
    The bias is the median of Δz/(1 + z), and the normalised median absolute deviation (NMAD) is
    1.4826 times the median absolute deviation from it.
    """))

    c.append(code('''
sel = (lam >= 20) & (cat["N_MEMBERS"] >= 3) & np.isfinite(cat["SPEC_Z_BOOT"])
zs, zse = cat["SPEC_Z_BOOT"][sel], cat["SPEC_ZERR_BOOT"][sel]
dz = (zl[sel] - zs) / (1 + zs)
bias = np.median(dz)
nmad = 1.4826 * np.median(np.abs(dz - bias))
print(f"{sel.sum()} clusters: bias {bias:+.4f}, NMAD {nmad:.4f}, "
      f"|Δz/(1 + z)| > 0.05: {np.sum(np.abs(dz) > 0.05)}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
ax1.plot([0, 1], [0, 1], color=GREY, lw=1)
ax1.errorbar(zs, zl[sel], xerr=zse, yerr=cat["Z_LAMBDA_E"][sel], fmt="o", ms=4, color=BLUE,
             mec="white", mew=0.8, elinewidth=0.8)
lim = (0.0, max(zs.max(), zl[sel].max()) + 0.05)
ax1.set(xlim=lim, ylim=lim, xlabel="SPEC_Z_BOOT", ylabel="Z_LAMBDA")
ax1.set_aspect("equal")
ax2.axhspan(bias - nmad, bias + nmad, color=BLUE, alpha=0.1, lw=0, label="bias ± NMAD")
ax2.axhline(0, color=GREY, lw=1)
ax2.errorbar(zs, dz, yerr=cat["Z_LAMBDA_E"][sel] / (1 + zs), fmt="o", ms=4, color=BLUE,
             mec="white", mew=0.8, elinewidth=0.8)
ax2.set(xlim=lim, ylim=(-0.045, 0.045), xlabel="SPEC_Z_BOOT", ylabel=r"$\\Delta z / (1 + z)$")
ax2.legend(loc="upper left")
plt.show()
'''))

    c.append(md("""
    ### The richest cluster

    The cell prints its key columns and draws its members, coloured by PMEM and sized by z-band
    magnitude, with its five centre candidates and their P_CEN.
    The circle has radius R_LAMBDA.
    """))

    c.append(code('''
i = int(np.argmax(lam))
cl = {k: v[i] for k, v in cat.items()}
print(f"MEM_MATCH_ID {cl['MEM_MATCH_ID']}  RA {cl['RA']:.5f}  Dec {cl['DEC']:.5f}")
print(f"LAMBDA {cl['LAMBDA']:.1f} ± {cl['LAMBDA_E']:.1f}  Z_LAMBDA {cl['Z_LAMBDA']:.4f} ± "
      f"{cl['Z_LAMBDA_E']:.4f}  R_LAMBDA {cl['R_LAMBDA']:.3f} h⁻¹Mpc  SCALEVAL "
      f"{cl['SCALEVAL']:.3f}  MASKFRAC {cl['MASKFRAC']:.3f}")
print("P_CEN " + ", ".join(f"{p:.3f}" for p in cl["P_CEN"])
      + f"  NCENT_GOOD {cl['NCENT_GOOD']}  W {cl['W']:.3f}")
print(f"NSPEC {cl['NSPEC']}  N_MEMBERS {cl['N_MEMBERS']}  SPEC_Z_BOOT {cl['SPEC_Z_BOOT']:.4f} ± "
      f"{cl['SPEC_ZERR_BOOT']:.4f}  VDISP {cl['VDISP']:.0f} ± {cl['VDISP_ERR']:.0f} km/s "
      f"({cl['VDISP_TYPE']})  BEST_Z {cl['BEST_Z']:.4f} ({cl['BEST_Z_TYPE']})")

m = mem["MEM_MATCH_ID"] == cl["MEM_MATCH_ID"]
cosd = np.cos(np.radians(cl["DEC"]))
dx = (mem["RA"][m] - cl["RA"]) * cosd * 60
dy = (mem["DEC"][m] - cl["DEC"]) * 60
pm, mag = mem["PMEM"][m], mem["REFMAG"][m]
o = np.argsort(pm)
r_lam = cl["R_LAMBDA"] / reg.mpc_per_deg_np(cl["Z_LAMBDA"]) * 60

fig, ax = plt.subplots(figsize=(6, 5.2), constrained_layout=True)
sc = ax.scatter(dx[o], dy[o], c=pm[o], cmap=RAMP, vmin=0, vmax=1,
                s=8 + 60 * 10 ** (-0.4 * (mag[o] - mag.min())), edgecolor="white", lw=0.5)
ax.add_patch(plt.Circle((0, 0), r_lam, fill=False, color=GREY, lw=1, label="R_LAMBDA"))
ok = cl["ID_CENT"] >= 0
cx = (cl["RA_CENT"][ok] - cl["RA"]) * cosd * 60
cy = (cl["DEC_CENT"][ok] - cl["DEC"]) * 60
ax.set(xlim=(1.25 * r_lam, -1.25 * r_lam), ylim=(-1.25 * r_lam, 1.25 * r_lam),
       xlabel="ΔRA cos Dec [arcmin]", ylabel="ΔDec [arcmin]",
       title=rf"$\\lambda$ = {cl['LAMBDA']:.0f}, $z_\\lambda$ = {cl['Z_LAMBDA']:.3f}: {m.sum()} members")
ax.set_aspect("equal")
label_candidates(ax, cx, cy, cl["P_CEN"][ok])
ax.scatter(0, 0, marker="*", s=110, color=ORANGE, edgecolor="white", lw=0.5, zorder=4,
           label="centre")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
fig.colorbar(sc, cax=ax.inset_axes([1.03, 0.1, 0.035, 0.8]), label="PMEM")
plt.show()
'''))

    c.append(md("""
    ## Comparison with the SZ cluster ACT-CL J0012.9-0857

    When the sweeps contain it, the Sunyaev–Zel'dovich (SZ) cluster ACT-CL J0012.9-0857 of the
    Atacama Cosmology Telescope (ACT; Hilton et al. 2021, z = 0.352) serves as an external check.
    The cell lists the `rema` clusters centred within 3′ of its SZ position, and the centring of the
    richest of them.
    The scan notebook measures the same cluster from its position alone.
    """))

    c.append(code('''
if SKY.contains(ACT.ra.deg, ACT.dec.deg):
    Z_ACT = 0.352
    sep = SkyCoord(cat["RA"], cat["DEC"], unit="deg").separation(ACT).arcmin
    near = np.flatnonzero(sep < 3)
    near = near[np.argsort(sep[near])]
    cols = ("MEM_MATCH_ID", "LAMBDA", "Z_LAMBDA", "Z_LAMBDA_E", "SPEC_Z_BOOT", "N_MEMBERS", "VDISP")
    tab = Table({"SEP_ARCMIN": sep[near], **{k: cat[k][near] for k in cols}})
    for col, fmt in (("SEP_ARCMIN", ".2f"), ("LAMBDA", ".1f"), ("Z_LAMBDA", ".4f"),
                     ("Z_LAMBDA_E", ".4f"), ("SPEC_Z_BOOT", ".4f"), ("VDISP", ".0f")):
        tab[col].format = fmt
    tab.pprint(max_width=-1)
    j = near[np.argmax(lam[near])]
    off = sep[j] / 60 * reg.mpc_per_deg_np(zl[j])
    ok = cat["ID_CENT"][j] >= 0
    cand = SkyCoord(cat["RA_CENT"][j][ok], cat["DEC_CENT"][j][ok], unit="deg").separation(ACT).arcmin
    print(f"\\nrichest within 3′: λ {lam[j]:.1f}, centred {sep[j]:.2f}′ = {off:.2f} h⁻¹Mpc from the SZ position")
    print("centre candidates: " + ", ".join(f"{s:.2f}′ (P_CEN {p:.3f})"
                                            for s, p in zip(cand, cat["P_CEN"][j][ok])))
    print(f"(Z_LAMBDA − z_ACT)/(1 + z_ACT) = {(zl[j] - Z_ACT) / (1 + Z_ACT):+.4f}, "
          f"(SPEC_Z_BOOT − z_ACT)/(1 + z_ACT) = {(cat['SPEC_Z_BOOT'][j] - Z_ACT) / (1 + Z_ACT):+.4f}")
else:
    print("ACT-CL J0012.9-0857 is not in these sweeps")
'''))

    c.append(md("""
    For this cluster, the members' spectroscopic redshifts and z_λ agree, and both lie about
    0.01 (1 + z) below the ACT redshift.
    No spectroscopic redshift within 6′ is near the ACT value (see the scan notebook).
    Blind mode centres the cluster on its brightest member, which lies outside the 0.4 h⁻¹Mpc search
    radius that scan mode uses around an input position.
    """))

    c.append(md("""
    ## Comparison with the production catalogue

    The DR11 south production run used the same calibration, configuration, galaxies and randoms
    over the whole footprint, as regions of about 100 deg² with 2° buffers.
    Its merged catalogues are on the data system next to the sweeps (`PRODUCTS`), in two parts that
    meet at RA 0° and 240° and at Dec −85°.
    Inside these sweeps, its clusters should be those of this notebook.
    Near the edges of the sweeps they may differ, because the production run also had the galaxies
    beyond them, except across the boundaries of the two parts.

    The cell matches the clusters by their central galaxy (ID_CENT[0]) and compares them against the
    distance to the edge of the sweeps (of their bounding box when they do not tile a rectangle).
    """))

    c.append(code('''
import json

from rema.io.tables import read_catalog


def production_catalogue(sky):
    """Clusters of the production parts centred in ``sky``, with the part number (PART)."""
    parts = []
    for k, run in enumerate(RUNS):
        f = run / "clusters_dr11.fits"
        if not f.exists():
            print(f"{run.name}: not available yet")
            continue
        pc, _, _ = read_catalog(f, members=False)
        qa = json.loads((run / "clusters_dr11_qa.json").read_text())
        keep = sky.contains(pc["RA"], pc["DEC"])
        parts.append({**{c: np.asarray(v)[keep] for c, v in pc.items()}, "PART": np.full(int(keep.sum()), k)})
        same = qa.get("calibrations") == [file_sha1(CALIB)]
        print(f"{run.name}: {len(pc['RA']):,} clusters, {int(keep.sum()):,} in these sweeps; "
              f"{'same' if same else 'another'} calibration")
    return {c: np.concatenate([q[c] for q in parts]) for c in parts[0]} if parts else None


prod = production_catalogue(SKY)
if prod is not None and len(prod["RA"]):
    where = {k: i for i, k in enumerate(np.asarray(prod["ID_CENT"])[:, 0])}
    j = np.array([where.get(k, -1) for k in np.asarray(cat["ID_CENT"])[:, 0]])
    b = SKY.bounding()
    cosd = np.cos(np.radians(cat["DEC"]))
    edge = np.minimum.reduce([cat["DEC"] - b.dec_min, b.dec_max - cat["DEC"],
                              (cat["RA"] - b.ra_min) * cosd, (b.ra_max - cat["RA"]) * cosd])
    rows = []
    for lo, hi in ((0.0, 1.0), (1.0, 2.3), (2.3, 99.0)):
        s = (lam >= 20) & (edge >= lo) & (edge < hi)
        m = s & (j >= 0)
        rel = np.abs(prod["LAMBDA"][j[m]] / lam[m] - 1)
        dz = np.abs(prod["Z_LAMBDA"][j[m]] - zl[m])
        rows.append((f"{lo:.1f}-{hi:.1f}", int(s.sum()), m.sum() / max(s.sum(), 1),
                     np.median(rel) if m.any() else np.nan, dz.max() if m.any() else np.nan))
    tab = Table(rows=rows, names=("EDGE_DEG", "N_LAMBDA_GE_20", "SAME_CENTRE", "MEDIAN_DLAMBDA_REL", "MAX_DZ"))
    for col, fmt in (("SAME_CENTRE", ".1%"), ("MEDIAN_DLAMBDA_REL", ".2e"), ("MAX_DZ", ".1e")):
        tab[col].format = fmt
    tab.pprint(max_width=-1)
    lp = np.asarray(prod["LAMBDA"])
    print(f"production clusters with λ ≥ 20 in these sweeps: {int(np.sum(lp >= 20))}, "
          f"this notebook: {int(np.sum(lam >= 20))}")
'''))

    c.append(md("""
    ## Runtimes
    """))

    c.append(code('''
for step, sec in T.items():
    print(f"{step:10s} {sec:7.1f} s")
print(f"{'total':10s} {sum(T.values()):7.1f} s on {jax.devices()[0].device_kind}")
'''))

    c.append(md("""
    ## The same run from the command line

    Repeat `--box` once per box of the sky; the sweeps here tile a single rectangle.

    ```bash
    rema ingest $REMA_DATA/sweep/11.0/sweep-000m005-005p000.fits \\
         $REMA_DATA/sweep/11.0/sweep-000m010-005m005.fits \\
         $REMA_DATA/sweep/11.0/sweep-000m015-005m010.fits --outdir galaxies
    rema maps $REMA_DATA/randoms/randoms-south-1-*.fits --box 0 5 -15 0 --out footprint.fits
    rema blind --galaxies galaxies --box 0 5 -15 0 --calib CALIB --footprint footprint.fits \\
         --checkpoint checkpoint --specpost --out clusters.fits
    ```

    - **Configuration:** `rema blind` uses the configuration stored in the calibration unless
      `--config` is given.
      `rema ingest` and `rema maps` have none to read, so pass them `--config` when the calibration
      was made with a non-default configuration (write it with `cal.config.to_yaml("config.yaml")`).
    - **GPU:** set `JAX_PLATFORMS=cuda`.
    """))
    return c


# --------------------------------------------------------------------------- pipeline notebook
def pipeline_cells():
    c = []
    c.append(md("""
    # The HPC pipeline on a set of sweeps, and the region boundaries

    The full DR11 south blind run on a high-performance computing (HPC) cluster cuts the sky into
    292 regions of about 100 deg², one SLURM array task each (`scripts/slurm/rema_dr11_blind.sh`;
    see the HPC page of the documentation).
    The same stages, with the same task script (`scripts/slurm/rema_task.sh`), run here on the
    sweeps of the blind notebook, cut into one region per sweep.
    The merged catalogue is then compared with the blind notebook's one-region catalogue of the same
    sweeps and calibration, to measure what the region boundaries change.

    **Clusters near a boundary:**

    - A region reads the galaxies and randoms of its *data box*, which is its *own box* grown by a
      2° buffer, and keeps the clusters whose final centre lies in its own box.
    - The own boxes tile the sky without overlap, so the merged catalogue has no duplicates, and
      `MEM_MATCH_ID = region << 32 | rank` is unique.
    - Sweeps are only I/O units.
      A cluster across two sweeps is seen whole by the region that owns its centre.
    - The 2° buffer covers what changes a cluster directly: its aperture, plus a higher-ranked
      neighbour's mask radius and seed offset, at most about 1.6° at z = 0.05.
    - Percolation chains that run beyond the buffer can still change a cluster, at second order.

    Run the blind notebook first.
    With three sweeps the regions take about 1.4 times the one-region time, because the buffers are
    read twice.
    """))

    c.append(md("""
    ## Setup and parameters

    `SWEEPS`, `REMA_DATA` and `REMA_WORK` must be the blind notebook's (`REMA_DATA` is read only,
    everything is written to `REMA_WORK`).
    `OUTDIR` is laid out like an HPC run directory, and its `galaxies/` points to the per-sweep
    tables that the blind notebook wrote.
    The stages run the task script with the environment variables the driver would set.
    `CONFIG` is the calibration's configuration, which the regions require of the galaxy tables.
    `AREA_BOX` restricts the run to the sweeps, `TARGET_AREA=25` with `BAND_HEIGHT=5` gives one
    region per sweep, and `NRAND` is the number of randoms files present, as in the production run.
    """))

    c.append(code(SETUP_COMMON + SWEEPS_DEFAULT + '''
import json
import subprocess

import rema
from rema.calibration import Calibration
from rema.io.tables import read_catalog, read_header
from rema.pipeline import file_sha1, plan_boxes, read_plan, region_path, required_buffer
from rema.sky.regions import sweep_union

TASK = Path(rema.__file__).resolve().parents[1] / "scripts" / "slurm" / "rema_task.sh"
OUTDIR = REMA_WORK / "pipeline"
OUTDIR.mkdir(parents=True, exist_ok=True)
GALDIR = REMA_WORK / "galaxies"
if not (OUTDIR / "galaxies").exists():
    (OUTDIR / "galaxies").symlink_to(GALDIR)
# The calibration's configuration, for the stages that have no calibration to read it from
# (ingest, randoms, maps): galaxy tables made with another one are refused by the regions.
CONFIG = OUTDIR / "config.yaml"
Calibration.read(CALIB).config.to_yaml(CONFIG)

SKY = sweep_union(SWEEPS)
BOUND = SKY.bounding()
area_box = ";".join(f"{b.ra_min:g} {b.ra_max:g} {b.dec_min:g} {b.dec_max:g}" for b in SKY.boxes)
# Products stay in OUTDIR, never in the production folders a sourced ccin2p3.env may point to.
ENV = {**os.environ, "DR11": str(REMA_DATA), "OUTDIR": str(OUTDIR), "CALIB": str(CALIB), "CONFIG": str(CONFIG),
       "CLUSTERS_DIR": str(OUTDIR), "MEMBERS_DIR": str(OUTDIR),
       "AREA_BOX": area_box, "TARGET_AREA": "25", "BAND_HEIGHT": "5", "BUFFER": "2",
       "NRAND": str(len(RANDOMS)), "CHUNK": "100000", "DEVICE": "gpu" if jax.default_backend() == "gpu" else "cpu",
       "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"}


def stage(*args):
    """Run one stage of the task script, as a SLURM array task would; returns the seconds."""
    t0 = time.perf_counter()
    print("$ rema_task.sh " + " ".join(map(str, args)))
    r = subprocess.run(["bash", str(TASK), *map(str, args)], env=ENV, capture_output=True, text=True)
    lines = [l for l in r.stderr.splitlines() if " rema" in l and "WARNING" not in l
             and not re.search(r"seeds \\(K=|round \\d+,", l)]
    print("\\n".join("  " + l[9:] for l in lines[-6:]))
    if r.returncode:
        print(r.stderr[-3000:])
        raise RuntimeError(f"stage {args} failed")
    return time.perf_counter() - t0


print(f"rema {rema.__version__}; {len(SWEEPS)} sweeps, {SKY.area_deg2():.1f} deg²; AREA_BOX = {area_box}")
print(f"device for the regions: {ENV['DEVICE']}")
'''))

    c.append(code(STYLE))

    c.append(md("""
    ## Galaxy tables and randoms index

    On the HPC these two stages are arrays:

    - **ingest:** one task per chunk of 20 sweeps, which reads the 1.8 TB of sweeps once;
    - **randoms:** one task per randoms file, which reads each 23 GB file once and writes a copy of
      the needed columns sorted by HEALPix pixel.

    A region's footprint then reads only the rows of its data box.
    Here the per-sweep tables already exist, so the ingest stage keeps them, and the randoms index
    covers only the sweeps (`AREA_BOX`).
    """))

    c.append(code('''
T["ingest"] = stage("ingest", 0)
t0 = time.perf_counter()
for k in range(len(RANDOMS)):
    stage("randoms", k)
T["randoms"] = time.perf_counter() - t0
idx = OUTDIR / "randoms_index"
rows = [json.loads((idx / f"randoms-south-1-{k}.json").read_text())["nrows"] for k in range(len(RANDOMS))]
print(f"randoms index: {len(rows)} files, {sum(rows):,} rows")
'''))

    c.append(md("""
    ## The region plan

    `rema regions` plans the regions from the galaxy counts in the headers of the per-sweep tables.

    - Dec bands follow the sweep rows: 10° bands in production, 5° here.
      The polar cap (|Dec| > 85°) is one full-RA ring.
    - In each band, own boxes are runs of whole sweeps, starting after the largest RA gap so that RA
      0/360 is handled.
      Each run holds about `TARGET_AREA` deg².
    - Regions above `MAX_GAL` galaxies, or `MAX_PAIRS` estimated percolation pairs, are split.
    - Regions are numbered by decreasing estimated cost.

    Each data box is the own box grown by the buffer, cut here to the sweeps (`AREA_BOX`).
    The planner checks the buffer against `required_buffer`: the *first-order* reach is the aperture
    plus a neighbour's mask radius and seed offset, and the *exact* reach is the full dependency
    radius of the percolation.
    """))

    c.append(code('''
T["plan"] = stage("plan")
plan, meta = read_plan(OUTDIR / "regions.fits")
rids = [int(r) for r in plan["REGION_ID"]]
print(f"{len(rids)} regions, PLANHASH {meta['PLANHASH']}")
for r in rids:
    own, data = plan_boxes(plan, r, meta)
    print(f"  region {r}: own {own.as_tuple()}, data Dec {data.bounding().dec_min:.0f} to "
          f"{data.bounding().dec_max:.0f}, {data.area_deg2():.0f} deg², "
          f"{plan['NGAL_DATA'][rids.index(r)] / 1e6:.2f} M galaxies")
need = {lam: required_buffer(Calibration.read(CALIB).config, lam) for lam in (30, 100, 300)}
for lam, d in need.items():
    print(f"  λ = {lam:3d} at z = 0.05: first-order reach {d['first_order']:.2f}°, exact {d['exact']:.2f}°")

fig, ax = plt.subplots(figsize=(5.2, 6.2), constrained_layout=True)
for k, r in enumerate(rids):
    own, data = plan_boxes(plan, r, meta)
    col = (BLUE, ORANGE, AQUA)[k % 3]
    outline(ax, data, color=col, lw=1, ls=(0, (2, 2)))
    outline(ax, own, color=col, lw=2.5)
    ax.text(0.5 * (own.ra_min + own.ra_max), 0.5 * (own.dec_min + own.dec_max), f"region {r}",
            ha="center", va="center", color=col)
outline(ax, SKY, color="black", lw=0.8)
ax.set(xlim=(BOUND.ra_max + 2.5, BOUND.ra_min - 2.5), ylim=(BOUND.dec_min - 2.5, BOUND.dec_max + 2.5),
       xlabel="RA [deg]", ylabel="Dec [deg]", title="own boxes (solid) and data boxes (dashed)")
ax.set_aspect(1 / np.cos(np.radians(0.5 * (BOUND.dec_min + BOUND.dec_max))))
plt.show()
'''))

    c.append(md("""
    ## Region runs

    Each region is one task: `rema maps` builds its footprint from the randoms index, and
    `rema blind` runs with `--regions/--region-id`.
    On the HPC the first region runs alone to fill the shared JAX compilation cache, then the others
    run in parallel; here they run one after the other.

    As with the driver, only the missing or stale regions run: those without a catalogue, or whose
    catalogue was made with another plan or calibration (`rema status`).
    Each catalogue's header records the plan, the calibration, the device and the run statistics.
    """))

    c.append(code('''
status = subprocess.run(["rema", "status", "--plan", str(OUTDIR / "regions.fits"), "--runs",
                         str(OUTDIR / "regions"), "--calib", str(CALIB)], env=ENV,
                        capture_output=True, text=True).stdout
todo = [int(i) for i in re.search(r"^todo_ids=(.*)$", status, re.M).group(1).split(",") if i]
print(status.splitlines()[0])
for r in rids:
    if r in todo:
        T[f"region {r}"] = stage("region", r)
rows = []
for r in rids:
    h = read_header(region_path(OUTDIR / "regions", r), 0)
    rows.append((r, h["NCLUSTER"], h["NGAL"], h["NCAND"], h["NDEP"], h["TTOTAL"], h["PEAKRSS"], h["DEVICE"]))
Table(rows=rows, names=("REGION", "NCLUSTER", "NGAL", "NCAND", "NDEP", "TTOTAL", "PEAKRSS", "DEVICE")).pprint(max_width=-1)
'''))

    c.append(md("""
    ## Merge and quality assurance

    `rema merge` concatenates the region catalogues and writes a quality-assurance (QA) file:

    - every MEM_MATCH_ID is unique;
    - every centre lies in its region's own box;
    - clusters within 1′ and |Δz| < 0.02(1 + z) of each other in different regions are listed;
    - no member lacks a cluster;
    - galaxies whose total membership exceeds 1 are counted, within one region and across regions;
    - all regions used the same rema version, calibration and configuration;
    - the cluster density is compared with uniform points, against the distance to internal edges.
    """))

    c.append(code('''
T["merge"] = stage("merge")
qa = json.loads((OUTDIR / "clusters_dr11_qa.json").read_text())
for k in ("n_regions", "n_done", "n_clusters", "duplicate_ids", "centres_outside_own", "close_pairs",
          "close_pairs_cross_region", "members_without_cluster", "galaxies_pmem_over_1",
          "galaxies_pmem_over_1_cross_region", "versions", "calibrations"):
    print(f"{k:34s} {qa.get(k)}")
merged, mmem, _ = read_catalog(OUTDIR / "clusters_dr11.fits", members=False)
'''))

    c.append(md("""
    ## Effect of the region boundaries

    The blind notebook processed the same sweeps as one region, with the same calibration, so its
    catalogue is the reference: a run without internal boundaries.
    Clusters are matched by their central galaxy (ID_CENT[0]).
    For each reference cluster, the cell gives the distance to the nearest internal boundary between
    regions and shows, against that distance, whether the cluster is found with the same centre and
    how much its λ and z_λ change.

    Far from the boundaries, only floating-point noise should remain.
    The catalogues are made on the same device, so the arrays have the same shapes, but regions
    batch their candidates differently.
    """))

    c.append(code('''
ref_path = REMA_WORK / "blind" / "clusters.fits"
ref, _, rh = read_catalog(ref_path, members=False)
assert rh.get("SWEEPS") == ",".join(sorted(SWEEPS))[:1000], "run the blind notebook with the same SWEEPS"
assert rh.get("CALSHA1") == file_sha1(CALIB), "run the blind notebook with the same calibration"

# Distance (deg) to the nearest internal boundary: own-box edges shared by two regions.
owns = [plan_boxes(plan, r, meta)[0] for r in rids]
edges_dec = sorted({b.dec_min for b in owns} & {b.dec_max for b in owns})
edges_ra = sorted({b.ra_min % 360 for b in owns} & {b.ra_max % 360 for b in owns})


def boundary_distance(ra, dec):
    d = np.full(np.size(ra), np.inf)
    for e in edges_dec:
        d = np.minimum(d, np.abs(dec - e))
    for e in edges_ra:
        dra = np.abs((ra - e + 180) % 360 - 180) * np.cos(np.radians(dec))
        d = np.minimum(d, dra)
    return d


dist = boundary_distance(ref["RA"], ref["DEC"])
pos = {int(c): k for k, c in enumerate(merged["ID_CENT"][:, 0])}
found = np.array([int(c) in pos for c in ref["ID_CENT"][:, 0]])
k = np.array([pos.get(int(c), 0) for c in ref["ID_CENT"][:, 0]])
dlam = np.where(found, merged["LAMBDA"][k] / ref["LAMBDA"] - 1, np.nan)
dzl = np.where(found, merged["Z_LAMBDA"][k] - ref["Z_LAMBDA"], np.nan)
print(f"reference: {ref['LAMBDA'].size:,} clusters; merged: {merged['LAMBDA'].size:,}; "
      f"internal boundaries at Dec {edges_dec} and RA {edges_ra}")
bins = np.array([0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 99])
print(" distance [deg]   N(λ≥5)  same centre   N(λ≥20)  same centre   median |Δλ/λ|   max |Δz|")
for lo, hi in zip(bins[:-1], bins[1:]):
    s = (dist >= lo) & (dist < hi)
    s5, s20 = s & (ref["LAMBDA"] >= 5), s & (ref["LAMBDA"] >= 20)
    if not s5.any():
        continue
    f5 = found[s5].mean()
    f20 = found[s20].mean() if s20.any() else np.nan
    g = s5 & found
    print(f"  {lo:4.2f}-{hi:5.2f}     {s5.sum():6d}     {f5:6.1%}     {s20.sum():6d}     {f20:6.1%}"
          f"        {np.nanmedian(np.abs(dlam[g])) if g.any() else np.nan:9.2e}   "
          f"{np.nanmax(np.abs(dzl[g])) if g.any() else np.nan:8.1e}")
'''))

    c.append(code('''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
mid = 0.5 * (bins[:-2] + bins[1:-1])
for lmin, col in ((5, "#86b6ef"), (10, BLUE), (20, "#0d366b")):
    s = ref["LAMBDA"] >= lmin
    frac = [found[s & (dist >= lo) & (dist < hi)].mean() if np.any(s & (dist >= lo) & (dist < hi))
            else np.nan for lo, hi in zip(bins[:-2], bins[1:-1])]
    ax1.plot(mid, frac, marker="o", color=col, label=rf"$\\lambda \\geq {lmin}$")
ax1.axvline(2.0, color=GREY, lw=1, ls=(0, (2, 2)), label="buffer (2°)")
ax1.axvline(need[100]["first_order"], color=ORANGE, lw=1, label="first-order reach, λ = 100")
ax1.set(xlabel="distance to the nearest internal boundary [deg]", ylabel="same centre as one region",
        ylim=(0, 1.05))
ax1.legend(loc="lower right")
s = (ref["LAMBDA"] >= 5) & found
ax2.scatter(dist[s], np.abs(dlam[s]) + 1e-7, s=4, color=BLUE, alpha=0.5, lw=0)
ax2.axvline(2.0, color=GREY, lw=1, ls=(0, (2, 2)))
ax2.set(yscale="log", xlabel="distance to the nearest internal boundary [deg]",
        ylabel=r"$|\\Delta\\lambda / \\lambda|$ (+1e-7)", xlim=(0, min(5, dist[np.isfinite(dist)].max())))
plt.show()
'''))

    c.append(md("""
    Clusters whose z_λ changes by more than 0.01, and how their z_λ iteration ended in the
    one-region run (Z_LAMBDA_NITER; the iteration stops at `zlambda.maxiter` = 5 without
    converging):
    """))

    c.append(code('''
changed = found & (np.abs(dzl) > 0.01)
nit = ref["Z_LAMBDA_NITER"]
cap = Calibration.read(CALIB).config.zlambda.maxiter
print(f"{changed.sum()} clusters with |Δz_λ| > 0.01 ({changed.mean():.2%}); "
      f"{np.sum(changed & (nit >= cap))} of them stopped at maxiter = {cap}, as did "
      f"{np.mean(nit[ref['LAMBDA'] >= 5] >= cap):.0%} of the λ ≥ 5 clusters")
if changed.any():
    t = Table({"LAMBDA": ref["LAMBDA"][changed], "LAMBDA_REGIONS": merged["LAMBDA"][k[changed]],
               "Z_LAMBDA": ref["Z_LAMBDA"][changed], "Z_LAMBDA_REGIONS": merged["Z_LAMBDA"][k[changed]],
               "NITER": nit[changed], "DIST_DEG": dist[changed]})
    for col in t.colnames:
        if t[col].dtype.kind == "f":
            t[col].format = ".3f" if col.startswith("Z") or col == "DIST_DEG" else ".1f"
    t.sort("DIST_DEG")
    t.pprint(max_width=-1, max_lines=30)
'''))

    c.append(md("""
    ### Interpretation of the boundary comparison

    - **Same centre** is the fraction of reference clusters whose central galaxy is the central of a
      merged cluster.
      Close to a boundary, a region does not see the percolation history beyond its buffer, so a
      low-λ cluster there can be percolated differently: it may lose its candidacy, or be absorbed
      by, or absorb, a neighbour.
      The effect fades with distance and with richness.
    - **Δλ and Δz** of matched clusters measure the same differences in the values.
      Far from every boundary only floating-point noise remains: float32 results change at about
      1e-4 with the batch composition, which can reorder near-tied candidates.
    - A z_λ iteration that stops at the iteration cap has not converged, and the float32 noise can
      send it to another solution, at any distance from a boundary.
      The table above shows whether the changed clusters are of that kind; Z_LAMBDA_NITER flags them
      in the catalogue.

    In production, a region is 10° × 10° and its buffer is 2°.
    Close to the boundaries, the density profile in the merge QA (`edge_profile`) shows whether
    clusters are lost or doubled.
    """))

    c.append(md("""
    ## Runtimes

    Regions reread their buffers, so with one region per sweep the total area processed is larger
    than that of the sweeps.
    With 100 deg² regions and 2° buffers the overhead is about 2×.
    """))

    c.append(code('''
for step, sec in T.items():
    print(f"{step:12s} {sec:7.1f} s")
regions_total = sum(float(read_header(region_path(OUTDIR / "regions", r), 0)["TTOTAL"]) for r in rids)
t_one = rh.get("TBLIND")
print(f"blind runs of the regions (headers): {regions_total:.0f} s against {t_one:.0f} s for the "
      f"one-region run" if t_one else f"blind runs of the regions: {regions_total:.0f} s")
'''))

    c.append(md("""
    ## The same run on an HPC cluster

    The driver submits these stages as SLURM jobs.
    Each phase submits only what is missing, and the run waits for a person to check the
    calibration between the two phases:

    ```bash
    export DR11=/path/to/legacysurvey/dr11/south OUTDIR=$SCRATCH/rema_dr11 DEVICE=gpu PART_GPU=gpu
    scripts/slurm/rema_dr11_blind.sh prepare          # ingest + randoms index (arrays)
    rema regions --galaxies $OUTDIR/galaxies --calib-suggest 400 --config scripts/slurm/dr11_south.yaml
    CALIB_BOX="150 170 -5 15" scripts/slurm/rema_dr11_blind.sh prepare    # calibration
    # check $OUTDIR/calib/plots and the calibration header, then:
    CALIB=$OUTDIR/calib/calib.fits scripts/slurm/rema_dr11_blind.sh run   # plan, regions, merge
    CALIB=$OUTDIR/calib/calib.fits scripts/slurm/rema_dr11_blind.sh status
    ```

    The calibration box above is an example: use one that `--calib-suggest` proposes.
    After failures or timeouts, rerun the same command: only the missing or stale regions are
    submitted.
    """))
    return c


# --------------------------------------------------------------------------- scan notebook
def scan_cells():
    c = []
    c.append(md(f"""
    # One cluster in scan mode, with spectroscopic post-processing

    Scan mode runs redMaPPer's zscan at given positions (X-ray or Sunyaev–Zel'dovich, SZ,
    candidates); the target here is the SZ cluster ACT-CL J0012.9-0857, given by its position only.
    At the input position, λ(z) and the likelihood LNLAMLIKE(z) are computed on Δz = 0.005 steps
    from z = 0.05 to 1.0 in a fixed 0.5 h⁻¹Mpc aperture, and ZMAX is the likelihood peak.
    Starting from ZMAX, z_λ is refined with the percolation aperture (r0 = 1 h⁻¹Mpc, β = 0.2).
    An optical centre is then chosen within 0.4 h⁻¹Mpc of the input position (wcen centring), and λ
    and z_λ are recomputed there (LAMBDA_OPT, Z_LAMBDA_OPT).
    The spectroscopic post-processing adds the cluster redshift and velocity dispersion from the
    members' Z_SPEC.
    The scan itself takes under a minute on a GPU; reading the randoms files takes most of the
    runtime.
    """))

    c.append(md("""
    ## Setup and parameters

    The notebook reads `REMA_DATA`, the DR11 south directory (shared, read only: sweeps, randoms,
    and the calibration and catalogues of the production run in `rema/`; at CC-IN2P3 the default is
    the DR11 data system).
    It writes to `REMA_WORK` (yours, default `/sps/lsst/users/$USER/rema_work` at CC-IN2P3, else
    `~/rema_work`).
    The ACT redshift is used only for the comparisons at the end.
    """))

    c.append(code(SETUP_COMMON + '''
import rema
from rema.calibration import Calibration
from rema.io.legacy import ingest
from rema.io.tables import write_catalog
from rema.model.cosmo import CosmoTable
from rema.modes import specpost
from rema.modes.common import Region
from rema.modes.scan import run_scan
from rema.sky.maps import build_footprint, read_randoms
from rema.sky.regions import Box, sweeps_overlapping

WORK = REMA_WORK / "scan"
WORK.mkdir(parents=True, exist_ok=True)

NAME = "ACT-CL J0012.9-0857"
RA, DEC = 3.23333, -8.95419
Z_ACT = 0.352          # ACT DR5 (spectroscopic), for the comparison at the end only

print(f"rema {rema.__version__}, jax {jax.__version__}, devices: {jax.devices()}")
'''))

    c.append(code(STYLE))

    c.append(md("""
    ## Galaxies and footprint around the target

    The galaxies and the footprint are needed only in the box `Box(RA, RA, DEC, DEC).buffered(1.0)`
    around the target, about 4 deg².
    The largest aperture is the neighbour radius of the percolation aperture,
    1.2 r0 3^β = 1.5 h⁻¹Mpc, plus the 0.4 h⁻¹Mpc of the centre search.
    At the lowest redshift of the scan, z = 0.05, these 1.9 h⁻¹Mpc subtend 0.77°, so a 1° buffer is
    enough.
    The configuration comes from the calibration file.

    `read_randoms` scans the whole 23 GB randoms file and keeps the randoms in the box.
    Read from disk, it takes about a minute and dominates the runtime of a single scan; here the
    file was in the page cache.
    On an HPC cluster, footprints are made once per region and read back with `Footprint.read`.
    """))

    c.append(code('''
cal = Calibration.read(CALIB)
cfg = cal.config

box = Box(RA, RA, DEC, DEC).buffered(1.0)
cosmo = CosmoTable.from_config(cfg.cosmology)
rc = cfg.richness
r_max = rc.maxrad_factor * rc.percolation.r0 * 3 ** rc.percolation.beta + cfg.centering.scan_maxrad
z_min = cfg.scan.zrange[0]
print(f"box RA {box.ra_min:.3f} to {box.ra_max:.3f}, Dec {box.dec_min:.3f} to {box.dec_max:.3f}: "
      f"{box.area_deg2():.2f} deg²")
print(f"largest aperture {r_max:.2f} h⁻¹Mpc = {r_max / float(cosmo.mpc_per_deg(z_min)):.2f}° "
      f"at z = {z_min}")

sweeps = sweeps_overlapping(box, REMA_DATA / "sweep" / "11.0")
t0 = time.perf_counter()
gal = ingest(sweeps, WORK / "galaxies.fits", cfg, box=box)
T["ingest"] = time.perf_counter() - t0
print(f"{gal['ID'].size:,} galaxies, {np.sum(gal['ZSPEC'] > 0):,} with ZSPEC > 0, "
      f"in {T['ingest']:.0f} s")

t0 = time.perf_counter()
rnd, density = read_all_randoms(cfg, box)
fp = build_footprint(rnd, cfg, box=box, density=density)
fp.write(WORK / "footprint.fits")
T["footprint"] = time.perf_counter() - t0
print(f"footprint: {rnd['RA'].size:,} randoms, unmasked area {fp.area_deg2():.2f} deg², "
      f"in {T['footprint']:.0f} s")
'''))

    c.append(md("""
    ## Calibration and zred

    The calibration is the DR11 griz calibration of the production run, fitted on RA 160–180° and
    190–210°, Dec −10° to 10°: red sequence, zred correction, χ² and zred backgrounds, z_λ
    correction and the wcen centring model.
    `Region.build` computes zred for every galaxy.
    """))

    c.append(code('''
print(f"{CALIB.name}: rema {cal.meta['REMAVER']}, bands {cal.meta['BANDS']}, reference "
      f"{cal.meta['REFBAND']}, χ² mode {cal.meta['CHI2MODE']}, wcen from {cal.meta['NWCEN']} clusters")

t0 = time.perf_counter()
reg = Region.build(gal, cal.rs, cfg, footprint=fp, zredcorr=cal.zredcorr, bkg=cal.bkg,
                   zlcorr=cal.zlcorr, zbkg=cal.zbkg, wcen_params=cal.wcen)
T["zred"] = time.perf_counter() - t0
method = reg.centering_method()
print(f"zred for {reg.gal['ZRED'].size:,} galaxies in {T['zred']:.1f} s; centring: {method}")
'''))

    c.append(md("""
    ## Scan and spectroscopic post-processing

    `run_scan` takes lists of positions (and identifiers), processed in batches of 128.
    The spectroscopic post-processing uses the members of the fit at the input position
    (PMEM ≥ 0.01).
    The output is written as `rema scan` writes it.
    """))

    c.append(code('''
t0 = time.perf_counter()
cat, mem = run_scan(reg, [RA], [DEC], ids=[0])
T["scan"] = time.perf_counter() - t0
nz = int(round((cfg.scan.zrange[1] - cfg.scan.zrange[0]) / cfg.scan.zstep)) + 1
assert cat["Z_STEPS"].shape == cat["LAMBDA_STEPS"].shape == cat["LIKELIHOOD_STEPS"].shape == (1, nz)
print(f"scan in {T['scan']:.1f} s: λ(z) at {nz} redshifts, z = {cat['Z_STEPS'][0, 0]:.3f} "
      f"to {cat['Z_STEPS'][0, -1]:.3f}; {mem['ID'].size} members")

t0 = time.perf_counter()
cat, mem = specpost.process(cat, mem, **dataclasses.asdict(cfg.spec))
T["specpost"] = time.perf_counter() - t0
path = write_catalog(WORK / "scan.fits", cat, mem, cfg, {"MODE": "scan", "CENTRING": method})
print(f"wrote {path}")
'''))

    c.append(md("""
    ## Measured properties of the cluster

    LMAX is λ at ZMAX in the 0.5 h⁻¹Mpc scan aperture.
    LAMBDA, Z_LAMBDA, SCALEVAL and MASKFRAC are those of the percolation aperture at the input
    position, and the …_OPT columns those at the optical centre.
    The offset in h⁻¹Mpc is at Z_LAMBDA_OPT.
    """))

    c.append(code('''
cl = {k: v[0] for k, v in cat.items()}
off = SkyCoord(RA, DEC, unit="deg").separation(SkyCoord(cl["RA_OPT"], cl["DEC_OPT"], unit="deg"))
off_mpc = off.deg * reg.mpc_per_deg_np(cl["Z_LAMBDA_OPT"])
rows = [
    ("input position (RA, Dec)", f"{cl['RA']:.5f}, {cl['DEC']:.5f}"),
    ("ZMAX, LMAX", f"{cl['ZMAX']:.3f}, {cl['LMAX']:.1f}" + (" (grid edge)" if cl["ZMAX_EDGE"] else "")),
    ("Z_LAMBDA", f"{cl['Z_LAMBDA']:.4f} ± {cl['Z_LAMBDA_E']:.4f}"),
    ("LAMBDA", f"{cl['LAMBDA']:.1f} ± {cl['LAMBDA_E']:.1f}"),
    ("RA_OPT, DEC_OPT", f"{cl['RA_OPT']:.5f}, {cl['DEC_OPT']:.5f}"),
    ("offset of the optical centre", f"{off.arcsec:.1f}″ = {off_mpc:.3f} h⁻¹Mpc"),
    ("Z_LAMBDA_OPT", f"{cl['Z_LAMBDA_OPT']:.4f} ± {cl['Z_LAMBDA_OPT_E']:.4f}"),
    ("LAMBDA_OPT", f"{cl['LAMBDA_OPT']:.1f} ± {cl['LAMBDA_OPT_E']:.1f}"),
    ("R_LAMBDA", f"{cl['R_LAMBDA']:.3f} h⁻¹Mpc"),
    ("SCALEVAL, MASKFRAC", f"{cl['SCALEVAL']:.3f}, {cl['MASKFRAC']:.3f}"),
    ("P_CEN[0], NCENT_GOOD", f"{cl['P_CEN'][0]:.3f}, {cl['NCENT_GOOD']}"),
    ("NSPEC, N_MEMBERS", f"{cl['NSPEC']}, {cl['N_MEMBERS']}"),
    ("SPEC_Z_BOOT", f"{cl['SPEC_Z_BOOT']:.4f} ± {cl['SPEC_ZERR_BOOT']:.4f}"),
    ("VDISP", f"{cl['VDISP']:.0f} ± {cl['VDISP_ERR']:.0f} km/s ({cl['VDISP_TYPE']})"),
    ("BEST_Z", f"{cl['BEST_Z']:.4f} ({cl['BEST_Z_TYPE']})"),
]
width = max(len(label) for label, _ in rows)
for label, value in rows:
    print(f"{label:<{width}}  {value}")

print(f"\\nagainst z_ACT = {Z_ACT}:")
for key in ("ZMAX", "Z_LAMBDA_OPT", "SPEC_Z_BOOT"):
    print(f"  ({key} − z_ACT)/(1 + z_ACT) = {(cl[key] - Z_ACT) / (1 + Z_ACT):+.4f}")

# Every spectroscopic redshift near the target between 0.30 and 0.42, members or not.
near = SkyCoord(gal["RA"], gal["DEC"], unit="deg").separation(SkyCoord(RA, DEC, unit="deg")).arcmin < 6
zs = np.sort(gal["ZSPEC"][near & (gal["ZSPEC"] > 0.30) & (gal["ZSPEC"] < 0.42)])
print(f"{zs.size} galaxies within 6′ with 0.30 < ZSPEC < 0.42: ZSPEC {zs.min():.4f} to "
      f"{zs.max():.4f}, {np.sum(np.abs(zs - Z_ACT) < 0.005)} within 0.005 of z_ACT")
'''))

    c.append(md("""
    z_λ at the optical centre (0.338) agrees with the spectroscopic redshift of the fourteen kept
    members (0.336 ± 0.002).
    z_λ and SPEC_Z_BOOT lie 0.010–0.012 (1 + z) below the ACT redshift (ZMAX, on the second maximum
    of the scan, lies 0.03 above).
    No spectroscopic redshift within 6′ is near the ACT redshift: the seventeen between 0.30 and
    0.42 span 0.327–0.341.
    The optical centre is 79″ (0.27 h⁻¹Mpc) from the SZ position, with the P_CEN printed above.
    Blind mode centres this cluster on its brightest member, 0.49 h⁻¹Mpc from the SZ position,
    outside the 0.4 h⁻¹Mpc search radius of scan mode (see the blind notebook).
    """))

    c.append(md("""
    ## Redshift scan and redshift probability

    The cell draws λ(z) and LNLAMLIKE(z) along the scan, and p(z) of the refined z_λ at the input
    position.
    LNLAMLIKE is undefined where λ ≤ 0; those steps are left out.
    Both curves have two maxima, at z = 0.340 and 0.395.
    The second is slightly higher in λ (34.1 against 32.1) and in the likelihood (40.0 against
    39.6), so ZMAX = 0.395.
    The refinement of z_λ in the percolation aperture starts from ZMAX and converges to the first
    maximum (z_λ = 0.340), where the spectroscopic members are.
    """))

    c.append(code('''
z, lz, like = cl["Z_STEPS"], cl["LAMBDA_STEPS"], cl["LIKELIHOOD_STEPS"]
ok = (lz > 0) & np.isfinite(like)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), constrained_layout=True)
axes[0].plot(z, np.where(lz > 0, lz, np.nan), color=BLUE, lw=1.5)
axes[1].plot(z[ok], like[ok], color=BLUE, lw=1.5)
for ax in axes[:2]:
    ax.axvline(cl["ZMAX"], color=ORANGE, lw=1, label=f"ZMAX {cl['ZMAX']:.3f}")
    ax.axvline(cl["Z_LAMBDA"], color=AQUA, lw=1, ls=(0, (1, 1.5)), label=f"Z_LAMBDA {cl['Z_LAMBDA']:.3f}")
    ax.set_xlabel("z")
axes[0].set_ylabel(r"$\\lambda$ in the 0.5 h⁻¹Mpc aperture")
axes[1].set_ylabel("LNLAMLIKE")
axes[1].legend(loc="upper right")
axes[2].plot(cl["PZBINS"], cl["PZ"], color=BLUE, lw=1.5, marker="o", ms=3)
axes[2].axvline(cl["Z_LAMBDA_RAW"], color=AQUA, lw=1, ls=(0, (1, 1.5)),
                label=f"Z_LAMBDA_RAW {cl['Z_LAMBDA_RAW']:.3f}")
axes[2].set(xlabel="z", ylabel="p(z)", ylim=(0, 1.3 * cl["PZ"].max()))
axes[2].legend(loc="upper left")
plt.show()
'''))

    c.append(md("""
    Left: members on the sky around the input position, coloured by PMEM and sized by z-band
    magnitude.
    The circles have radii R_LAMBDA and 0.4 h⁻¹Mpc (the centre search).
    The centre candidates are labelled with P_CEN; the optical centre is the most probable one.
    Right: rest-frame velocities of the members with a spectroscopic redshift, relative to SPEC_Z,
    with a Gaussian of width VDISP.
    """))

    c.append(code('''
cosd = np.cos(np.radians(DEC))


def offsets(ra, dec):
    """Offsets from the input position [arcmin]."""
    return (np.asarray(ra) - RA) * cosd * 60, (np.asarray(dec) - DEC) * 60


dx, dy = offsets(mem["RA"], mem["DEC"])
pm, mag = mem["PMEM"], mem["REFMAG"]
o = np.argsort(pm)
arcmin_per_mpc = 60 / reg.mpc_per_deg_np(cl["Z_LAMBDA"])
r_lam = cl["R_LAMBDA"] * arcmin_per_mpc

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.6), constrained_layout=True,
                               gridspec_kw={"width_ratios": [1.15, 1]})
sc = ax1.scatter(dx[o], dy[o], c=pm[o], cmap=RAMP, vmin=0, vmax=1,
                 s=8 + 60 * 10 ** (-0.4 * (mag[o] - mag.min())), edgecolor="white", lw=0.5)
ax1.add_patch(plt.Circle((0, 0), r_lam, fill=False, color=GREY, lw=1, label="R_LAMBDA"))
ax1.add_patch(plt.Circle((0, 0), cfg.centering.scan_maxrad * arcmin_per_mpc, fill=False,
                         color=GREY, lw=1, ls=(0, (1, 1.5)), label="0.4 h⁻¹Mpc"))
ax1.scatter(0, 0, marker="+", s=150, color="black", lw=1.5, label="input position")
okc = cl["ID_CENT"] >= 0
cx, cy = offsets(cl["RA_CENT"][okc], cl["DEC_CENT"][okc])
ax1.set(xlim=(1.2 * r_lam, -1.2 * r_lam), ylim=(-1.2 * r_lam, 1.2 * r_lam),
        xlabel="ΔRA cos Dec [arcmin]", ylabel="ΔDec [arcmin]", title=f"{NAME}: {pm.size} members")
ax1.set_aspect("equal")
label_candidates(ax1, cx, cy, cl["P_CEN"][okc])
ox, oy = offsets(cl["RA_OPT"], cl["DEC_OPT"])
ax1.scatter(ox, oy, marker="*", s=110, color=ORANGE, edgecolor="white", lw=0.5, zorder=4,
            label="optical centre")
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
fig.colorbar(sc, cax=ax1.inset_axes([1.03, 0.1, 0.035, 0.8]), label="PMEM")

vel, kept = mem["VEL"], mem["ISMEMBER_SPEC"]
has = np.isfinite(vel)
sig = cl["VDISP"]
if np.isfinite(sig):
    width = max(100.0, 100.0 * round(sig / 200))       # about σ/2, in steps of 100 km/s
    vmax = width * np.ceil(4 * sig / width)
    bins = np.arange(-vmax, vmax + width / 2, width)
    ax2.hist(vel[has & ~kept], bins=bins, color=GREY, edgecolor="white", lw=1,
             label=f"clipped ({np.sum(has & ~kept)})")
    ax2.hist(vel[kept], bins=bins, color=BLUE, edgecolor="white", lw=1, label=f"kept ({kept.sum()})")
    vv = np.linspace(-vmax, vmax, 300)
    norm = kept.sum() * width / (np.sqrt(2 * np.pi) * sig)
    ax2.plot(vv, norm * np.exp(-0.5 * (vv / sig) ** 2), color=ORANGE, lw=1.5,
             label=f"VDISP {sig:.0f} km/s")
    out = has & (np.abs(vel) > vmax)
    if out.any():
        ax2.text(0.98, 0.97, "not shown: " + ", ".join(f"{v:+,.0f}" for v in vel[out]) + " km/s",
                 transform=ax2.transAxes, ha="right", va="top", fontsize=8)
    ax2.yaxis.get_major_locator().set_params(integer=True)
    ax2.set(xlabel="rest-frame velocity [km/s]", ylabel="members",
            title=f"{has.sum()} members with ZSPEC, SPEC_Z {cl['SPEC_Z']:.4f}")
    ax2.legend(loc="upper left")
else:
    ax2.text(0.5, 0.5, "fewer than 3 spectroscopic members", ha="center", transform=ax2.transAxes)
plt.show()
'''))

    c.append(md("""
    ## Most probable members

    The ten members with the highest PMEM.
    R is the distance from the input position in h⁻¹Mpc; ZSPEC is −1 without a spectroscopic
    redshift.
    """))

    c.append(code('''
top = np.argsort(-mem["PMEM"])[:10]
members = Table({k: mem[k][top] for k in ("REFMAG", "ZRED", "ZSPEC", "R", "PMEM")})
for col, fmt in (("REFMAG", ".2f"), ("ZRED", ".3f"), ("ZSPEC", ".4f"), ("R", ".3f"), ("PMEM", ".3f")):
    members[col].format = fmt
members.pprint(max_width=-1)
'''))

    c.append(md("""
    ## Comparison with the production catalogue

    The DR11 south production run found clusters blind over the whole footprint with the same
    calibration (merged catalogues on the data system, `PRODUCTS`).
    The cell lists the production clusters centred within 3′ of the input position.
    Scan mode, which starts from the position, and blind mode, which starts from its own seeds,
    should find the same system.
    """))

    c.append(code('''
from rema.io.tables import read_catalog

target = SkyCoord(RA, DEC, unit="deg")
found = False
for run in RUNS:
    f = run / "clusters_dr11.fits"
    if not f.exists():
        print(f"{run.name}: not available yet")
        continue
    pc, _, _ = read_catalog(f, members=False)
    sep = SkyCoord(pc["RA"], pc["DEC"], unit="deg").separation(target).arcmin
    near = np.flatnonzero(sep < 3)
    if near.size == 0:
        continue
    found = True
    near = near[np.argsort(sep[near])]
    tab = Table({"PART": [run.name] * near.size, "SEP_ARCMIN": sep[near],
                 **{k: np.asarray(pc[k])[near] for k in ("LAMBDA", "Z_LAMBDA", "SPEC_Z_BOOT", "N_MEMBERS")}})
    for col, fmt in (("SEP_ARCMIN", ".2f"), ("LAMBDA", ".1f"), ("Z_LAMBDA", ".4f"), ("SPEC_Z_BOOT", ".4f")):
        tab[col].format = fmt
    tab.pprint(max_width=-1)
print(f"scan mode: LAMBDA_OPT {cl['LAMBDA_OPT']:.1f}, Z_LAMBDA_OPT {cl['Z_LAMBDA_OPT']:.4f}" if found
      else "no production cluster within 3′")
'''))

    c.append(md("""
    ## Runtimes
    """))

    c.append(code('''
for step, sec in T.items():
    print(f"{step:10s} {sec:6.1f} s")
print(f"{'total':10s} {sum(T.values()):6.1f} s on {jax.devices()[0].device_kind}")
'''))

    c.append(md("""
    ## The same run from the command line

    The positions file is a FITS table with columns RA, DEC and an identifier:
    """))

    c.append(code('''
positions = Table({"RA": [RA], "DEC": [DEC], "NAME": [NAME]})
positions.write(WORK / "positions.fits", overwrite=True)
print(positions)
'''))

    c.append(md("""
    ```bash
    rema ingest $REMA_DATA/sweep/11.0/sweep-000m010-005m005.fits --box 2.221 4.246 -9.955 -7.954 \\
         --out galaxies.fits
    rema maps $REMA_DATA/randoms/randoms-south-1-0.fits --box 2.221 4.246 -9.955 -7.954 --out footprint.fits
    rema scan --galaxies galaxies.fits --calib CALIB --footprint footprint.fits \\
         --positions positions.fits --id-col NAME --specpost --out scan.fits
    ```

    MEM_MATCH_ID is then the NAME column.
    `rema scan` uses the calibration's configuration unless `--config` is given.
    As for blind mode, pass `--config` to `rema ingest` and `rema maps` when the calibration was
    made with a non-default configuration, and set `JAX_PLATFORMS=cuda` to run on a GPU.

    For a table of positions anywhere in DR11 south, `rema scan-positions targets.fits --out
    targets_rema.fits` ingests the sweeps and builds the footprints it needs, runs the scan and the
    spectroscopic post-processing, and joins the result to the table
    ([Public catalogues](../public_catalogues_scan.rst)).
    """))
    return c



# --------------------------------------------------------------------------- redMaPPer figures notebook
FIGURES = REPO / "docs" / "figures" / "redmapper_dr11"
FIGURE_SCRIPTS = ("common", "prepare", "fig_redsequence", "fig_redshifts", "fig_richness", "fig_abundance",
                  "fig_centering", "fig_external", "fig_members")


def script_cells(path: Path):
    """Cells of a percent-format script: ``# %%`` code, ``# %% [markdown]`` markdown (the leading
    ``# `` removed); ``# %% [script-only]`` cells and the text before the first marker are left out."""
    cells, kind, lines = [], None, []

    def flush():
        text = "\n".join(lines).strip("\n")
        if kind == "code" and text.strip():
            cells.append(new_code_cell(text))
        elif kind == "markdown" and text.strip():
            cells.append(new_markdown_cell("\n".join(ln[2:] if ln.startswith("# ") else ln.lstrip("#")
                                                     for ln in text.splitlines())))

    for line in path.read_text().splitlines():
        if line.startswith("# %%"):
            flush()
            tag = line[4:].strip()
            kind = {"": "code", "[markdown]": "markdown"}.get(tag, "skip")
            lines = []
        else:
            lines.append(line)
    flush()
    return cells


def redmapper_cells():
    cells = []
    for name in FIGURE_SCRIPTS:
        cells += script_cells(FIGURES / f"{name}.py")
    cells.insert(1, md(f"""
        `docs/notebooks/build_notebooks.py redmapper` assembles this notebook from the scripts in
        `docs/figures/redmapper_dr11` ({", ".join(f"`{n}.py`" for n in FIGURE_SCRIPTS)}), which also
        write the figures of the documentation page.
        Run as scripts, they save PNG files; here the figures are shown inline.
        """))
    return cells


# --------------------------------------------------------------------------- shared by calibrate, grid_lambda, cluster_randoms
STRIP_INPUTS = '''
import hashlib
import subprocess

from rema.sky.maps import Footprint, build_footprint
from rema.sky.regions import sweep_union

GALDIR = REMA_WORK / "galaxies"     # one galaxy table per sweep, shared with the blind and pipeline notebooks
SKY = sweep_union(SWEEPS)           # a Box when the sweeps tile a rectangle, else a BoxUnion
BOUND = SKY.bounding()
# The footprint of SKY, shared by the notebooks that run on the same sweeps.
FOOTPRINT = REMA_WORK / "footprints" / (hashlib.sha1(" ".join(sorted(SWEEPS)).encode()).hexdigest()[:12] + ".fits")
BOX_ARGS = [str(a) for b in SKY.boxes for a in ("--box", b.ra_min, b.ra_max, b.dec_min, b.dec_max)]


def sky_footprint(cfg):
    """The footprint of SKY: read from FOOTPRINT when it exists, else built from RANDOMS and written there."""
    if FOOTPRINT.exists():
        return Footprint.read(FOOTPRINT)
    rnd, density = read_all_randoms(cfg, BOUND)
    fp = build_footprint(rnd, cfg, box=SKY, density=density)
    FOOTPRINT.parent.mkdir(parents=True, exist_ok=True)
    fp.write(FOOTPRINT)
    return fp


PROGRESS = re.compile(r"seeds \\(K=|round \\d+,|richness: \\d+/")


def run_rema(*args):
    """Run the command ``rema ARGS`` with this kernel's Python; print its log, without the progress lines."""
    args = [str(a) for a in args]
    print("$ rema " + " ".join(Path(a).name if "/" in a else a for a in args))
    r = subprocess.run([sys.executable, "-m", "rema.cli", *args], capture_output=True, text=True)
    for line in (r.stdout + r.stderr).splitlines():
        if (" INFO " in line or " WARNING " in line) and not PROGRESS.search(line):
            print("  " + line.split(" rema", 1)[-1].split(" ", 2)[-1])
    if r.returncode:
        print(r.stderr[-3000:])
        raise RuntimeError(f"rema {args[0]} failed")
'''


# --------------------------------------------------------------------------- calibrate notebook
def calibrate_cells():
    c = []
    c.append(md("""
    # Red-sequence calibration on a set of DR11 sweeps

    `rema calibrate` fits the red-sequence model of the cluster finder on the spectroscopic galaxies
    of an area: the mean colours, slopes, scatters and correlations at the redshift nodes, the zred
    and z_λ corrections, the χ² and zred backgrounds and the wcen centring model.
    It runs here on the sweeps of the blind notebook (by default the 75 deg² strip RA 0–5°,
    Dec −15° to 0°) with the configuration of the production calibration, and its model is compared
    with the production calibration, which was fitted on RA 160–180° and 190–210°, Dec −10° to 10°.
    The last section shows `calib.sigma_max`, a cap on the red-sequence scatter.

    The steps are:

    - the galaxy tables and the footprint, as in the blind notebook;
    - the calibration, with its diagnostic plots;
    - the model against the starting template and the production calibration;
    - the cap on the scatter in the initial model.
    """))

    c.append(md("""
    ## Setup and parameters

    `SWEEPS` lists the sweep files, by name.
    The notebook reads `REMA_DATA` (shared, read only) and writes to `REMA_WORK` (yours), as the
    other notebooks; the galaxy tables in `GALDIR` and the footprint in `FOOTPRINT` are shared with
    the notebooks that run on the same sweeps.
    """))

    c.append(code(SETUP_COMMON + SWEEPS_DEFAULT + STRIP_INPUTS + '''
import jax.numpy as jnp
from IPython.display import Image, display

import rema
from rema.calib.init import initial_model
from rema.calibration import Calibration
from rema.io.legacy import ingest_sweeps, read_galaxies
from rema.model.profiles import MStar
from rema.model.redsequence import RSModel

WORK = REMA_WORK / "calibrate"
WORK.mkdir(parents=True, exist_ok=True)

print(f"rema {rema.__version__}, jax {jax.__version__}, devices: {jax.devices()}")
print(f"{len(SWEEPS)} sweeps, {SKY.area_deg2():.1f} deg², sky: {SKY}")
print(f"data: {REMA_DATA}; work: {REMA_WORK}")
'''))

    c.append(code(STYLE))

    c.append(md("""
    ## Configuration, galaxies and footprint

    The configuration is that of the production calibration (`CALIB`), written out as YAML for the
    command line.
    `rema calibrate` has no calibration to read it from, so it takes it with `--config`
    (see the [reference](../reference.rst)).
    """))

    c.append(code('''
prod = Calibration.read(CALIB)
cfg = prod.config
cfg.to_yaml(WORK / "config.yaml")

t0 = time.perf_counter()
ingest_sweeps([REMA_DATA / "sweep" / "11.0" / s for s in SWEEPS], GALDIR, cfg)
gal = read_galaxies(GALDIR, SKY, cfg)
fp = sky_footprint(cfg)
T["inputs"] = time.perf_counter() - t0
spec = gal["ZSPEC"] > 0
print(f"{gal['ID'].size:,} galaxies, {spec.sum():,} with ZSPEC > 0; unmasked area "
      f"{fp.area_deg2():.2f} deg²; in {T['inputs']:.0f} s")
print(f"model.zrange {cfg.model.zrange}, model.template {cfg.model.template!r}, "
      f"calib.niter {cfg.calib.niter}, calib.sigma_max {cfg.calib.sigma_max}")
'''))

    c.append(md("""
    ## The calibration

    `rema calibrate` is an expectation–maximisation loop:

    1. **Initial model:** the template colours are refined on the spectroscopic galaxies by
       iterative clipping in redshift bins, which keeps the red ones.
    2. **E-step:** every spectroscopic galaxy redder than the model seeds a cluster at its redshift,
       and the clusters are found and percolated as in blind mode; their members carry the weights
       p_mem.
    3. **M-step:** one L-BFGS fit of all the red-sequence nodes on the weighted members, with a
       smoothness prior.

    After `calib.niter` iterations, the zred and z_λ corrections are fitted on the spectroscopic
    redshifts, then the χ² and zred backgrounds and the wcen model.
    On a laptop CPU it takes about 15 minutes for three sweeps.
    """))

    c.append(code('''
CAL = WORK / "calib.fits"
t0 = time.perf_counter()
run_rema("calibrate", "--config", WORK / "config.yaml", "--galaxies", GALDIR, *BOX_ARGS,
     "--footprint", FOOTPRINT, "--plots", WORK / "plots", "--out", CAL)
T["calibrate"] = time.perf_counter() - t0

cal = Calibration.read(CAL)
for name, cc in (("this area", cal), ("production", prod)):
    m = cc.meta
    print(f"{name:>10}: NCLUSTER {m['NCLUSTER']}, NSPECGAL {m['NSPECGAL']}, ZLNMAD {m['ZLNMAD']:.4f}, "
          f"NWCEN {m['NWCEN']}")
print(f"in {T['calibrate'] / 60:.1f} min")
'''))

    c.append(md("""
    ## Diagnostic plots

    `--plots` writes two figures.
    `redsequence.png` shows the colours of the members with p_mem > 0.3, at the pivot magnitude,
    against their cluster's redshift, with the model mean and its scatter.
    `zlambda.png` shows z_λ of the calibration clusters against the spectroscopic redshift of their
    seed, before the z_λ correction.
    """))

    c.append(code('''
for name in ("redsequence.png", "zlambda.png"):
    display(Image(filename=str(WORK / "plots" / name), width=800))
'''))

    c.append(md("""
    ## The model against the template and the production calibration

    The mean colour and the intrinsic scatter of each colour, against redshift, for the starting
    template (BC03), the calibration of this area and the production calibration.
    The two calibrations come from different areas of the sky with the same configuration.
    """))

    c.append(code('''
zr = cfg.model.zrange
rs0 = RSModel.from_template(bands=cfg.survey.bands, ref_band=cfg.survey.ref_band,
                            template=cfg.model.template, zrange=(zr[0], zr[1] + 0.05),
                            mstar=cfg.model.mstar)
z = np.linspace(zr[0], zr[1], 171)
models = {"template": (rs0, GREY, ":"), "this area": (cal.rs, BLUE, "-"), "production": (prod.rs, ORANGE, "--")}
curves = {}
for name, (rs, _, _) in models.items():
    a = rs.at(jnp.asarray(z))
    curves[name] = (np.asarray(a.mean), np.sqrt(np.diagonal(np.asarray(a.cint), axis1=-2, axis2=-1)))

colours = [f"{a}-{b}" for a, b in zip(cfg.survey.bands[:-1], cfg.survey.bands[1:])]
fig, axes = plt.subplots(2, len(colours), figsize=(11, 5.5), sharex=True, constrained_layout=True)
for j, col in enumerate(colours):
    for name, (_, colour, ls) in models.items():
        mean, sig = curves[name]
        axes[0, j].plot(z, mean[:, j], color=colour, ls=ls, label=name)
        axes[1, j].plot(z, sig[:, j], color=colour, ls=ls)
    axes[0, j].set_title(col)
    axes[1, j].set_xlabel("z")
axes[0, 0].set_ylabel("mean colour [mag]")
axes[1, 0].set_ylabel("intrinsic scatter [mag]")
axes[0, 0].legend()
plt.show()

d = curves["this area"][0] - curves["production"][0]
for lo, hi in ((0.05, 0.35), (0.35, 0.6), (0.6, zr[1])):
    s = (z >= lo) & (z <= hi)
    print(f"z {lo:.2f}-{hi:.2f}: largest |Δ mean| this area - production: "
          + ", ".join(f"{col} {np.abs(d[s, j]).max():.3f}" for j, col in enumerate(colours)))
'''))

    c.append(md("""
    ## A cap on the scatter: `calib.sigma_max`

    Where few spectroscopic red galaxies are available (at high redshift, or in a band that sees
    the 4000 Å break only weakly), the clipping of the initial model can widen the red sequence and
    let blue galaxies in.
    `calib.sigma_max` bounds the scatter, one value per colour or one for all, in the initial model
    and in the fits of the M-step.
    The cell below builds the initial model on the spectroscopic galaxies of this area with and
    without a cap of 0.05 mag; a full calibration with the cap is
    `rema calibrate ... --set calib.sigma_max=0.05`.
    `calib.template_prior` (a width in mag) adds a Gaussian prior that pulls the mean colours
    towards the template above `calib.template_prior_zmin`, for the same situation.
    """))

    c.append(code('''
SIGMA_MAX = 0.05
bidx = [list(cfg.survey.bands).index(b) for b in rs0.bands]
args = (gal["FLUX"][spec][:, bidx], gal["FLUX_IVAR"][spec][:, bidx], gal["REFMAG"][spec], gal["ZSPEC"][spec],
        rs0, MStar(cfg.model.mstar))
init = {cap: initial_model(*args, zrange=zr, sigma_max=cap) for cap in (None, SIGMA_MAX)}

fig, axes = plt.subplots(1, len(colours), figsize=(11, 3), sharey=True, constrained_layout=True)
for j, col in enumerate(colours):
    for cap, colour in ((None, BLUE), (SIGMA_MAX, ORANGE)):
        rs, keep = init[cap]
        a = rs.at(jnp.asarray(z))
        sig = np.sqrt(np.diagonal(np.asarray(a.cint), axis1=-2, axis2=-1))[:, j]
        axes[j].plot(z, sig, color=colour, label=f"sigma_max {cap} ({keep.sum():,} galaxies)")
    axes[j].set(title=col, xlabel="z")
axes[0].set_ylabel("initial scatter [mag]")
axes[0].legend(fontsize=8)
plt.show()
for cap in (None, SIGMA_MAX):
    rs, keep = init[cap]
    s = np.exp(np.asarray(rs.log_sigma))
    print(f"sigma_max {cap}: {keep.sum():,} galaxies retained; scatter at the nodes from {s.min():.3f} "
          f"to {s.max():.3f} mag")
'''))

    c.append(code('''
print("wall-clock times: " + ", ".join(f"{k} {v:.0f} s" for k, v in T.items()))
'''))
    return c


# --------------------------------------------------------------------------- grid-lambda notebook
def grid_lambda_cells():
    c = []
    c.append(md("""
    # Richness on a sky grid over a set of DR11 sweeps

    `rema grid-points` and `rema grid-lambda` measure the richness λ at fixed positions and fixed
    redshifts: the points of a nested HEALPix grid, λ(z) in the percolation aperture at the point
    itself, without centring and without a fit of the redshift.
    These are the values the finder records where there is no cluster, and they serve as
    scan-mode randoms ([Richness on a sky grid](../grid_lambda_scan.rst)).
    The notebook runs the levels 64, 128 and 256 of the grid on the sweeps of the blind notebook,
    with the production calibration, and compares the result with the DR11 south grid of the
    production run at the same points.
    """))

    c.append(md("""
    ## Setup and parameters

    `SWEEPS` lists the sweep files, by name, and `LEVELS` the levels of the grid: level N adds the
    points that level N/2 lacks, so the union of the levels 64 to N is one point per NSIDE-N pixel.
    """))

    c.append(code(SETUP_COMMON + SWEEPS_DEFAULT + STRIP_INPUTS + '''
import rema
from rema.calibration import Calibration
from rema.io.legacy import ingest_sweeps, read_galaxies
from rema.modes.common import Region
from rema.modes.grid_lambda import grid_points, grid_zsteps, run_grid
from rema.randoms.domain import RunDomain

WORK = REMA_WORK / "grid_lambda"
WORK.mkdir(parents=True, exist_ok=True)
LEVELS = (64, 128, 256)
GRID_DR11 = PRODUCTS / "rema_dr11_v0.2.0_grid_lambda"   # the production grid, for the comparison

print(f"rema {rema.__version__}, jax {jax.__version__}, devices: {jax.devices()}")
print(f"{len(SWEEPS)} sweeps, {SKY.area_deg2():.1f} deg², sky: {SKY}")
'''))

    c.append(code(STYLE))

    c.append(md("""
    ## Calibration, galaxies and footprint

    The calibration of the production run sets the configuration, as in the blind notebook.
    """))

    c.append(code('''
cal = Calibration.read(CALIB)
cfg = cal.config
t0 = time.perf_counter()
ingest_sweeps([REMA_DATA / "sweep" / "11.0" / s for s in SWEEPS], GALDIR, cfg)
gal = read_galaxies(GALDIR, SKY, cfg)
fp = sky_footprint(cfg)
reg = Region.build(gal, cal.rs, cfg, footprint=fp, zredcorr=cal.zredcorr, bkg=cal.bkg,
                   zlcorr=cal.zlcorr, zbkg=cal.zbkg, wcen_params=cal.wcen)
T["inputs"] = time.perf_counter() - t0
print(f"{gal['ID'].size:,} galaxies, unmasked area {fp.area_deg2():.2f} deg², in {T['inputs']:.0f} s")
'''))

    c.append(md("""
    ## The grid points

    The points are centres of NSIDE-4096 pixels (NESTED).
    `grid_points(N, domain)` returns those of level N inside a domain, here the boxes of the sweeps
    with the |b| > 15° cut of the production catalogue.
    `rema grid-points --nside N --domain domain.fits --out points_N.fits` writes the same table.
    """))

    c.append(code('''
dom = RunDomain(boxes=[[b.ra_min, b.ra_max, b.dec_min, b.dec_max] for b in SKY.boxes],
                parts=np.zeros(len(SKY.boxes)), regions=np.arange(len(SKY.boxes)), glat_min=15.0)
levels = [grid_points(n, dom) for n in LEVELS]
pts = {k: np.concatenate([p[k] for p in levels]) for k in levels[0]}
for n, p in zip(LEVELS, levels):
    print(f"level {n:4d}: {p['PIX'].size:6,} points")
print(f"{pts['PIX'].size:,} points, one per {SKY.area_deg2() / pts['PIX'].size * 3600:.0f} arcmin²")

fig, ax = plt.subplots(figsize=(5, 6))
for n, p, colour in zip(LEVELS, levels, (ORANGE, AQUA, BLUE)):
    ax.scatter(p["RA"], p["DEC"], s=3 if n == LEVELS[-1] else 10, color=colour, label=f"level {n}")
outline(ax, SKY, color=GREY, lw=1)
ax.invert_xaxis()
ax.set(xlabel="RA [deg]", ylabel="Dec [deg]", aspect="equal")
ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
plt.show()
'''))

    c.append(md("""
    ## λ(z) at the points

    `run_grid` solves λ at every point and every redshift of `grid_zsteps(cfg)` (0.05 to 0.89 in
    steps of 0.02), in the percolation aperture r_λ = r0 (λ/100)^β, r0 = 1 h⁻¹Mpc, β = 0.2.
    It returns one row per point with the arrays `LAMBDA_STEPS`, `LAMBDA_E_STEPS`, `R_LAMBDA_STEPS`,
    `SCALEVAL_STEPS`, `MASKFRAC_STEPS` and `LNLAMLIKE_STEPS` (−1 where λ < 1).
    `rema grid-lambda` runs the same on the points of a file, region by region.
    """))

    c.append(code('''
zsteps = grid_zsteps(cfg)
t0 = time.perf_counter()
grid, _ = run_grid(reg, pts["RA"], pts["DEC"], ids=pts["PIX"], zsteps=zsteps)
T["grid"] = time.perf_counter() - t0
lam = np.asarray(grid["LAMBDA_STEPS"])
maskfrac = np.asarray(grid["MASKFRAC_STEPS"])
print(f"{lam.shape[0]:,} points x {lam.shape[1]} redshifts in {T['grid']:.0f} s "
      f"({T['grid'] / lam.shape[0] * 1e3:.0f} ms per point)")
print(f"λ > 0 at {np.mean(lam > 0):.3f} of the steps; λ > 10 at {np.mean(lam > 10):.4f}")
'''))

    c.append(md("""
    Two figures: λ of the points at two redshifts, and against redshift, the fraction of points with
    λ above 5 and 10 and the mean λ of the points where it is measured.
    Points with MASKFRAC ≥ 0.2 (the catalogue cut) are left out.
    """))

    c.append(code('''
good = maskfrac < 0.2
fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), constrained_layout=True)
for ax, zk in zip(axes[:2], (0.31, 0.51)):
    k = int(np.argmin(np.abs(zsteps - zk)))
    v = np.where(good[:, k] & (lam[:, k] > 0), lam[:, k], np.nan)
    sc = ax.scatter(grid["RA"], grid["DEC"], c=v, s=4, cmap=RAMP, vmin=0, vmax=15)
    outline(ax, SKY, color=GREY, lw=1)
    ax.invert_xaxis()
    ax.set(xlabel="RA [deg]", ylabel="Dec [deg]", title=f"grid λ at z = {zsteps[k]:.2f}", aspect="equal")
    ax.grid(False)
    fig.colorbar(sc, ax=ax, shrink=0.8, label="λ")
ax = axes[2]
for cut, colour in ((5, BLUE), (10, ORANGE)):
    ax.plot(zsteps, np.mean((lam > cut) & good, axis=0) / np.mean(good, axis=0), color=colour,
            label=f"fraction with λ > {cut}")
ax.set(xlabel="z", ylabel="fraction of points", yscale="log")
ax2 = ax.twinx()
with np.errstate(invalid="ignore"):
    ax2.plot(zsteps, np.nanmean(np.where(good & (lam > 0), lam, np.nan), axis=0), color=AQUA, label="mean λ (λ > 0)")
ax2.set_ylabel("mean λ")
ax2.grid(False)
fig.legend(loc="upper right", bbox_to_anchor=(0.98, 0.98), fontsize=8)
plt.show()
'''))

    c.append(md("""
    ## Comparison with the DR11 south grid

    The production grid holds the same points: the levels 64 and 128 in `grid_l64_128.fits` and
    256 in `grid_l256.fits`.
    It was measured region by region at CC-IN2P3, with a footprint made from the four randoms files
    there.
    With fewer randoms files, FRACGOOD and the depths per pixel are noisier, so SCALEVAL, the depth
    and mask correction, differs by a few per cent, and λ, solved with it, follows.
    The cell compares λ, SCALEVAL and λ/SCALEVAL, then λ where the two SCALEVAL agree.
    """))

    c.append(code('''
from astropy.io import fits

files = [GRID_DR11 / "grid_l64_128.fits", GRID_DR11 / "grid_l256.fits"]
if not all(f.exists() for f in files):
    print(f"the production grid is not in {GRID_DR11}: comparison skipped")
else:
    ref = {"PIX": [], "LAMBDA_STEPS": [], "SCALEVAL_STEPS": []}
    for f in files:
        with fits.open(f, memmap=True) as h:
            d = h["GRID"].data
            m = np.isin(d["PIX"], pts["PIX"])
            for k in ref:
                ref[k].append(np.asarray(d[k][m]))
            zref = np.asarray(h["ZSTEPS"].data.field(0))
    ref = {k: np.concatenate(v) for k, v in ref.items()}
    assert np.allclose(zref, zsteps), "different redshift grids"
    order = np.argsort(ref["PIX"])
    j = order[np.searchsorted(ref["PIX"][order], np.asarray(grid["MEM_MATCH_ID"]))]
    assert np.array_equal(ref["PIX"][j], np.asarray(grid["MEM_MATCH_ID"]))
    lam_ref, sv_ref = ref["LAMBDA_STEPS"][j], ref["SCALEVAL_STEPS"][j]
    sv = np.asarray(grid["SCALEVAL_STEPS"])
    both = good & (lam > 0) & (lam_ref > 0)
    print(f"{both.sum():,} point-redshift pairs measured in both; relative difference of")
    for name, a, b in (("λ", lam, lam_ref), ("SCALEVAL", sv, sv_ref), ("λ/SCALEVAL", lam / sv, lam_ref / sv_ref)):
        rel = (a[both] - b[both]) / b[both]
        print(f"  {name:>10}: median {np.median(rel):+.1e}, within 1%: {np.mean(np.abs(rel) < 0.01):.3f}, "
              f"within 10%: {np.mean(np.abs(rel) < 0.1):.3f}")
    rel = (lam[both] - lam_ref[both]) / lam_ref[both]
    rel_sv = (sv[both] - sv_ref[both]) / sv_ref[both]
    same = np.abs(rel_sv) < 0.002
    print(f"correlation of the relative differences of λ and SCALEVAL: {np.corrcoef(rel, rel_sv)[0, 1]:.2f}")
    print(f"where SCALEVAL agrees within 0.2% ({same.sum():,} pairs), λ agrees within 1% for "
          f"{np.mean(np.abs(rel[same]) < 0.01):.3f} of them")
    only = good & ((lam > 0) != (lam_ref > 0))
    print(f"λ measured in one grid only at {only.sum():,} of {good.sum():,} pairs")

    fig, ax = plt.subplots(figsize=(4.5, 4.2), constrained_layout=True)
    ax.scatter(lam_ref[both], lam[both], s=2, color=BLUE, alpha=0.3)
    hi = np.percentile(lam_ref[both], 99.9)
    ax.plot([0, hi], [0, hi], color=GREY, lw=1)
    ax.set(xlabel="λ, DR11 south grid", ylabel="λ, this notebook", xlim=(0, hi), ylim=(0, hi))
    plt.show()
'''))

    c.append(code('''
print("wall-clock times: " + ", ".join(f"{k} {v:.0f} s" for k, v in T.items()))
'''))
    return c


# --------------------------------------------------------------------------- cluster-randoms notebook
def cluster_randoms_cells():
    c = []
    c.append(md("""
    # Random catalogue of a volume-limited cluster sample

    `rema cluster-randoms` turns a cluster catalogue into volume-limited samples and their random
    catalogues ([Cluster randoms](../cluster_randoms.rst)).
    Every cluster of a sample is copied to random points where the catalogue is volume limited at
    its redshift; the completeness of the membership solve gives each copy the SCALEVAL and
    MASKFRAC the finder would have recorded there, and the copies that the catalogue cuts would
    have rejected lose their weight.
    The notebook runs the six steps on the clusters of the production catalogue inside the sweeps
    of the blind notebook, and compares the sample with its randoms.
    """))

    c.append(md("""
    ## Setup and parameters

    `SWEEPS` sets the area.
    `SAMPLE` is the sample file of `rema cluster-randoms`: bins in z_λ and λ, cuts, the external
    selection (none here) and the number of copies per cluster.
    """))

    c.append(code(SETUP_COMMON + SWEEPS_DEFAULT + STRIP_INPUTS + '''
import json

import yaml
from astropy.io import fits

import rema
from rema.config import RemaConfig
from rema.io.tables import read_table
from rema.randoms.domain import RunDomain

WORK = REMA_WORK / "cluster_randoms"
WORK.mkdir(parents=True, exist_ok=True)
CATALOG = PRODUCTS / "rema_dr11_v0.2.0" / "clusters_dr11.fits"   # the combined DR11 south catalogue

SAMPLE = {"name": "lambda_vlim", "z_edges": [0.10, 0.30, 0.50, 0.70], "obs_edges": [10, 20, 40, 1000],
          "detection_from_bin": False, "cuts": [], "selection": None, "n_samp": 100}
(WORK / "sample.yaml").write_text(yaml.safe_dump(SAMPLE, sort_keys=False))

print(f"rema {rema.__version__}, jax {jax.__version__}, devices: {jax.devices()}")
print(f"{len(SWEEPS)} sweeps, {SKY.area_deg2():.1f} deg², sky: {SKY}")
'''))

    c.append(code(STYLE))

    c.append(md("""
    ## The clusters of the area, the domain and the footprint

    The clusters of the production catalogue inside the area are written to a catalogue of their
    own, with the `CONFIG` HDU that the commands read their configuration from.
    The domain is the area covered by the runs: for merged runs, `rema cluster-randoms domain`
    takes the own boxes of their finished regions; here it is the boxes of the sweeps, with the
    |b| > 15° cut of the catalogue.
    """))

    c.append(code('''
t0 = time.perf_counter()
CLUSTERS = WORK / "clusters.fits"
with fits.open(CATALOG, memmap=True) as h:
    d = h["CLUSTERS"].data
    inside = SKY.contains(np.asarray(d["RA"]), np.asarray(d["DEC"]))
    fits.HDUList([fits.PrimaryHDU(header=h[0].header),
                  fits.BinTableHDU(d[inside], header=h["CLUSTERS"].header, name="CLUSTERS"),
                  h["CONFIG"].copy()]).writeto(CLUSTERS, overwrite=True)
    cfg = RemaConfig.from_dict(yaml.safe_load(h["CONFIG"].data["YAML"][0]))
cat = read_table(CLUSTERS, columns=["RA", "DEC", "LAMBDA", "Z_LAMBDA"], hdu="CLUSTERS")
print(f"{inside.sum():,} clusters in the area, {np.sum(cat['LAMBDA'] >= 10):,} with λ ≥ 10")

DOMAIN = WORK / "domain.fits"
RunDomain(boxes=[[b.ra_min, b.ra_max, b.dec_min, b.dec_max] for b in SKY.boxes],
          parts=np.zeros(len(SKY.boxes)), regions=np.arange(len(SKY.boxes)), glat_min=15.0).write(DOMAIN)
fp = sky_footprint(cfg)
T["inputs"] = time.perf_counter() - t0
print(f"footprint: unmasked area {fp.area_deg2():.2f} deg²; in {T['inputs']:.0f} s")
'''))

    c.append(md("""
    ## The z_vlim map

    `vlim-map` gives every pixel of the footprint the redshift z_vlim up to which a galaxy of
    0.2 L* reaches the 5σ depth in the reference band, so that every member counted in λ is
    detectable below it.
    With the randoms, the area of a pixel is the number of good random points of the domain in it
    over their density.
    """))

    c.append(code('''
t0 = time.perf_counter()
ZVLIM = WORK / "zvlim.fits"
run_rema("cluster-randoms", "vlim-map", "--footprint", FOOTPRINT, "--domain", DOMAIN, "--catalog", CLUSTERS,
     "--out", ZVLIM, *RANDOMS)
T["vlim-map"] = time.perf_counter() - t0
'''))

    c.append(md("""
    ## Copies, their placement and the sample

    - `copies` selects the clusters of the sample (in the domain, below z_vlim at their own
      position, in the bins) and copies each `n_samp` times to random points with z_vlim above its
      redshift.
    - `place` lays each copy's aperture r_λ on the footprint and records SCALEVAL, MASKFRAC and r_λ.
    - `sample` gives the weights: a copy passes when MASKFRAC < 0.2 and λ/SCALEVAL ≥ 3, and the
      weights of a cluster's passing copies add up to `n_samp`.
    """))

    c.append(code('''
COPIES, SAMPLE_FITS = WORK / "copies.fits", WORK / "lambda_vlim.fits"
t0 = time.perf_counter()
run_rema("cluster-randoms", "copies", "--clusters", CLUSTERS, "--spec", WORK / "sample.yaml", "--zvlim", ZVLIM,
     "--domain", DOMAIN, "--out", COPIES, *RANDOMS)
T["copies"] = time.perf_counter() - t0
t0 = time.perf_counter()
run_rema("cluster-randoms", "place", "--copies", COPIES, "--footprint", FOOTPRINT)
T["place"] = time.perf_counter() - t0
t0 = time.perf_counter()
run_rema("cluster-randoms", "sample", "--clusters", CLUSTERS, "--spec", WORK / "sample.yaml", "--zvlim", ZVLIM,
     "--domain", DOMAIN, "--copies", COPIES, "--out", SAMPLE_FITS)
T["sample"] = time.perf_counter() - t0
'''))

    c.append(md("""
    The sample file holds the clusters (`CLUSTERS`), the weighted random points (`RANDOMS`), the
    per-cluster diagnostics (`SOURCES`), the sample definition and the configuration.
    The weighted randoms have the redshift and richness distribution of the clusters by
    construction; their positions follow the mask and the volume limit.
    """))

    c.append(code('''
data = read_table(SAMPLE_FITS, hdu="CLUSTERS")
rand = read_table(SAMPLE_FITS, hdu="RANDOMS")
print(f"{data['RA'].size:,} clusters, {rand['RA'].size:,} random points, sum of weights "
      f"{rand['WEIGHT'].sum():,.0f} = {rand['WEIGHT'].sum() / data['RA'].size:.1f} per cluster")

fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), constrained_layout=True)
ax = axes[0]
sub = np.random.default_rng(1).choice(rand["RA"].size, min(20000, rand["RA"].size), replace=False)
ax.scatter(rand["RA"][sub], rand["DEC"][sub], s=0.3, color=GREY, label="randoms")
ax.scatter(data["RA"], data["DEC"], s=6, color=ORANGE, label="clusters")
outline(ax, SKY, color=BLUE, lw=1)
ax.invert_xaxis()
ax.set(xlabel="RA [deg]", ylabel="Dec [deg]", aspect="equal")
ax.legend(loc="lower left", markerscale=4, fontsize=8)
for ax, col, bins, label in ((axes[1], "Z", np.linspace(0.1, 0.7, 25), "z_λ"),
                             (axes[2], "LAMBDA", np.geomspace(10, 200, 20), "λ")):
    xd = data["Z_LAMBDA"] if col == "Z" else data["LAMBDA"]
    ax.hist(xd, bins, color=ORANGE, histtype="step", lw=1.5, label="clusters")
    ax.hist(rand[col], bins, weights=rand["WEIGHT"] / SAMPLE["n_samp"], color=BLUE, histtype="step",
            ls="--", label="randoms / n_samp")
    ax.set(xlabel=label, ylabel="number")
    if col == "LAMBDA":
        ax.set(xscale="log", yscale="log")
axes[1].legend(fontsize=8)
plt.show()
'''))

    c.append(md("""
    ## Data against randoms

    `qa` bins the clusters and the weighted randoms in quantities that could modulate the density
    (z_vlim, the depths, the unmasked fraction, |b|), averaged over NSIDE-64 pixels, and gives the
    ratio of their normalised densities with its χ² against 1.
    The randoms follow the unmasked fraction.
    Against the depths and z_vlim the ratio falls from the shallow to the deep sky, as over the whole
    catalogue ([Cluster randoms](../cluster_randoms.rst), *Data against randoms on DR11*): the trend
    comes from the catalogue at fixed λ, not from the randoms, and clustering measurements need
    weights against the depth.
    On a strip, |b| changes with the depth, so it shows a trend too.
    """))

    c.append(code('''
QA = WORK / "lambda_vlim_qa.json"
t0 = time.perf_counter()
run_rema("cluster-randoms", "qa", "--sample", SAMPLE_FITS, "--zvlim", ZVLIM, "--domain", DOMAIN,
     "--nbins", 4, "--out", QA)
T["qa"] = time.perf_counter() - t0
qa = json.loads(QA.read_text())

names = [n for n in qa if np.isfinite(qa[n]["all"]["CHI2"])]
fig, axes = plt.subplots(1, len(names), figsize=(3 * len(names), 3), sharey=True, constrained_layout=True)
for ax, n in zip(np.atleast_1d(axes), names):
    a = qa[n]["all"]
    ax.errorbar(a["CENTRE"], a["RATIO"], a["ERR"], color=BLUE, marker="o", ms=4, lw=1)
    ax.axhline(1, color=GREY, lw=1)
    ax.set(xlabel=n, title=f"χ² {a['CHI2']:.1f} / {a['NDOF']}")
np.atleast_1d(axes)[0].set_ylabel("data / randoms")
plt.show()
'''))

    c.append(code('''
print("wall-clock times: " + ", ".join(f"{k} {v:.0f} s" for k, v in T.items()))
'''))
    return c


# --------------------------------------------------------------------------- write, run, check
BUILDERS = {"blind": blind_cells, "pipeline": pipeline_cells, "scan": scan_cells, "redmapper": redmapper_cells,
            "calibrate": calibrate_cells, "grid_lambda": grid_lambda_cells, "cluster_randoms": cluster_randoms_cells}
FORBIDDEN = ("cla" + "ude", "/tmp/")


def check_source(nb):
    """Every code cell must compile, and no cell may contain a forbidden string."""
    for cell in nb.cells:
        if cell.cell_type == "code":
            compile(cell.source, "<cell>", "exec")
        for word in FORBIDDEN:
            assert word not in cell.source.lower(), word
    return nb


def check_executed(path: Path) -> list[str]:
    """Problems of an executed notebook: errors, gaps in the execution counts, forbidden strings."""
    nb = nbformat.read(path, as_version=4)
    problems = []
    counts = [c.execution_count for c in nb.cells if c.cell_type == "code"]
    if counts != list(range(1, len(counts) + 1)):
        problems.append(f"execution counts {counts}")
    for c in nb.cells:
        for o in c.get("outputs", []):
            if o.output_type == "error":
                problems.append(f"error {o.ename}: {o.evalue}")
    text = path.read_text().lower()
    problems += [f"contains {w!r}" for w in FORBIDDEN if w in text]
    return problems


def execute(path: Path, timeout: int = -1, kernel: str = "rema"):
    from nbclient import NotebookClient

    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=timeout, kernel_name=kernel, resources={"metadata": {"path": str(HERE)}}).execute()
    nb.metadata["kernelspec"] = {"name": "rema", "display_name": "rema", "language": "python"}
    nbformat.write(nb, path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("names", nargs="*", help=f"notebooks among {ORDER} (default all)")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--kernel", default="rema", help="Jupyter kernel that executes the notebooks (default rema)")
    args = p.parse_args(argv)
    unknown = set(args.names) - set(ORDER)
    if unknown:
        p.error(f"unknown notebooks {sorted(unknown)}")
    names = [n for n in ORDER if n in (args.names or ORDER)]
    if args.check:
        bad = 0
        for n in names:
            probs = check_executed(HERE / f"{n}_dr11.ipynb")
            print(f"{n}_dr11.ipynb: " + ("ok" if not probs else "; ".join(probs)))
            bad += bool(probs)
        return 1 if bad else 0
    for n in names:
        path = HERE / f"{n}_dr11.ipynb"
        nbformat.write(check_source(notebook(BUILDERS[n]())), path)
        print("wrote", path)
        if args.execute:
            t0 = time.time()
            execute(path, kernel=args.kernel)
            print(f"executed {path.name} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
