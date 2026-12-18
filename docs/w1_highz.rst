WISE W1 as a fifth band: clusters to z = 1.4
============================================

This page takes the DR11 south sweeps :cite:p:`Dey2019` with their forced photometry in the W1
band (3.4 μm) of WISE :cite:p:`Wright2010` and gives a red-sequence
model in g, r, i, z and W1 that reaches z = 1.4, with its test at known clusters.
The production catalogue uses g, r, i and z and a model that stops at z = 0.9 (:doc:`ccin2p3`).
Above that redshift the 4000 Å break moves through the z band, i − z stops rising near z = 1.15, and z − W1 keeps rising.
With W1, 77 % of the ACT DR6 clusters at 1.1 < z < 1.2 have λ ≥ 20, where the production scan
finds none, and the redshifts below z = 0.9 do not change.

The page covers the changes to the code, the W1 photometry of red galaxies, the calibrations, the
scan at known clusters, and the limits of the test.
Magnitudes are AB and dereddened, and the cosmology is flat ΛCDM with Ω_m = 0.3 and h = 0.7.

W1 as a survey band
-------------------

``survey.bands: [g, r, i, z, w1]`` makes W1 a band of the galaxy table, of the footprint and of the
colour likelihood.
The packaged template ``bc03_legacy_grizw1`` already holds z − W1 (:doc:`tables`).
Two things differ from a DECam band:

- **Depth and coverage:** the DR11 randoms have neither ``NOBS`` nor ``GALDEPTH`` in the WISE
  bands.
  The footprint takes ``PSFDEPTH_W1``, the inverse variance of the forced photometry of a point
  source, as the depth, and a positive finite ``PSFDEPTH_W1`` as coverage.
- **Extinction:** A/E(B−V) = 0.184 for W1, the coefficient of ``MW_TRANSMISSION_W1``.

The configuration of the study is ``scripts/w1/w1_dr11.yaml``, the production configuration with
three changes:

.. code-block:: yaml

   survey:
     bands: [g, r, i, z, w1]
     ref_band: z
     maskbits_reject: [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 17, 18]
     ebv_max: 0.2
     mag_max: 25.0
   model:
     zrange: [0.05, 1.4]
   scan:
     zrange: [0.05, 1.5]

``MASKBITS`` bit 8 (``WISEM1``, bright stars in W1) is rejected in addition to the production bits.
We fixed ``survey.mag_max`` so that the galaxy tables do not depend on the redshift range and the
variants below share them; the selection is then the z-band S/N ≥ 5.

W1 photometry of red galaxies
-----------------------------

We measured the W1 photometry on three sweeps (RA 0–5°, Dec −15–0°; 3 442 450 galaxies with a
z-band S/N ≥ 5) with ``scripts/w1/w1_diagnostics.py``.
The median 5σ depth of a point source in W1 is 21.73 mag.

.. figure:: figures/w1/snr.png
   :width: 100%

   Left: median W1 S/N of the z-selected galaxies against z magnitude; the dotted line is S/N = 5.
   Right: median ``FRACFLUX_W1``, the W1 flux of the neighbours in units of the galaxy's own flux;
   the dotted line is 1.

The median W1 S/N is 27 at z = 20–20.5 mag, 13 at 21–21.5 and 4.7 at 22–22.5; 96 %, 82 % and 46 %
of the galaxies have a W1 S/N ≥ 5 at z = 20, 21 and 22 mag.
The W1 flux of the neighbours equals the galaxy's own flux near z = 21.7 mag.

.. figure:: figures/w1/specz_colours.png
   :width: 100%

   Colours of the spectroscopic red galaxies against redshift (median and NMAD per bin of 0.1),
   with the template ``bc03_legacy_grizw1`` (line). Left: i − z. Right: z − W1.

Up to z = 0.9, z − W1 follows the template within 0.05 mag.
Above, it is bluer than the template: by 0.14, 0.25, 0.37 and 0.52 mag at z = 0.9–1.0, 1.0–1.1,
1.1–1.2 and 1.2–1.3, from 934, 380, 103 and 25 galaxies.
Its scatter is 0.12–0.15 mag below z = 1 and 0.20–0.24 mag above, against 0.03–0.09 mag for i − z.
The calibration therefore has to move the template, and it has few galaxies to do so above z = 1.1.

.. figure:: figures/w1/forecast.png
   :width: 100%

   zred of mock red-sequence galaxies drawn from the template at the measured depths, with
   (blue) and without (orange) W1. Top: NMAD of zred − z. Bottom: fraction with
   \|zred − z\| > 0.15. Left: galaxies between m* − 1 and m*. Right: between m* and m* + 1.

For galaxies between m* − 1 and m*, the NMAD of zred − z at z = 1.2, 1.3 and 1.4 is 0.055, 0.053
and 0.068 with W1, against 0.148, 0.166 and 0.101 without.
The fraction beyond 0.15 falls from 41 %, 38 % and 22 % to 9 %, 3 % and 3 %.
Below z = 0.9 the two band sets give the same zred.

Calibrations
------------

We calibrated on 639 deg² (RA 0–45°, Dec −10–5°), with 739 930 spectroscopic galaxies, and
scanned on that block and on a second one (RA 0–60°, Dec −65 to −40°).
Table 1 lists the variants.

.. list-table:: Table 1. Variants of the W1 calibration.
   :header-rows: 1
   :widths: 18 42 14 26

   * - Variant
     - Settings that differ from ``w1_dr11.yaml``
     - Clusters
     - z_λ − z_spec: bias, NMAD
   * - ``w1_z09``
     - ``model.zrange: [0.05, 0.9]``, ``scan.zrange: [0.05, 1.0]``
     - 27 545
     - 0.0029, 0.0098
   * - ``w1_z14``
     - none
     - 32 471
     - 0.0034, 0.0109
   * - ``w1_z14s``
     - ``calib.sigma_max: [0.20, 0.12, 0.10, 0.25]``, a cap on the red-sequence scatter
     - 31 863
     - 0.0032, 0.0108
   * - ``w1_z14_nopsf``
     - ``survey.reject_psf: false`` (881 165 spectroscopic galaxies)
     - 31 507
     - 0.0035, 0.0111

.. figure:: figures/w1/redsequence_w1_z14.png
   :width: 60%

   Red-sequence model of ``w1_z14`` (red: mean and scatter at the pivot magnitude) over the
   colours of the cluster members of the last iteration (grey), from ``rema calibrate --plots``.

Each calibration took 2.3 to 4.8 h on 16 CPUs.

Scan at known clusters
----------------------

We ran ``rema scan-positions`` with each calibration at the clusters of four public catalogues
inside the two blocks, and at random positions: 1 379 clusters of ACT DR6 :cite:p:`ACT2026`, 772
of ACT DR5 :cite:p:`Hilton2021`, 1 164 of eRASS1 :cite:p:`Bulbul2024`, 258 of SPT-SZ 2500d
:cite:p:`Bocquet2019` and 10 719 random positions.
We compare with the scan of the same clusters with the production calibration
(:doc:`public_catalogues_scan`).
A row is good when ``SCANNED`` is true, λ > 0 and ``MASKFRAC`` < 0.2.

.. figure:: figures/w1/compare.png
   :width: 100%

   Scans at the ACT DR6 clusters with the production g, r, i, z calibration (grey) and the four
   W1 variants. Left: fraction of the good rows with λ ≥ 20 against the catalogue redshift.
   Middle: median of (z_λ − z)/(1 + z) for the clusters with a spectroscopic redshift.
   Right: its NMAD.

.. list-table:: Table 2. ACT DR6: fraction of the clusters with λ ≥ 20 and, in parentheses, the
   median of (z_λ − z)/(1 + z) at the spectroscopic redshifts.
   :header-rows: 1
   :widths: 12 8 20 20 20 20

   * - z
     - N
     - Production
     - ``w1_z09``
     - ``w1_z14``
     - ``w1_z14_nopsf``
   * - 0.6–0.9
     - 393
     - 0.84 (+0.006)
     - 0.81 (0.000)
     - 0.82 (+0.001)
     - 0.85 (+0.001)
   * - 0.9–1.0
     - 95
     - 0.46 (−0.016)
     - 0.55 (−0.012)
     - 0.80 (−0.001)
     - 0.89 (0.000)
   * - 1.0–1.1
     - 47
     - 0.29 (−0.046)
     - 0.39 (−0.031)
     - 0.79 (−0.013)
     - 0.91 (−0.006)
   * - 1.1–1.2
     - 31
     - 0.00 (−0.097)
     - 0.00 (−0.068)
     - 0.77 (−0.052)
     - 0.94 (−0.048)
   * - 1.2–1.4
     - 47
     - 0.03 (−0.464)
     - 0.11 (−0.465)
     - 0.51 (−0.047)
     - 0.79 (−0.038)
   * - 1.4–1.8
     - 26
     - 0.05 (−0.570)
     - 0.06 (−0.559)
     - 0.12 (−0.085)
     - 0.28 (−0.085)

N is the number of good rows of ``w1_z14``.

Below z = 0.9, the four W1 variants and the production scan agree: the fractions differ by at most
0.03, the redshift bias is at most 0.003 with W1 and the NMAD is 0.004–0.008.
The richness is 0.90 of the production richness, with a scatter of 0.08 in ln λ, for every variant.

At 0.9 < z < 1.2, ``w1_z14`` gives λ ≥ 20 for 77–80 % of the clusters, against 46 %, 29 % and none
for the production scan.
Its redshift bias is −0.001 at z = 0.9–1.0 and −0.013 at 1.0–1.1.
At 1.1 < z < 1.4 the fraction is 77 % then 51 %, and z_λ is low by 0.05 (1 + z).
Above z = 1.4 the model ends.
With W1 and the production redshift range (``w1_z09``), the gain is 0.09–0.10 at 0.9 < z < 1.1:
the gain of ``w1_z14`` comes mainly from the redshift range.

The cap on the scatter (``w1_z14s``) changes the fractions by at most 0.08 and the bias by at
most 0.009.
We do not use it.

ACT DR5, SPT-SZ and eRASS1 show the same pattern.
In SPT-SZ at z = 1.0–1.1, one cluster of five has λ ≥ 20 in the production scan and all five with
``w1_z14``; in eRASS1 at z = 0.9–1.0 the fraction rises from 0.22 to 0.40.

Point-like sources
~~~~~~~~~~~~~~~~~~

Keeping the sources typed ``PSF`` (``w1_z14_nopsf``) raises the fraction of ACT DR6 clusters with
λ ≥ 20 to 0.94 at z = 1.1–1.2 and 0.79 at 1.2–1.4.
It also raises the richness at random positions.
Table 3 gives the share of the random positions with λ ≥ 20.

.. list-table:: Table 3. Random positions with λ ≥ 20, in per cent of the usable ones
   (scanned, ``MASKFRAC`` < 0.2; 10 235 and 10 237), per bin of z_λ.
   :header-rows: 1
   :widths: 25 15 15 15 15 15

   * - z_λ
     - 0.6–0.9
     - 0.9–1.0
     - 1.0–1.1
     - 1.1–1.2
     - 1.2–1.4
   * - ``w1_z14``
     - 0.40
     - 0.12
     - 0.13
     - 0.10
     - 0.06
   * - ``w1_z14_nopsf``
     - 0.42
     - 0.13
     - 0.23
     - 0.26
     - 0.35

Below z = 1 the two are equal.
At 1.2 < z_λ < 1.4 the share is six times larger with the point-like sources.
So we keep ``survey.reject_psf: true`` as the default; a cut that keeps compact galaxies and
rejects stars, for example on z − W1, is left for future work.

Limits
------

The model above z = 1.1 rests on few spectroscopic red galaxies, and z_λ is low by 0.05 (1 + z)
there.
The test is a scan at known positions: we have not run the cluster finder blind with a W1
calibration, so the purity of a W1 catalogue above z = 0.9 is not measured.
Until then, we recommend the W1 calibration for redshifts and richnesses at given positions, and
the production catalogue for blind detections.

How to reproduce
----------------

The driver ``scripts/w1/w1_test.sh`` runs the study at CC-IN2P3 (:doc:`ccin2p3`); each stage
submits its jobs and returns.

.. code-block:: bash

   source scripts/slurm/ccin2p3.env
   scripts/w1/w1_test.sh prepare   # galaxy tables, randoms index, positions
   scripts/w1/w1_test.sh calib     # footprint and one calibration per variant
   scripts/w1/w1_test.sh scan      # rema scan-positions, one job per variant and catalogue
   scripts/w1/w1_test.sh status

The variants ``w1_z09``, ``w1_z14`` and ``w1_z14_nopsf`` are the driver's defaults; a line in
``$W1_OUTDIR/variants.extra`` adds one (``w1_z14s psf --set calib.sigma_max=[0.20,0.12,0.10,0.25]``).
The diagnostics and the comparison are:

.. code-block:: bash

   python scripts/w1/w1_diagnostics.py measure OUT --box "0 5 -15 0" \
       --clusters $REMA_DATA/rema_dr11_v0.2.0_scan_public/inputs/act_dr6.fits
   python scripts/w1/w1_diagnostics.py report OUT
   python scripts/w1/w1_compare.py $W1_OUTDIR \
       --baseline $REMA_DATA/rema_dr11_v0.2.0_scan_public --external $REMA_DATA/external

The outputs take 23 GB, of which 19 GB for the two sets of galaxy tables.
