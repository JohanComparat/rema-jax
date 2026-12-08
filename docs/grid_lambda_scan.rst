Richness on a sky grid
======================

``rema grid-points`` and ``rema grid-lambda`` measure the richness :math:`\lambda` at fixed positions and fixed redshifts.
They take a nested HEALPix grid of points, the galaxies and the calibration of a run, and produce, for every point, :math:`\lambda(z)` at 43 redshifts, :math:`z = 0.05, 0.07, \dots, 0.89`.
The richness is solved in the percolation aperture :math:`r_\lambda = r_0(\lambda/100)^\beta` at the point itself, with no centring and no fit of the redshift.
These are the values the finder records at a position that holds no cluster: the background richness of the survey, point by point.
They serve as scan-mode randoms, complementing the geometric randoms of :doc:`cluster_randoms`.

The DR11 south grid
-------------------

The points are centres of NSIDE-4096 pixels (``NESTED``).
Level :math:`N` holds, for every NSIDE-:math:`N` pixel, its first NSIDE-4096 sub-pixel, minus the points of level :math:`N/2`.
The union of the levels 64, 128, …, :math:`N` is therefore one point per NSIDE-:math:`N` pixel, and a finer level never repeats a point.
We ran the levels 64 to 1024 on the :math:`|b| > 15°`, :math:`E(B-V) < 0.2` domain of the production catalogue, with the calibration of the RA 0–240 run (driver ``scripts/randoms/grid_lambda.sh``).
The products are on the CC-IN2P3 data system and, on the laptop, under ``$REMA_DATA``:

.. code-block:: text

   /sps/lsst/datasets/desi/legacysurveys/dr11/south/rema/rema_dr11_v0.2.0_grid_lambda/

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - File
     - Points
     - Content
   * - ``grid_l64_128.fits``
     - 111 243
     - levels 64 and 128
   * - ``grid_l256.fits``
     - 332 667
     - level 256
   * - ``grid_l512.fits``
     - 1 329 303
     - level 512
   * - ``grid_l1024.fits``
     - 5 315 640
     - level 1024
   * - ``summary.json``
     -
     - counts, checks, the depth table below, compute time

Together the four files hold 7 088 853 points, one per NSIDE-1024 pixel (3.4 arcmin), of which 6 976 890 are measured over 22 874 deg²; the others lie at the domain edge near Dec 32°, where there are no galaxies.
HDU ``GRID`` has one row per point: ``PIX`` (nested index at NSIDE 4096), ``RA``, ``DEC``, ``LEVEL``, ``SCANNED`` and the arrays ``LAMBDA_STEPS``, ``LAMBDA_E_STEPS``, ``SCALEVAL_STEPS``, ``MASKFRAC_STEPS`` (one value per redshift of HDU ``ZSTEPS``; −1 where :math:`\lambda < 1`).
To use them, concatenate the rows, keep ``LEVEL <= N`` for a grid of one point per NSIDE-:math:`N` pixel, and keep ``SCANNED & (LAMBDA_STEPS > 0)``.
Every level gives the same statistics: the fraction of points with :math:`\lambda > 10` at :math:`0.4 < z < 0.6` is 0.0197–0.0198 at all five levels.
The run took 25 GPU-hours on V100s.

Figures
-------

The figures are made by ``docs/figures/grid_lambda/make_figures.py``.

.. figure:: figures/grid_lambda/sky_mean_lambda.png
   :width: 100%

   Mean grid :math:`\lambda` per NSIDE-128 pixel at four redshifts, in equatorial coordinates (Mollweide, centred on RA 120°).
   Values below 1 count as zero.
   Up to :math:`z \approx 0.4` the map is uniform; at :math:`z \approx 0.8` the deep DES area (centre bottom) is lower than the shallower DECaLS sky around it.
   The domain edges and the Magellanic Clouds stand out at all redshifts.

At :math:`z < 0.3` the mean :math:`\lambda` does not follow the depth.
Above it the background richness grows where the survey is shallow, the depth systematic of the catalogue at :math:`z > 0.3`.
The fraction of points with :math:`\lambda > 10`, split by quartile of :math:`z_{\rm vlim}` (the redshift to which an 0.2 L* galaxy is detected, ``zvlim_dr11.fits``) and counted only at :math:`z < z_{\rm vlim}`, quantifies it: the ratio of the shallowest to the deepest quartile is 1.0 at :math:`z = 0.1`, 1.7 at 0.4 and 7.4 at 0.8.
The fractions include the real clusters that some points fall on, a part independent of the depth.

.. figure:: figures/grid_lambda/depth_frac_lambda10.png
   :width: 70%

   Fraction of grid points with :math:`\lambda > 10` against redshift, per quartile of :math:`z_{\rm vlim}` at the point (Q1 shallowest, light; Q4 deepest, dark).

The two wedges show the grid :math:`\lambda(z)` along a 1°-wide strip of 60° in RA, in comoving distance (flat ΛCDM, :math:`\Omega_{\rm m} = 0.3`, :math:`H_0 = 70` km s⁻¹ Mpc⁻¹, as the catalogue), with the members and clusters of the production catalogue on top.
The script picks the strips, 80 % covered or more, of highest and lowest median :math:`z_{\rm vlim}`.
Each cell is 0.2° in RA by 0.02 in :math:`z`, and its shade is the mean :math:`\lambda` of the grid points across the strip width.
A cluster appears as a bright radial streak because the aperture finds its red sequence over a range of trial redshifts around the true one.

.. figure:: figures/grid_lambda/wedge_deep.png
   :width: 100%

   Grid :math:`\lambda` (red shades) on a deep strip, Dec −49° to −48°, RA 35°–95° (median :math:`z_{\rm vlim} = 1.18`); the star is the observer, arcs give the redshift, the comoving distance and the look-back time.
   Grey points: members with :math:`P > 0.5`, at their ``ZRED``.
   Blue circles: clusters with :math:`\lambda > 20`, at :math:`z_\lambda`, area proportional to :math:`\lambda`.
   The bright streaks coincide with the catalogue clusters, and the background stays dark up to :math:`z = 0.9`.

.. figure:: figures/grid_lambda/wedge_shallow.png
   :width: 100%

   As the previous figure, on a shallow strip, Dec −31° to −30°, RA 299°–359° (median :math:`z_{\rm vlim} = 0.84`).
   Above :math:`z \approx 0.5` the background brightens everywhere: the richness noise grows beyond the depth of the data.

.. figure:: figures/grid_lambda/map3d_lambda.png
   :width: 100%

   Red overdensities in a 20° × 20° cone around the centre of the deep strip, in comoving coordinates (line of sight to the cone centre, and the two transverse directions).
   Each dot is a grid point at a redshift step where its :math:`\lambda(z)` peaks, with :math:`\lambda > 15`, coloured and sized by :math:`\lambda`.
   Points with a median :math:`\lambda(z)` above 8 are left out (11 % of the grid), because their :math:`\lambda` is high at every redshift and would draw radial lines.
