Euclid Q1: clusters with VIS, Y, J and H
========================================

This page takes the photometry of the Euclid Quick Data Release 1 :cite:p:`EuclidAussel2026` (Q1
hereafter) in the Euclid bands alone (VIS, Y, J, H) and gives a red-sequence calibration to z = 1.5 and blind cluster catalogues in the three
Euclid Deep Fields.
The catalogues hold 4 690, 10 765 and 7 660 clusters with λ ≥ 3 in the Deep Field Fornax (EDF-F),
South (EDF-S) and North (EDF-N), of which 180, 442 and 240 have λ ≥ 20.
At the Sunyaev–Zel'dovich (SZ) and X-ray clusters of EDF-S, the median of (z_λ − z)/(1 + z) is
+0.002 to +0.018 up to z = 1.6.

The page covers the galaxy tables, the spectroscopic redshifts, the calibration, its validation at
known clusters, the blind catalogues and their comparison with the DR11 south catalogue, and the
limits.
No ground-based photometry enters.
Magnitudes are AB and dereddened; the reference band is H; the cosmology is flat ΛCDM with
Ω_m = 0.3 and h = 0.7.

Galaxy tables
-------------

The input is the table ``q1.mer_catalogue`` of the ESA Euclid archive
(https://eas.esac.esa.int/tap-server/tap), the merged catalogue of :cite:t:`EuclidRomelli2026`, which holds 29 953 430 objects in four fields.
We used the three Deep Fields; the fourth, LDN1641, is a molecular cloud with E(B−V) = 0.7–2.0.
We downloaded the rows with ``spurious_flag = 0`` and the columns without external photometry (no
``_ext_`` in the name).

.. note::

   A synchronous query of this service returns at most 50 000 rows without a warning.
   We used asynchronous jobs with ``MAXREC`` set, in declination strips of 0.025°, and checked each
   strip against ``COUNT(*)``.

The galaxy table follows :doc:`tables`, "Calibration with LSST or Euclid photometry":

- **Fluxes:** Y, J and H are ``flux_<band>_templfit``.
  VIS is ``flux_vis_to_y_templfit``, the VIS flux of the template fit matched to the Y point
  spread function, so that VIS − Y is matched for extended galaxies.
  With ``flux_detection_total`` instead, VIS − Y is 0.06 mag too blue for bright galaxies at
  0.75 < z < 0.95.
- **Flux errors:** the VIS error is ``fluxerr_detection_total`` scaled by the ratio of the two VIS
  fluxes, because ``fluxerr_vis_to_y_templfit`` gives S/N ≈ 1 where the total flux has S/N ≈ 40.
- **Units:** nanomaggies (1 nanomaggy = 3.631 μJy), for the zero point 22.5.
- **Extinction:** A/E(B−V) = 2.139, 1.039, 0.707 and 0.470 in VIS, Y, J and H, from the
  :cite:t:`Fitzpatrick1999` law with R_V = 3.1 averaged over the Euclid passbands, times ``gal_ebv``.
- **Quality:** ``det_quality_flag`` with no bit set other than 2 (blended) and 512 (extended
  object area), and ``flag_<band>`` equal to 0 or 2 in every band.
  The bits are those of the Q1 photometry cookbook
  (https://euclid.esac.esa.int/dr/q1/dpdd/merdpd/merphotometrycookbook.html).
- **Star–galaxy separation:** ``point_like_flag`` ≠ 1 and ``point_like_prob`` < 0.9.
- **Selection:** S/N ≥ 5 in H and H < 23.27, which is m*(z = 1.5) + 2.5.

Rejecting the blended sources (``det_quality_flag = 0``) removes cluster members: of the members
of rich DR11 clusters in EDF-F, only 27–66 % then remain, the brightest least, and λ falls to
0.3–0.7 of the DR11 value.
With bits 2 and 512 kept, 83 % remain.

.. list-table:: Table 1. Galaxy tables and spectroscopic redshifts of the three fields.
   :header-rows: 1
   :widths: 14 20 20 20 26

   * - Field
     - Archive rows
     - Galaxies
     - With a spectroscopic redshift
     - Source of the redshifts
   * - EDF-F
     - 5 328 489
     - 1 120 036
     - 15 235
     - Public archives (see below)
   * - EDF-S
     - 13 060 965
     - 2 628 973
     - none used
     - 724 from 2dFGRS and 6dFGS :cite:p:`Colless2001,Jones2009`, none above z = 1
   * - EDF-N
     - 11 378 352
     - 2 149 898
     - 39 171
     - DESI DR1 :cite:p:`DESI2026`

Spectroscopic redshifts
-----------------------

``rema calibrate`` needs spectroscopic redshifts twice: for the initial red sequence and for the
cluster seeds.

In EDF-F, which contains the Extended Chandra Deep Field South, we collected 23 265 secure
redshifts from VizieR and the ESO catalogue archive, of which 5 688 at z > 1, and removed
duplicates within 1″ by survey priority.
The largest sets are OzDES DR2 :cite:p:`Lidman2020`, ACES :cite:p:`Cooper2012`, 2dFGRS
:cite:p:`Colless2001`, the VIMOS and FORS2 surveys of GOODS-South
:cite:p:`Popesso2009,Balestra2010,Vanzella2008`, the MUSE Hubble Ultra Deep Field and MUSE-Wide
surveys :cite:p:`Inami2017,Urrutia2019`, VANDELS :cite:p:`Garilli2021`, and the 3D-HST grism
redshifts :cite:p:`Momcheva2016` at the lowest priority.
In EDF-N we took 50 823 redshifts of the DESI Data Release 1 (:cite:t:`DESI2026`; table ``desi_dr1.zpix`` of the
NOIRLab Astro Data Lab) with ``zwarn = 0``, spectral type ``GALAXY`` and Δχ² > 25; 10 134 are
at z > 1.

Above z = 0.75 most spectroscopic galaxies are blue.
With all of them as seeds, the calibration drifts blue in VIS − Y by 0.17 mag at z = 0.8 and
0.4 mag at z = 1.2.
So above z = 0.75 we kept only the galaxies flagged passive and the members of known SZ, X-ray and
infrared-selected clusters (within 1′ and 0.02 (1 + z)).
In EDF-F this leaves 144 galaxies with a redshift above z = 0.75; in EDF-N, where the passive
flag is the DESI luminous red galaxy target bit, 3 847.

Calibration
-----------

The configuration, ``scripts/euclid/euclid.yaml``, gives the differences from the defaults:

.. code-block:: yaml

   survey:
     bands: [vis, y, j, h]
     ref_band: h
     zeropoint: 22.5
     mag_max: 23.27
     zspec_exclude_surveys: []
   model:
     zrange: [0.1, 1.5]
     mstar: euclid_h_ezgal
     template: scripts/euclid/colors_ezgal_euclid_visyjh_zf3.fits
   scan:
     zrange: [0.1, 1.6]
   calib:
     sigma_max: [0.10, 0.04, 0.04]

``calib.sigma_max`` caps the red-sequence scatter of VIS − Y, Y − J and J − H, in the initial
model and in the fits.
Without it, the scatter of VIS − Y grows to 0.17–0.32 mag above z = 0.75 and the model takes blue
galaxies as members.
No footprint is given: the area comes from the positions of the galaxies.

.. code-block:: bash

   rema calibrate --galaxies EDF-F_templfit_y_calibseeds.fits --config scripts/euclid/euclid.yaml \
       --out calib/EDF-F/calib.fits --plots calib/EDF-F/plots

A calibration takes three to eight minutes on a laptop GPU.
We made two per field, which differ by the starting template (Table 2).
The first starts from the template of the configuration: Bruzual & Charlot colours computed with
EzGal :cite:p:`BruzualCharlot2003,ManconeGonzalez2012` and an earlier VIS passband (mean
wavelength 7181 Å).
The second starts from the packaged ``bc03_euclid_visyjh`` (``--set
model.template=bc03_euclid_visyjh``), the same model with the end-of-life ESA passbands (7335 Å).
The two templates differ in VIS − Y only, by 0.05–0.14 mag.

.. figure:: figures/euclid_q1/redsequence_EDF-F_a1b.png
   :width: 60%

   Red-sequence model of ``a1b`` in EDF-F (red: mean and scatter at the pivot magnitude) over the
   colours of the cluster members with p > 0.3 (grey), from ``rema calibrate --plots``.
   Above z = 0.75 the members are those of the few seeded clusters.

.. list-table:: Table 2. Calibrations. The last columns give VIS − Y of the red sequence at the
   pivot magnitude.
   :header-rows: 1
   :widths: 12 12 22 12 14 9 9 10

   * - Run
     - Field
     - Starting template
     - Clusters
     - NMAD of z_λ − z_spec
     - z = 0.6
     - z = 1.0
     - z = 1.4
   * - ``a1b``
     - EDF-F
     - EzGal, earlier VIS passband
     - 447
     - 0.022
     - 1.184
     - 1.654
     - 2.230
   * - ``a1c``
     - EDF-F
     - ``bc03_euclid_visyjh``
     - 447
     - 0.023
     - 1.185
     - 1.616
     - 2.072
   * - ``N1``
     - EDF-N
     - EzGal, earlier VIS passband
     - 1 406
     - 0.023
     - 1.186
     - 1.668
     - 2.244
   * - ``N1c``
     - EDF-N
     - ``bc03_euclid_visyjh``
     - 1 409
     - 0.023
     - 1.188
     - 1.668
     - 2.180

In EDF-F, the two starts agree within 0.04 mag up to z = 1.0 and differ by 0.10 and 0.16 mag at
z = 1.2 and 1.4: with 144 seed galaxies above z = 0.75, the result follows the start there.
In EDF-N, with 3 847 seeds, the two starts agree within 0.007 mag up to z = 1.2 and differ by
0.064 mag at z = 1.4.
The EDF-N calibrations agree with ``a1b`` within 0.05 mag in every colour at z = 0.2–1.4.
Y − J and J − H do not depend on the start (0.012 mag at most).

.. figure:: figures/euclid_q1/redsequence_EDF-N_N1.png
   :width: 60%

   As the previous figure, for ``N1`` in EDF-N.

We chose ``a1b`` for the results below, because it gives the smaller redshift bias at the SZ
clusters of EDF-S above z = 0.75 (+0.018 against +0.037 for ``a1c``).
``N1`` is as good a choice; we have not yet run the validation with it.

Validation at known clusters
----------------------------

We measured λ and z_λ with ``a1b`` at the positions of known clusters inside the galaxy coverage of
each field, with the steps of ``rema scan-positions`` and no footprint.
The secure clusters are the SZ and X-ray ones: ACT DR5 and DR6 :cite:p:`Hilton2021,ACT2026`, SPT
:cite:p:`Bocquet2019`, Planck PSZ2 :cite:p:`Planck2016`, MCXC :cite:p:`Piffaretti2011`, eRASS1
:cite:p:`Bulbul2024` and the X-ray groups of the Extended Chandra Deep Field South
:cite:p:`Finoguenov2015`.
The optical and infrared ones are the second data release of MaDCoWS2 :cite:p:`Thongkham2024`, DES
Y1 redMaPPer
:cite:p:`McClintock2019` and :cite:t:`WenHan2024`.
The calibration of EDF-F is applied unchanged to EDF-S and EDF-N.

.. list-table:: Table 3. Scan at known clusters with ``a1b``: targets, those with λ ≥ 10, and for
   these the median and NMAD of (z_λ − z)/(1 + z).
   :header-rows: 1
   :widths: 12 22 16 14 14 22

   * - Field
     - Sample
     - z
     - Targets
     - λ ≥ 10
     - Median (NMAD)
   * - EDF-F
     - Secure
     - 0.1–0.75
     - 56
     - 35
     - +0.005 (0.014)
   * - EDF-F
     - Secure
     - 0.75–1.0
     - 6
     - 6
     - +0.013 (0.032)
   * - EDF-F
     - Secure
     - 1.0–1.6
     - 5
     - 3
     - −0.023 (0.036)
   * - EDF-S
     - Secure
     - 0.1–0.75
     - 109
     - 103
     - +0.002 (0.014)
   * - EDF-S
     - Secure
     - 0.75–1.0
     - 7
     - 7
     - +0.018 (0.026)
   * - EDF-S
     - Secure
     - 1.0–1.6
     - 10
     - 10
     - +0.005 (0.026)
   * - EDF-S
     - DES Y1 redMaPPer
     - 0.1–0.75
     - 127
     - 124
     - +0.002 (0.014)
   * - EDF-S
     - MaDCoWS2
     - 1.0–1.6
     - 67
     - 53
     - −0.007 (0.036)
   * - EDF-N
     - Secure
     - 0.1–0.75
     - 16
     - 11
     - +0.005 (0.007)
   * - EDF-N
     - Wen & Han
     - 0.75–1.0
     - 246
     - 160
     - −0.006 (0.039)

The secure clusters of EDF-F at z < 0.75 are mostly X-ray groups, hence the 35 of 56.
The reference redshifts above z = 0.75 are photometric.
EDF-N has no SZ catalogue; its secure clusters are X-ray groups of low mass, several below z = 0.1.

Blind catalogues
----------------

``rema blind`` ran on each field as one region, without a footprint, in 7 to 33 minutes on a laptop
GPU:

.. code-block:: bash

   rema blind --galaxies EDF-S.fits --calib calib/EDF-F/calib.fits --out EDF-S_blind.fits

.. list-table:: Table 4. Blind catalogues with ``a1b``. The secure and redMaPPer columns give the
   known clusters inside the coverage that have a blind cluster within 1.5′.
   :header-rows: 1
   :widths: 10 14 14 12 12 19 19

   * - Field
     - Galaxies
     - Clusters
     - λ ≥ 20
     - λ ≥ 40
     - Secure, z < 0.75
     - Secure, z ≥ 0.75
   * - EDF-F
     - 1 120 036
     - 4 690
     - 180
     - 32
     - 47 of 59
     - 10 of 11
   * - EDF-S
     - 2 628 973
     - 10 765
     - 442
     - 74
     - 115 of 123
     - 17 of 17
   * - EDF-N
     - 2 149 898
     - 7 660
     - 240
     - 26
     - 14 of 16
     - none known

.. figure:: figures/euclid_q1/blind_EDF-S.png
   :width: 100%

   Blind catalogue of EDF-S. Left: z_λ of the clusters whose R_λ lies inside the coverage, for
   three richness cuts. Middle: clusters with λ ≥ 20 (dots, coloured by redshift) and the secure
   clusters (circles). Right: z_λ of the matched blind cluster against the catalogue redshift,
   for the secure clusters (red) and MaDCoWS2 (blue).

About 90 % of the clusters have their R_λ inside the galaxy coverage.
Of the 59 such clusters with λ ≥ 40 in EDF-S, 58 have a known counterpart, 26 of them secure; in
EDF-F all 30 have one.
In EDF-N 17 of 23 have one, the reference lists being thinner there.

Comparison with the DR11 south catalogue
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

EDF-F and EDF-S lie inside the DR11 south catalogue (:doc:`ccin2p3`), made with g, r, i and z.
Of the DR11 clusters with λ ≥ 20 at 0.1 < z < 0.8 and R_λ inside the Euclid coverage, 47 of 48 in
EDF-F and 123 of 128 in EDF-S have a blind Euclid cluster within 2′ and 0.05 (1 + z).
The redshifts agree, with an NMAD of 0.004–0.017.

The Euclid richness is larger: the median of λ_Euclid / λ_DR11 is 1.09, 1.22 and 1.27 at
z = 0.1–0.4, 0.4–0.6 and 0.6–0.8 in EDF-S (104 pairs), and about the same in EDF-F (43 pairs).
The luminosity limits, the radii and the mask corrections of the two catalogues are equivalent
within 0.05 mag, 2–7 % and 2–3 %.
The excess comes from members that only the Euclid catalogue has, 6–12 per cluster.
In EDF-F, where members have spectroscopic redshifts, 73 % of the common members lie within
0.01 (1 + z) of the cluster and 31 % of the Euclid-only ones.
Indeed, with VIS, Y, J and H alone, the 4000 Å break is blueward of VIS below z = 0.4 and inside
the wide VIS band up to z ≈ 1.2, so that the red-sequence colours select a wide redshift range.

Limits
------

Below z = 0.8 the richness of this page is biased high by about 20 % with respect to a
g, r, i, z richness, through projection.
A richness–mass relation for it has to be calibrated on Euclid data.
Above z = 1.1 the mean VIS − Y in EDF-F depends on the starting template by up to 0.16 mag; the
EDF-N calibration, with DESI redshifts, removes this up to z = 1.2.
There is no footprint, so clusters near the edges and near masked stars have no mask correction.
The catalogues are a test of the method on public data and are not released.

How to reproduce
----------------

The scripts are in ``scripts/euclid/`` and work under ``$EUCLID_Q1`` (default ``~/data/Euclid/Q1``);
its ``README.md`` lists their inputs and outputs.

.. code-block:: bash

   python scripts/euclid/q1_download.py EDF-F          # also EDF-S, EDF-N
   python scripts/euclid/specz_archives.py             # EDF-F; specz_desi.py for EDF-N
   python scripts/euclid/collect_clusters.py
   python scripts/euclid/specz_cluster_seeds.py --field EDF-F
   python scripts/euclid/q1_to_rema.py EDF-F --specz $EUCLID_Q1/specz/specz_EDF-F_calibseeds.fits \
       --out $EUCLID_Q1/rema_galaxies/EDF-F_templfit_y_calibseeds.fits
   rema calibrate --galaxies $EUCLID_Q1/rema_galaxies/EDF-F_templfit_y_calibseeds.fits \
       --config scripts/euclid/euclid.yaml --out calib.fits --plots plots
   python scripts/euclid/scan_known.py --calib calib.fits --galaxies GALAXIES --targets TARGETS --out OUT
   rema blind --galaxies GALAXIES --calib calib.fits --out blind.fits
   python scripts/euclid/blind_qa.py --blind blind.fits --galaxies GALAXIES --clusters CLUSTERS --out PREFIX

The runs of this page used rema 0.7.0 with ``calib.sigma_max``.
