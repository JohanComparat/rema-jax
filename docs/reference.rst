Configuration and products
==========================

``rema`` reads every setting from one YAML file and writes its products as FITS files.
The commands are listed under `Commands`_, the configuration keys under `Configuration file`_, and
the files and their columns under `Output files`_.

Commands
--------

Every command prints its arguments with ``rema <command> -h``.
The last column names the page that runs it.

.. list-table::
   :header-rows: 1
   :widths: 22 50 28

   * - Command
     - Input → product
     - Used in
   * - ``ingest``
     - DR11 sweeps → galaxy table(s)
     - :doc:`dr11`, :doc:`hpc`
   * - ``randoms-index``
     - DR11 randoms → pixel-sorted copies, read once
     - :doc:`dr11`, :doc:`hpc`
   * - ``maps``
     - DR11 randoms → footprint and depth map
     - :doc:`dr11`, :doc:`hpc`
   * - ``calib-import``
     - redMaPPer pars file → ``rema`` calibration
     - :doc:`dr11`
   * - ``calibrate``
     - galaxy table with spectroscopic redshifts → calibration
     - :doc:`dr11`, :doc:`notebooks/calibrate_dr11`
   * - ``background``
     - calibration → the same with the χ² and zred backgrounds
     - :doc:`dr11`
   * - ``zred``
     - galaxy table and calibration → zred of every galaxy
     - this page
   * - ``blind``
     - galaxy table, footprint, calibration → cluster catalogue and members
     - :doc:`dr11`, :doc:`notebooks/blind_dr11`
   * - ``scan``
     - positions → λ(z), z_λ and members at each
     - :doc:`dr11`, :doc:`notebooks/scan_dr11`
   * - ``scan-positions``
     - a table of positions → ``scan`` and ``specpost`` joined to it, ingesting the sweeps it needs
     - :doc:`public_catalogues_scan`
   * - ``specpost``
     - catalogue and spectroscopic redshifts → velocity-clipped redshift and dispersion
     - :doc:`dr11`
   * - ``remeasure``
     - catalogue → λ at fixed centres in other cosmologies
     - :doc:`cosmology_sensitivity`
   * - ``pscd``
     - galaxy table with photo-z → photo-z space detections
     - :doc:`photoz_finders`
   * - ``grid-points``
     - footprint → points of one level of the nested HEALPix grid
     - :doc:`grid_lambda_scan`, :doc:`notebooks/grid_lambda_dr11`
   * - ``grid-lambda``
     - grid points → λ(z) in the percolation aperture, without centring
     - :doc:`grid_lambda_scan`, :doc:`notebooks/grid_lambda_dr11`
   * - ``regions``, ``todo``, ``status``, ``merge``
     - large runs: plan of the regions; missing ingest chunks and randoms indexes; done, missing
       and stale regions; merged catalogue with its QA
     - :doc:`hpc`, :doc:`notebooks/pipeline_dr11`
   * - ``cluster-randoms``
     - steps below: volume-limited samples and their randoms
     - :doc:`cluster_randoms`, :doc:`notebooks/cluster_randoms_dr11`

The steps of ``rema cluster-randoms``:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Step
     - Input → product
   * - ``domain``
     - merged runs → their area (own boxes of the finished regions)
   * - ``vlim-map``
     - footprint → z_vlim map
   * - ``copies``
     - sample → copies of its clusters at random points
   * - ``place``
     - copies → their aperture completeness
   * - ``sample``
     - catalogue, z_vlim map, placed copies → the sample and its weighted randoms
   * - ``qa``
     - sample and randoms → data/randoms ratio against depth, \|b\| and seams
   * - ``external-join``
     - X-ray or SZ catalogue → its scan joined to its own columns (``EXT_*``)
   * - ``erass1-model``, ``psz2-model``, ``act-selfn``
     - inputs of the external selection functions: eRASS1 detection model, PSZ2 noise model, ACT DR6
       selection map
   * - ``tracer-randoms``
     - domain and z_vlim map → DR11 random points with ``ZVLIM``, for a galaxy tracer
   * - ``annotate``
     - positions → the same with the ``ZVLIM`` of a map, cut to the domain
   * - ``dump-config``
     - catalogue → its stored configuration, as YAML

``rema zred`` writes the table ``ZRED`` with ``ID``, ``ZRED``, ``ZRED_E``, ``ZRED_UNCORR``,
``ZRED_UNCORR_E`` and ``ZRED_CHISQ`` for every galaxy of a table (``--box`` restricts it to a data
box):

.. code-block:: bash

   rema zred --calib calib.fits --galaxies galaxies.fits --out zred.fits

Configuration file
------------------

The defaults follow the redMaPPer v0.7.7 configuration of the DR10 run
(``run_zred_iter1.yml``).
Write them out, edit the file, and pass it with ``--config``:

.. code-block:: bash

   python -c "from rema.config import RemaConfig; RemaConfig().to_yaml('run.yaml')"
   rema ingest --config run.yaml ...
   rema calibrate --config run.yaml ...

Each command chooses its configuration in this order:

1. ``--config``, if it is given;
2. the configuration stored with the input:

   - the calibration's, for ``scan``, ``blind``, ``pscd``, ``zred`` and ``background``;
   - the catalogue's ``CONFIG`` HDU, for ``specpost``;

3. the defaults.

It then applies the overrides of the command line: ``--cosmology KEY=VALUE`` and
``--set SECTION.KEY=VALUE`` (any key, VALUE in YAML, e.g. ``--set model.filter=photoz
--set richness.firstpass.r0=0.4``), or ``--set @overlay.yaml`` (a partial configuration, merged
section by section; ``scripts/photoz/*.yaml`` are examples).
The log lists the keys that change.

``rema calibrate`` stores its configuration in the calibration, so the runs inherit it without
a flag.
When ``--config`` differs from the stored configuration, the log lists the keys that differ.
``ingest``, ``maps`` and ``calibrate`` have no stored configuration to fall back on, so they need
``--config`` whenever the defaults change.

In Python, use ``RemaConfig.from_yaml(path)``, ``cfg.to_yaml(path)``,
``cfg.replace(model={"chisq_mode": "mag"})`` and ``Calibration.read(path).config``.
Unknown keys raise an error, so a typo cannot pass silently.

The keys most often changed:

.. list-table::
   :header-rows: 1
   :widths: 32 18 50

   * - Key
     - Default
     - Meaning (redMaPPer name)
   * - ``survey.bands``, ``survey.ref_band``
     - griz, z
     - Bands of the galaxy table and the reference band
   * - ``survey.ref_snr_min``
     - 5
     - Selection: signal-to-noise ratio (S/N) in the reference band
   * - ``survey.mag_max``
     - null
     - Faint limit of the table.
       null means m*(1.0) + 2.5, the faint end of the background.
   * - ``survey.reject_psf``
     - true
     - Drop ``TYPE == PSF``
   * - ``survey.flux_floor``
     - 0.015
     - Fractional flux error added in quadrature
   * - ``survey.ebv_max``
     - null
     - E(B−V) cut on the galaxies and the randoms alike.
       The DR11 production uses 0.2 (``scripts/slurm/dr11_south.yaml``).
   * - ``model.filter``
     - redsequence
     - ``photoz``: members from their photo-z instead of their colours (:doc:`photoz_finders`);
       blind and scan only, BCG centring
   * - ``photoz.err_scale``, ``photoz.err_scale_mag``, ``photoz.err_floor``
     - 1, (), 0.01
     - Photo-z width s = max(err_scale(m) ZPHOT_STD, err_floor (1 + ZPHOT)), err_scale piecewise
       linear in magnitude through the nodes
   * - ``photoz.nsig_max``, ``photoz.mag_max``
     - 4, null
     - Members within nsig_max s of the cluster redshift, and brighter than mag_max (also in the
       completeness)
   * - ``richness.min_lnlamlike``
     - null
     - Candidates also need LNLAMLIKE ≥ this after the first and the likelihood pass (the
       photo-z filter uses 4.5)
   * - ``pscd.*``
     - see :class:`rema.config.PscdConfig`
     - ``rema pscd``: grid, cluster template, extraction threshold (``snr_kind``, ``snr_min``)
   * - ``null.shuffle``, ``null.magbin``, ``null.seed``
     - none, 0.1, 1
     - Null tests: ``photoz`` or ``colour`` permuted among galaxies of the same magnitude
   * - ``model.zrange``
     - [0.05, 0.90]
     - Redshift range of blind mode and of the calibration
   * - ``model.chisq_mode``
     - lupt
     - ``lupt``: asinh-magnitude χ².
       ``mag``: redMaPPer's colour χ².
   * - ``model.mstar``
     - des_z03
     - m*(z) table: ``des_z03``, ``legacy_z_ezgal``, ``lsst_{i,r,z}03``,
       ``lsst_{u,g,r,i,z,y}_ezgal``, ``euclid_{vis,y,j,h}_ezgal`` (:doc:`tables`), or a
       FITS file with Z and MSTAR
   * - ``model.template``
     - bc03_legacy_grizw1
     - Adjacent colours that seed the calibration: ``bc03_legacy_grizw1`` (DECam griz, WISE W1),
       ``bc03_lsst_ugrizy``, ``bc03_euclid_visyjh``, or a FITS file with Z, COLOR and a BANDS
       header.
       ``survey.bands`` must be among its bands, in order (:doc:`tables`).
   * - ``model.lval_reference``
     - 0.2
     - Luminosity cut of λ in L*, so m < m* + 1.75 (``lval_reference``)
   * - ``model.chisq_max``
     - 20
     - Largest χ² of a member (``chisq_max``)
   * - ``richness.firstpass``, ``.likelihoods``, ``.percolation``
     - (0.5, 0), (1, 0.2), (1, 0.2)
     - r0 and β of each stage, with r_λ = r0 (λ/100)^β (``firstpass_r0``, ...)
   * - ``richness.zscan``
     - (0.5, 0)
     - Aperture of the scan-mode λ(z)
   * - ``richness.minlambda``
     - 3
     - Smallest λ, and smallest λ/S in the catalogue
   * - ``percolation.rmask_0``, ``.rmask_beta``
     - 1.5, 0.2
     - Claim radius R_MASK = max(r_λ, rmask_0 (λ/100)^rmask_beta ((1+z)/1.3)^rmask_gamma),
       with ``rmask_gamma`` 0 (``percolation_rmask_*``)
   * - ``percolation.member_pmin``
     - 0.01
     - Members are written when pmem ≥ this
   * - ``centering.method``
     - auto
     - ``auto`` (wcen when calibrated), ``bcg`` or ``wcen``
   * - ``centering.maxcen``
     - 5
     - Number of centre candidates stored (``percolation_maxcen``)
   * - ``centering.scan_maxrad``
     - 0.4
     - Search radius of the optical centre in scan mode, h⁻¹Mpc
   * - ``mask.nside_fine``, ``mask.max_maskfrac``
     - 1024, 0.2
     - Footprint resolution, and the MASKFRAC cut of the catalogue
   * - ``scan.zrange``, ``scan.zstep``
     - [0.05, 1.0], 0.005
     - Scan grid
   * - ``spec.*``
     - see the file
     - Velocity clipping: ``min_members`` 3, ``vmax_init`` 5000 km/s, ``nsigma_clip`` 3,
       ``niter`` 20, ``gapper_nmax`` 15, ``nboot`` 64, ``seed``
   * - ``calib.niter``
     - 3
     - EM iterations of the calibration
   * - ``calib.sigma_max``
     - null
     - Upper bound on the red-sequence scatter in mag, one value per colour or one for all, in the
       initial model and in the fits (:doc:`euclid_q1`)
   * - ``calib.template_prior``, ``calib.template_prior_zmin``
     - null, 0
     - Width in mag of a Gaussian prior that pulls the mean colours towards the starting template,
       at the nodes above the redshift
   * - ``calib.wcen``, ``calib.wcen_niter``
     - true, 1
     - Whether to fit wcen.
       With ``wcen_niter`` 2, wcen is refitted on wcen-centred clusters.

Output files
------------

All products are FITS files with upper-case column names.
Positions are in degrees, distances in h⁻¹Mpc (Ω_m = 0.3, flat, from ggah_mod), and fluxes in
dereddened nanomaggies.

``rema ingest`` → ``GALAXIES``
    ``ID`` (LS_ID_DR11), ``RA``, ``DEC``, ``FLUX[4]`` and ``FLUX_IVAR[4]`` (griz), ``REFMAG``,
    ``REFMAG_ERR``, ``EBV``, ``TYPE``, ``MASKBITS``, ``ZSPEC`` (−1: none), ``ZSPEC_SRC``,
    ``ZPHOT``, ``ZPHOT_STD``.
    The header records the bands, ``MAGMAX``, ``SNRMIN`` and the box.

``rema maps`` → ``FINE``
    ``PIXEL`` (NESTED, nside 1024), ``NRAND``, ``COVER``, ``FRACGOOD``, ``SIGF_G`` … ``SIGF_Z``.

``rema calibrate`` → calibration
    - Red sequence: ``RS_MEAN``, ``RS_SLOPE``, ``RS_LOG_SIGMA``, ``RS_CORR`` and ``RS_PIVOT``
      (spline nodes in z).
    - zred correction: ``ZREDCORR`` and ``ZREDCORR_SLOPE``.
    - χ² background: ``BKG_CHISQ``, with axes ``BKG_Z``, ``BKG_C`` and ``BKG_M``.
    - zred background: ``BKG_ZRED``, with axes ``BKG_ZRED_Z`` and ``BKG_ZRED_M``.
    - ``ZLAMBDACORR``, ``WCEN`` (one row of parameters) and ``CONFIG``.
    - The primary header holds ``REMAVER``, ``BANDS``, ``REFBAND``, ``CHI2MODE``, ``MSTAR``,
      ``NCLUSTER``, ``NSPECGAL``, ``ZLNMAD`` and ``NWCEN``.

``rema blind`` and ``rema scan`` → ``CLUSTERS``, ``MEMBERS``, ``CONFIG``
    - The primary header holds ``REMAVER``, ``MODE``, ``CENTRING``, ``NCLUSTER``,
      ``NMEMBER``, ``FILTER`` (``redsequence`` or ``photoz``) and, for a null test, ``NULL``.
    - Blind runs add their provenance: ``REGION``, ``PLANHASH``, ``CALSHA1`` (the calibration
      file), ``CFGSHA1`` and ``DEVICE``.
    - They also add the data box (``BOXRA0``…, or ``NBOX`` with ``B01RA0``…), the own box
      (``OWNRA0``…) and the run statistics: ``NGAL``, ``NSEED``, ``NFIRST``, ``NCAND``,
      ``NDEP``, ``TFIRST``, ``TLIKE``, ``TTOTAL`` and ``PEAKRSS``.
    - An empty catalogue keeps empty HDUs, with ``NCLUSTER = 0``.

Large runs (:doc:`hpc`):

``rema ingest --outdir`` → one ``GALAXIES`` table per sweep, named like the sweep
    The header records ``SWEEP``, ``NGAL``, ``NZSPEC``, ``EBVMEAN``, ``SURVHASH``, ``MAGMAX``
    and the sweep's box.
``rema randoms-index`` → ``<stem>.npy``, ``<stem>.offsets.npy``, ``<stem>.json``
    The first file holds the randoms columns sorted by NESTED pixel at nside 1024.
    The second gives the first row of each nside-64 pixel.
    The third, written last, holds the source, the settings and the number of rows.
``rema regions`` → ``REGIONS``
    - Columns: ``REGION_ID``, ``OWN_RA0``…, ``DATA_RA0``…, ``AREA_OWN``, ``AREA_COVERED``,
      ``NGAL_OWN``, ``NGAL_DATA`` and ``PAIRS_EST``.
    - Header: the settings and ``PLANHASH``.
``rema merge`` → ``<out>.fits``, ``<out>_members.fits``, ``<out>_regions.fits``, ``<out>_qa.json``
    The merged clusters, the members, the per-region statistics and the quality assurance (QA).

``rema scan-positions`` → ``CLUSTERS``, ``MEMBERS``, ``CONFIG``
    - Clusters: one row per input row.
      The input columns come first, as ``INPUT_<NAME>``, then the ``rema scan`` columns (below)
      and, without ``--no-specpost``, the spectroscopic ones, then ``SCANNED``.
      Unscanned rows hold −1, empty strings or False.
    - Members: as ``rema scan``, with ``MEM_MATCH_ID`` = the input row (0-based).
    - The primary header holds ``MODE = scan-positions``, ``CALSHA1``, ``INPUT``, ``NPOS``,
      ``NSCANNED``, ``NFOUND`` (λ > 0) and ``TTOTAL``.

``rema grid-points`` → ``POINTS``
    - Columns: ``PIX`` (NESTED at ``--nside-max``), ``RA``, ``DEC``, ``LEVEL`` (the NSIDE of the level).
    - Header: ``NSIDE``, ``NSIDEMAX``, ``NSIDEBAS``, ``NPOINTS``, ``DOMAIN``.
``rema grid-lambda`` → ``GRID``, ``ZSTEPS``
    - Grid: ``PIX``, ``RA``, ``DEC``, ``LEVEL``, ``SCANNED`` and one ``<COL>_STEPS`` column per
      ``--columns`` entry, one value per redshift of ``ZSTEPS`` (−1 where not measured).
    - The primary header holds ``MODE = grid-lambda``, ``CALSHA1``, ``POINTS``, ``TASK``, ``NTASK``,
      ``NPOS``, ``NSCANNED`` and ``TTOTAL``.

``rema pscd`` → ``CLUSTERS``, ``MEMBERS``, ``CONFIG`` (``FILTER = pscd``)
    - Clusters: ``MEM_MATCH_ID`` ((region << 32) | rank in decreasing S/N), ``RANK`` (order of
      extraction), ``RA``, ``DEC``, ``Z``, ``Z_E``, the amplitude ``A`` and ``A_E``, ``SNR``
      (A/σ_A, AMICO's), ``SNR_NOCL`` (A√α), ``LNLIKE`` (A²α), ``LAMBDA``, ``LAMBDA_STAR``,
      ``N_EXP`` (Aβ), ``NMEM``, ``MASKFRAC``, ``MLIM`` (local magnitude limit), ``R200``, the
      brightest member with P > 0.5 (``ID_BCG``, ``RA_BCG``, ``DEC_BCG``, ``REFMAG_BCG``,
      ``ZPHOT_BCG``), and the spectroscopic columns below with ``--specpost``.
    - Members (P ≥ ``pscd.pmin``): ``MEM_MATCH_ID``, ``ID``, ``RA``, ``DEC``, ``Z``, ``P``,
      ``PFIELD`` (field probability left at the end), ``R``, ``REFMAG``, ``REFMAG_ERR``,
      ``ZPHOT``, ``ZPHOT_STD``, ``ZPHOT_E``, ``ZSPEC``, and ``CHISQ_RS`` with ``--calib``.

``CLUSTERS``:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Columns
     - Meaning
   * - ``MEM_MATCH_ID``
     - Blind: (region << 32) | rank in decreasing λ.
       Scan: the ``--id-col`` value.
   * - ``RA``, ``DEC``
     - Centre: the most probable central galaxy, ``ID_CENT[0]``.
       Scan: the input position.
   * - ``SEED_ID``, ``RA_SEED``, ``DEC_SEED``, ``Z_INIT``
     - Blind: the seed galaxy and its zred
   * - ``LAMBDA``, ``LAMBDA_E``, ``R_LAMBDA``, ``SCALEVAL``, ``MASKFRAC``
     - Richness, its error, its radius, the completeness correction 1/K(r_λ), and the masked
       fraction of the aperture
   * - ``Z_LAMBDA``, ``Z_LAMBDA_E``
     - z_λ and its error, after the calibrated correction.
       ``…_RAW``: before it.
   * - ``PZBINS[21]``, ``PZ[21]``, ``Z_LAMBDA_NITER``
     - p(z), and the number of z_λ iterations
   * - ``LNLAMLIKE``, ``LNCGLIKE``, ``LNLIKE``, ``SNR``
     - Richness likelihood, central-galaxy likelihood (wcen; 0 with BCG), and their sum,
       which ranks the percolation; SNR = √(2 LNLAMLIKE), a local significance
   * - ``R_MASK``
     - Radius within which the cluster claims galaxies in percolation
   * - ``ID_CENT[5]``, ``RA_CENT[5]``, ``DEC_CENT[5]``
     - Centre candidates, best first.
       Unused slots hold −1 and −400.
   * - ``P_CEN[5]``, ``Q_CEN[5]``, ``P_SAT[5]``, ``P_FG[5]``, ``P_C[5]``
     - Centring probabilities, as in redMaPPer.
       BCG centring gives ``P_CEN[0] = 1``.
   * - ``NCENT_GOOD``, ``Q_MISS``, ``W``
     - Number of candidates with P_C > 0, the probability that the centre is missed, and the
       connectivity of the centre
   * - ``REFMAG``, ``REFMAG_ERR``, ``ZRED``, ``ZRED_E``, ``ZRED_CHISQ``, ``CHISQ``, ``ZPHOT``,
       ``ZPHOT_STD`` (``ZPHOT_E``)
     - The central galaxy (blind); its photo-z when the table has it (and its calibrated width
       with the photo-z filter)
   * - ``Z_STEPS[191]``, ``LAMBDA_STEPS``, ``LIKELIHOOD_STEPS``, ``ZMAX``, ``LMAX``, ``MAX_IND``,
       ``ZMAX_EDGE``
     - Scan: λ(z) and the likelihood on the grid, and its peak.
       ``ZMAX_EDGE`` flags a peak at the grid edge.
   * - ``RA_OPT``, ``DEC_OPT``, ``LAMBDA_OPT(_E)``, ``Z_LAMBDA_OPT(_E)``, ``Z_LAMBDA_OPT_RAW``,
       ``IN_CALIB_ZRANGE``
     - Scan: optical centre, λ and z_λ there, and whether z_λ is inside ``model.zrange``
   * - ``NSPEC``, ``N_MEMBERS``
     - Members with a spectroscopic redshift, and those kept by the velocity clipping
   * - ``SPEC_Z``, ``SPEC_ZERR_RUEL``, ``SPEC_Z_BOOT``, ``SPEC_ZERR_BOOT``
     - Biweight cluster redshift, its error σ_v (1+z)/(c √N), and its bootstrap mean and error
   * - ``VDISP``, ``VDISP_ERR``, ``VDISP_BOOT``, ``VDISP_ERR_BOOT``, ``VDISP_CLIP``,
       ``VDISP_TYPE``, ``VDISP_FLAG``, ``VDISP_FLAG_BOOT``, ``BOOTNUM``
     - Velocity dispersion (km/s): the gapper or biweight estimate, the bootstrap results,
       the clipping radius and the flags
   * - ``CG_SPEC_Z``, ``BEST_Z``, ``BEST_ZERR``, ``BEST_Z_TYPE``
     - Spectroscopic redshift of the central galaxy, and the best redshift: ``spec_z_boot``, else
       ``cg_spec_z``, else ``photo_z`` (``none`` when none is available)

``MEMBERS``: one row per galaxy with pmem ≥ ``percolation.member_pmin``, plus the centre
candidates:

- ``MEM_MATCH_ID``, ``ID``, ``RA``, ``DEC``; ``Z`` is the cluster's z_λ before the
  correction;
- ``R``: the projected distance to the centre;
- ``P``, ``PFREE``, ``THETA_I``, ``THETA_R`` and ``PMEM`` = P · PFREE · THETA_I · THETA_R;
  ``PCOL`` is redMaPPer's colour-only probability within r_λ;
- ``CHISQ`` at the cluster redshift (with the photo-z filter: ((ZPHOT − z)/s)², and the
  red-sequence χ² is ``CHISQ_RS``); ``REFMAG``, ``REFMAG_ERR``, ``ZRED``, ``ZRED_E``,
  ``ZSPEC``, ``ZPHOT``, ``ZPHOT_STD`` (``ZPHOT_E``), ``FLUX``, ``FLUX_IVAR``;
- blind mode: ``CG`` (the central galaxy) and ``CENT_RANK`` (0–4 for the centre candidates,
  −1 otherwise);
- spectroscopic post-processing: ``VEL`` (rest-frame velocity relative to ``SPEC_Z``, km/s)
  and ``ISMEMBER_SPEC`` (kept by the clipping).
