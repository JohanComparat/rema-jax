Python API
==========

The modules below are those most used in scripts, grouped by stage.
Their functions work on plain dicts of NumPy arrays (tables) or on JAX pytrees (models).
The command-line interface (``rema.cli``) is a thin layer over them.

Run modes
---------

.. automodule:: rema.modes.common
   :members: Region

.. automodule:: rema.modes.blind
   :members: run_blind, select_seeds, percolate, consolidate

.. automodule:: rema.modes.scan
   :members: run_scan

.. automodule:: rema.modes.positions
   :members: scan_positions, join_to_input, group_positions, data_box

.. automodule:: rema.modes.grid_lambda
   :members: level_offsets, level_pixels, grid_points, grid_zsteps, run_grid

.. automodule:: rema.modes.specpost
   :members: process, clip_velocity_batch, bootstrap_clip

.. automodule:: rema.modes.remeasure
   :members: Centres, centres_from_catalog, MemberPfree, remeasure, remeasure_cosmologies,
             cosmology_grid, response_jvp, response_fd, galaxies_near, write_remeasure,
             read_remeasure

Inputs and calibration
----------------------

.. automodule:: rema.config
   :members: RemaConfig, CosmologyConfig, PhotozConfig, PscdConfig, NullConfig,
             parse_cosmology_overrides, apply_overrides

.. automodule:: rema.calibration
   :members: Calibration, ZlambdaCorrection

.. automodule:: rema.io.legacy
   :members: ingest, ingest_sweep, ingest_sweeps, read_galaxies, galaxy_counts, survey_hash

.. automodule:: rema.io.tables
   :members: read_table, write_table, table_hdu, write_fits, write_catalog, read_catalog

.. automodule:: rema.sky.maps
   :members: Footprint, build_footprint, read_randoms, index_randoms, read_randoms_index,
             randoms_index_files, sigma_flux_from_depth

.. automodule:: rema.sky.regions
   :members: Box, BoxUnion, sweep_box, sweep_union, sweeps_overlapping, bounding_box, intersect,
             sky_header, sky_from_header

Large runs
----------

.. automodule:: rema.pipeline
   :members: plan_regions, write_plan, read_plan, plan_boxes, required_buffer, uncovered_tiles,
             calib_suggest, region_status, merge_regions, close_pairs, edge_profile

.. automodule:: rema.calib.driver
   :members: calibrate_region, calibrate_wcen

The steps that ``calibrate_region`` chains: the initial model, the fit of the red-sequence nodes,
the zred and z_λ corrections, and the wcen fit.

.. automodule:: rema.calib.init
   :members: observed_colours, initial_model

.. automodule:: rema.calib.fit
   :members: fit_redsequence, update_pivot

.. automodule:: rema.calib.corrections
   :members: fit_zred_correction, fit_zlambda_correction, fit_zred_uncorr

.. automodule:: rema.calib.wcen
   :members: select_training, fit_lnw, fit_lnw_cen, fit_central_mag

.. automodule:: rema.calib.plots
   :members: plot_redsequence, plot_zlambda

Kernels
-------

.. automodule:: rema.core.richness
   :members: Neighbors, Stage, RadialQuad, Richness, richness

.. automodule:: rema.core.zlambda
   :members: ZLambda, zlambda

.. automodule:: rema.core.centering
   :members: Centering, WcenModel, center_bcg, center_wcen, lncglike

.. automodule:: rema.core.zred
   :members: compute_zred

.. automodule:: rema.model.redsequence
   :members: RSModel, ZredCorrection

.. automodule:: rema.model.splines
   :members: NaturalSpline

.. automodule:: rema.model.likelihood
   :members: chisq, chisq_lupt, chisq_mag

.. automodule:: rema.model.profiles
   :members: nfw_sigma, theta_r, schechter, lumnorm, theta_i, MStar

.. automodule:: rema.core.context
   :members: FilterModel

.. automodule:: rema.core.maskcorr
   :members: footprint_completeness, radial_completeness, selection_completeness, member_mag_limit

.. automodule:: rema.sky.neighbors
   :members: NeighborIndex, Padded

.. automodule:: rema.sky.healpix
   :members: ang2pix_nest, ang2pix_nest_np, pix_area_deg2

.. automodule:: rema.validate.mocks
   :members: mock_field, mock_cluster, mock_template_cluster, GaussianPhotoz, concat

Photo-z cluster finding
-----------------------

The photo-z filter and photo-z space cluster detection (PSCD) are described in
:doc:`photoz_finders`.

.. automodule:: rema.model.photoz
   :members: photoz_sigma, err_scale, photoz_valid

.. automodule:: rema.model.background
   :members: build_photoz_bkg, ZredBkg

.. automodule:: rema.validate.photoz
   :members: fit_err_scale, yaml_overlay

.. automodule:: rema.validate.null
   :members: null_shuffle

.. automodule:: rema.validate.compare
   :members: match_physical, null_threshold

.. automodule:: rema.pscd

.. automodule:: rema.pscd.model
   :members: Template, WidthTable, MagIntegrals

.. automodule:: rema.pscd.grid
   :members: Grid, gnomonic, inverse_gnomonic, paint, convolve

.. automodule:: rema.pscd.detect
   :members: build_cube, extract, amplitude, memberships, clean

.. automodule:: rema.pscd.run
   :members: run_pscd

Cluster abundance and cosmology
-------------------------------

The response of the counts to cosmology and their likelihood are described in
:doc:`cosmology_sensitivity`.

.. automodule:: rema.abundance.response
   :members: ResponseTable, delta_lnlam, delta_z, from_remeasure

.. automodule:: rema.abundance.area
   :members: ZvlimMap, zvlim_of

.. automodule:: rema.abundance.data
   :members: DataVector, build_data_vector

.. automodule:: rema.abundance.mor
   :members: MassRichness, mean_lnlam, var_lnlam, p_bins, mcclintock_lnm, mcclintock_cov

.. automodule:: rema.abundance.counts
   :members: CountsSetup, CountsModel, cosmology

.. automodule:: rema.abundance.covariance
   :members: sigma2_b_slabs, counts_covariance

.. automodule:: rema.abundance.likelihood
   :members: Likelihood, WLData

.. automodule:: rema.abundance.fisher
   :members: jacobians, fisher, constraints, shift

.. automodule:: rema.abundance.sampling
   :members: map_fit, laplace, nuts

Cluster randoms
---------------

See :doc:`cluster_randoms`.

.. automodule:: rema.randoms.samples
   :members: SampleSpec, select_sources, make_copies, place, build_sample

.. automodule:: rema.randoms.domain
   :members: RunDomain

.. automodule:: rema.randoms.vlim
   :members: zvlim_map_from_footprint, depth_mag, domain_fraction, count_randoms, annotate

.. automodule:: rema.randoms.aperture
   :members: aperture_values, aperture_model, footprint_map

.. automodule:: rema.randoms.generate
   :members: PositionPool, generate, iter_survey_randoms

.. automodule:: rema.randoms.weigh
   :members: copy_weights, detection_q, effective_area

.. automodule:: rema.randoms.selection.base
   :members: ExternalSelection, NoSelection, get_selection, register, eddington_average

.. automodule:: rema.randoms.qa
   :members: ratio_vs, sample_qa

.. automodule:: rema.randoms.external
   :members: join_scan, read_original, JOIN_COLUMNS

.. automodule:: rema.randoms.selection.act
   :members: ACTDR6Selection

.. automodule:: rema.randoms.selection.spt
   :members: SPTSelection

.. automodule:: rema.randoms.selection.psz2
   :members: PSZ2Selection

.. automodule:: rema.randoms.selection.erass1
   :members: ERASS1ApproxSelection, fit_detection_model, HealpixColumn, theta500_arcmin

.. automodule:: rema.randoms.selection.carmaps
   :members: images_to_sparsemap, image_to_pixels

.. automodule:: rema.randoms.config
   :members: RandomsConfig, VlimConfig, GenerateConfig

.. automodule:: rema.randoms.products
   :members: write_copies, read_copies, write_sample, provenance

Model tables
------------

.. automodule:: rema.model.cosmo
   :members: CosmoTable

.. automodule:: rema.model.sps
   :members: SSPGrid, Bandpass, exponential_weights, csp_fnu, ab_mag_10pc, lookback_time,
             passive_mags

.. automodule:: rema.data.build
   :members: build_all, build_mstar_redmapper, build_mstar_des_z03, build_bc03_tables,
             build_ezgal_tables, passive_population_mags, FilterSet, FILTER_SETS, fetch, compare
