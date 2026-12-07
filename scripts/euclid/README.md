# Euclid Q1 with the Euclid bands alone

These scripts take the Euclid Q1 catalogue and public spectroscopic and cluster catalogues, and produce the galaxy tables, the calibration inputs and the checks of the documentation page *Euclid Q1: clusters with VIS, Y, J and H* (`docs/euclid_q1.rst`).
They read and write under `$EUCLID_Q1` (default `~/data/Euclid/Q1`).
Run them from the repository root, in the order of the table.

| Script | Input | Output |
|---|---|---|
| `q1_download.py FIELD` | ESA archive, table `q1.mer_catalogue` | `mer_euclid_only/<FIELD>/strip_*.fits` |
| `q1_to_rema.py FIELD [--specz FILE]` | the strips | `rema_galaxies/<FIELD>_templfit_y.fits` |
| `specz_archives.py --box ...` | VizieR, ESO catalogue archive | `specz/specz_<FIELD>_v2.fits` |
| `specz_desi.py --box ... --out FILE` | DESI DR1 at the NOIRLab Astro Data Lab | the same columns, for EDF-N |
| `collect_clusters.py` | public cluster catalogues | `clusters/clusters_<FIELD>.fits` |
| `specz_cluster_seeds.py --field FIELD` | the two tables above | `specz/specz_<FIELD>_calibseeds.fits` |
| `scan_known.py` | a calibration, a galaxy table, the targets | λ and z_λ at the known clusters |
| `blind_qa.py` | a blind catalogue, the known clusters | distributions and matches |
| `dr11_compare.py` | a blind catalogue, the DR11 south catalogue | match fractions and richness ratios |

`euclid.yaml` is the configuration of `rema calibrate`, and `colors_ezgal_euclid_visyjh_zf3.fits` its starting template.
