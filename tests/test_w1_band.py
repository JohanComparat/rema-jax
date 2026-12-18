"""WISE W1 as a fifth band (g, r, i, z, W1 with z as reference): footprint from the randoms,
sweep ingestion, colour chi^2, and zred above z = 0.9 on mock red-sequence galaxies."""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

from rema.config import RemaConfig
from rema.core.zred import ZredGrid, compute_zred
from rema.io import legacy as L
from rema.io.tables import read_header, write_table
from rema.model.cosmo import CosmoTable
from rema.model.likelihood import chisq
from rema.model.profiles import MStar
from rema.model.redsequence import RSModel
from rema.sky.maps import (_randoms_columns, build_footprint, depth_ivar_from_mag, good_randoms,
                           sigma_flux_from_depth)
from rema.sky.regions import Box, sweep_box
from rema.validate import mocks

BANDS5 = ("g", "r", "i", "z", "w1")
DEPTH5 = np.array([24.65, 24.29, 23.83, 23.40, 21.70])      # 5-sigma depths of the DR11 strip
CFG5 = RemaConfig().replace(survey={"bands": BANDS5})


def _randoms(rng, n=200_000, box=Box(10.0, 12.0, -1.0, 1.0)):
    """Randoms with the DR11 columns: NOBS and GALDEPTH in griz, PSFDEPTH only in W1."""
    ra = rng.uniform(box.ra_min, box.ra_max, n)
    dec = rng.uniform(box.dec_min, box.dec_max, n)
    r = {"RA": ra, "DEC": dec, "MASKBITS": np.zeros(n, np.int32), "EBV": np.full(n, 0.05, np.float32)}
    for b, d in zip("GRIZ", DEPTH5):
        r[f"NOBS_{b}"] = np.full(n, 3, np.int16)
        r[f"GALDEPTH_{b}"] = np.full(n, depth_ivar_from_mag(d), np.float32)
    r["PSFDEPTH_W1"] = np.full(n, depth_ivar_from_mag(DEPTH5[4]), np.float32)
    return r, box


def test_footprint_with_w1(rng):
    r, box = _randoms(rng)
    assert _randoms_columns(CFG5) == ["RA", "DEC", "MASKBITS", "EBV", "NOBS_G", "NOBS_R", "NOBS_I",
                                      "NOBS_Z", "GALDEPTH_G", "GALDEPTH_R", "GALDEPTH_I",
                                      "GALDEPTH_Z", "PSFDEPTH_W1"]
    # No W1 coverage (PSFDEPTH_W1 = 0) west of RA 10.5, and one random with a NaN depth.
    r["PSFDEPTH_W1"][r["RA"] < 10.5] = 0.0
    r["PSFDEPTH_W1"][np.argmax(r["RA"])] = np.nan
    good = good_randoms(r, CFG5)
    np.testing.assert_array_equal(good[:-1][r["RA"][:-1] < 10.5], False)
    assert good.sum() == np.sum(r["RA"] >= 10.5) - 1
    assert good_randoms(r, RemaConfig()).all()                # griz: W1 is not looked at
    cfg = CFG5.replace(mask={"nside_fine": 256})
    fp = build_footprint(r, cfg, box=box, density=r["RA"].size / box.area_deg2())
    assert fp.bands == ("G", "R", "I", "Z", "W1")
    assert fp.area_deg2() == pytest.approx(0.75 * box.area_deg2(), rel=0.02)
    # Dereddened with the W1 coefficient: 0.184 E(B-V), against 1.211 in z.
    sig_w1 = sigma_flux_from_depth(depth_ivar_from_mag(DEPTH5[4]), 0.05, "w1")
    assert sig_w1 == pytest.approx(10 ** (-0.4 * (DEPTH5[4] - 22.5)) / 5 * 10 ** (0.4 * 0.184 * 0.05), rel=1e-6)
    np.testing.assert_allclose(fp.fine.values["SIGF_W1"], sig_w1, rtol=1e-5)
    np.testing.assert_allclose(fp.fine.values["SIGF_Z"],
                               sigma_flux_from_depth(depth_ivar_from_mag(DEPTH5[3]), 0.05, "z"), rtol=1e-5)


def test_ingest_sweep_with_w1(tmp_path):
    rng = np.random.default_rng(5)
    name, n = "sweep-010m005-015p000.fits", 40
    box = sweep_box(name)
    zmag = rng.uniform(18.0, 21.0, n)
    cols = {"RELEASE": np.full(n, 10000, np.int16), "BRICKID": rng.integers(1, 400_000, n).astype(np.int32),
            "OBJID": np.arange(n, dtype=np.int32), "RA": rng.uniform(box.ra_min, box.ra_max, n),
            "DEC": rng.uniform(box.dec_min, box.dec_max, n), "TYPE": np.full(n, "DEV", dtype="S3"),
            "EBV": np.full(n, 0.05, np.float32), "MASKBITS": np.zeros(n, np.int16),
            "FITBITS": np.zeros(n, np.int16)}
    colour = {"G": 2.5, "R": 1.5, "I": 0.6, "Z": 0.0, "W1": -1.7}        # m_b - m_z
    for k, b in enumerate(("G", "R", "I", "Z", "W1")):
        mw = np.full(n, 0.80 + 0.04 * k, np.float32)
        cols[f"FLUX_{b}"] = (10 ** (-0.4 * (zmag + colour[b] - 22.5)) * mw).astype(np.float32)
        cols[f"FLUX_IVAR_{b}"] = np.full(n, 400.0, np.float32)
        cols[f"MW_TRANSMISSION_{b}"] = mw
        cols[f"NOBS_{b}"] = np.full(n, 3, np.int16)
    cols["NOBS_W1"][0] = 0                       # no W1 coverage
    cols["FLUX_W1"][1] = -0.5                    # a negative forced flux is kept
    cols["MASKBITS"][2] = 1 << 8                 # WISEM1: kept by default, rejected with bit 8
    path = write_table(tmp_path / "sweep" / "11.0" / name, cols)
    t = L.ingest_sweep(path, CFG5, pz=None)
    keep = np.arange(1, n)
    np.testing.assert_array_equal(t["ID"], L.ls_id(cols["RELEASE"], cols["BRICKID"], cols["OBJID"])[keep])
    assert t["FLUX"].shape == (n - 1, 5)
    mw = cols["MW_TRANSMISSION_W1"][keep]
    np.testing.assert_allclose(t["FLUX"][:, 4], cols["FLUX_W1"][keep] / mw, rtol=1e-6)
    np.testing.assert_allclose(t["FLUX_IVAR"][:, 4], 400.0 * mw**2, rtol=1e-6)
    assert t["FLUX"][0, 4] < 0
    # The reference band stays z.
    np.testing.assert_allclose(t["REFMAG"], 22.5 - 2.5 * np.log10(t["FLUX"][:, 3]), atol=1e-4)
    reject = CFG5.survey.maskbits_reject + (8,)
    cfg8 = CFG5.replace(survey={"maskbits_reject": reject})
    assert len(L.ingest_sweep(path, cfg8, pz=None)["ID"]) == n - 2
    # The galaxy tables of the two band sets cannot be mixed.
    assert L.survey_hash(CFG5) != L.survey_hash(RemaConfig())
    out = L.ingest_sweeps([path], tmp_path / "gal", CFG5, require_pz=False)
    assert read_header(out[0])["BANDS"] == "g,r,i,z,w1"
    with pytest.raises(ValueError, match="SURVHASH"):
        L.read_galaxies(tmp_path / "gal", box, RemaConfig())


def _model5(zrange=(0.05, 1.45), sigma_zw1=0.12):
    """Template model in g, r, i, z, W1 with a wider z-W1 scatter, and its griz part."""
    rs5 = RSModel.from_template(bands=BANDS5, ref_band="z", zrange=zrange)
    ls = np.array(rs5.log_sigma)
    ls[:, 3] = np.log(sigma_zw1)
    rs5 = dataclasses.replace(rs5, log_sigma=jnp.asarray(ls))
    rs4 = RSModel.from_template(bands=BANDS5[:4], ref_band="z", zrange=zrange)
    return rs5, rs4


def test_chisq_with_the_reference_band_in_the_middle():
    rng = np.random.default_rng(8)
    rs5, _ = _model5()
    assert (rs5.nband, rs5.ncol, rs5.iref) == (5, 4, 3)
    T, others = rs5.band_offsets_matrix()
    assert others == [0, 1, 2, 4]
    np.testing.assert_array_equal(T[3], [0.0, 0.0, 0.0, -1.0])          # m_W1 - m_z = -(z - W1)
    n = 4000
    z = np.full(n, 0.6)
    refmag = rng.uniform(18.5, 20.0, n)
    mags = mocks.red_sequence_mags(rng, rs5, z, refmag)
    # z - W1 of the mock follows the model colour and its scatter.
    zw1 = mags[:, 3] - mags[:, 4]
    at = rs5.at(jnp.asarray(z, jnp.float32))
    assert np.mean(zw1) == pytest.approx(float(at.mean[0, 3]), abs=0.01)
    assert np.std(zw1) == pytest.approx(0.12, rel=0.05)
    flux, ivar = mocks.noisy_fluxes(rng, mags, DEPTH5)
    for mode in ("lupt", "mag"):
        c, _ = chisq(jnp.asarray(flux), jnp.asarray(ivar), at, rs5.iref, mode)
        assert 3.0 < np.mean(np.asarray(c)) < 4.5                       # four colours
    # A galaxy 0.5 mag too bright in W1 only: chi^2 ~ (0.5 / 0.12)^2.
    bad = mags.copy()
    bad[:, 4] -= 0.5
    fb, ib = mocks.noisy_fluxes(rng, bad, DEPTH5)
    c, _ = chisq(jnp.asarray(fb), jnp.asarray(ib), at, rs5.iref, "lupt")
    assert np.median(np.asarray(c)) > 15.0


@pytest.mark.parametrize("ztrue", [1.0, 1.2, 1.3])
def test_zred_above_09_needs_w1(ztrue):
    """Mock red-sequence galaxies brighter than m*: zred is recovered with W1; in griz it has more
    outliers at z = 1.0 and fails at z >= 1.2."""
    rng = np.random.default_rng(int(100 * ztrue))
    zrange = (0.05, 1.4)
    rs5, rs4 = _model5()
    ms, cosmo = MStar("des_z03"), CosmoTable.create()
    n = 3000
    refmag = float(ms(ztrue)) + rng.uniform(-1.0, 0.0, n)
    mags = mocks.red_sequence_mags(rng, rs5, np.full(n, ztrue), refmag)
    flux, ivar = mocks.noisy_fluxes(rng, mags, DEPTH5)
    res = {}
    for name, rs, sl in (("grizw1", rs5, slice(0, 5)), ("griz", rs4, slice(0, 4))):
        grid = ZredGrid.create(rs, ms, cosmo, zrange)
        r = compute_zred(flux[:, sl], ivar[:, sl], grid, rs.iref)
        ok = r.zred > 0
        assert ok.mean() > 0.99
        dz = r.zred[ok] - ztrue
        res[name] = (np.median(dz), 1.4826 * np.median(np.abs(dz - np.median(dz))),
                     np.mean(np.abs(dz) > 0.15))
    bias, nmad, out = res["grizw1"]
    assert abs(bias) < 0.03 and nmad < 0.08 and out < 0.10
    out4 = res["griz"][2]
    assert out4 > out
    if ztrue >= 1.2:
        assert out4 > 0.25
