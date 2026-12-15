import importlib.util
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from decorrelategrids import synthgen as synthgen_mod
from decorrelategrids.synthgen import (
    COPERNICUS_ATTRIBUTION_GLO90,
    COPERNICUS_DISCLAIMER,
    COPERNICUS_PRESETS,
)
from decorrelategrids.synthgen import main as synthgen_main
from decorrelategrids.synthgen import synthgen


def _load_build_sample_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "build_sample.py"
    spec = importlib.util.spec_from_file_location("build_sample", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_fake_copernicus_nc(path: Path) -> Path:
    """Write a small descending-y WGS84 NetCDF DEM fixture."""
    lon = np.linspace(12.8, 13.6, 40)
    lat = np.linspace(46.4, 45.6, 36)  # descending y
    lon2d, lat2d = np.meshgrid(lon, lat)
    elev = 1200.0 * np.exp(-(((lon2d - 13.2) / 0.2) ** 2 + ((lat2d - 46.0) / 0.2) ** 2))
    da = xr.DataArray(
        elev.astype(np.float32),
        dims=("y", "x"),
        coords={"y": ("y", lat), "x": ("x", lon)},
        name="elevation",
        attrs={
            "source": "Copernicus DEM (GLO90)",
            "attribution": COPERNICUS_ATTRIBUTION_GLO90,
            "disclaimer": COPERNICUS_DISCLAIMER,
            "crs": "EPSG:4326",
            "units": "m",
        },
    )
    da.to_netcdf(path, format="NETCDF4")
    return path


def test_geometry_and_coords():
    A, B, gt = synthgen(shape=(24, 30), bounds=(100.0, 400.0, -50.0, 190.0), seed=1)
    assert A.dims == ("y", "x")
    assert B.dims == ("y", "x")
    assert A.shape == (24, 30)
    assert B.shape == (24, 30)
    assert np.allclose(A.x.values, B.x.values)
    assert np.allclose(A.y.values, B.y.values)
    assert np.all(np.diff(A.x.values) > 0)
    assert np.all(np.diff(A.y.values) > 0)
    assert set(gt.data_vars) == {
        "c0",
        "c1",
        "correlated",
        "turbulent",
        "noise",
        "deformation",
        "epsilon",
        "valid_mask",
    }

    A_desc, B_desc, _ = synthgen(shape=(24, 30), descending_y=True, seed=1)
    assert np.all(np.diff(A_desc.y.values) < 0)
    assert np.allclose(B_desc.y.values, A_desc.y.values)


def test_seed_reproducibility():
    A1, B1, gt1 = synthgen(shape=(30, 30), c0="smooth", c1="smooth", turbulent_std=0.2, seed=123)
    A2, B2, gt2 = synthgen(shape=(30, 30), c0="smooth", c1="smooth", turbulent_std=0.2, seed=123)
    A3, B3, _ = synthgen(shape=(30, 30), c0="smooth", c1="smooth", turbulent_std=0.2, seed=456)

    assert np.array_equal(A1.values, A2.values)
    assert np.array_equal(B1.values, B2.values)
    assert np.array_equal(gt1["c1"].values, gt2["c1"].values)
    assert not np.allclose(A1.values, A3.values)


def test_forward_model_algebraic_identity():
    A, B, gt = synthgen(
        shape=(40, 40),
        c0="smooth",
        c1="smooth",
        noise_std=0.15,
        turbulent_std=0.3,
        turbulent_scale=2500.0,
        deformation_source={"type": "mogi", "amplitude": 2.5},
        nan_fraction=0.0,
        seed=7,
    )
    assert np.allclose(gt["correlated"].values, gt["c0"].values + gt["c1"].values * B.values)
    assert np.allclose(
        gt["epsilon"].values,
        gt["turbulent"].values + gt["noise"].values + gt["deformation"].values,
    )
    assert np.allclose(A.values, gt["correlated"].values + gt["epsilon"].values)
    assert np.all(gt["valid_mask"].values)


@pytest.mark.parametrize("terrain_mode", ["gaussian_hills", "fractal"])
def test_terrain_modes(terrain_mode):
    _, B, _ = synthgen(shape=(32, 32), terrain_mode=terrain_mode, relief=1500.0, seed=9)
    assert np.isclose(np.min(B.values), 0.0)
    assert np.isclose(np.max(B.values), 1500.0)


def test_coeff_specs_and_validation():
    A_fn, B_fn, gt_fn = synthgen(
        shape=(20, 25),
        c0=lambda x, y: 0.001 * x,
        c1=np.full((20, 25), 0.02),
        noise_std=0.0,
        seed=3,
    )
    assert np.allclose(gt_fn["c1"].values, 0.02)
    assert np.allclose(A_fn.values, gt_fn["c0"].values + 0.02 * B_fn.values)

    with pytest.raises(ValueError, match="Unsupported string spec"):
        synthgen(c0="invalid")
    with pytest.raises(ValueError, match="shape"):
        synthgen(shape=(20, 20), c1=np.zeros((10, 10)))


def test_turbulence_and_deformation():
    _, _, gt_turb = synthgen(shape=(60, 60), turbulent_std=0.4, turbulent_scale=1500.0, seed=11)
    assert np.isclose(np.std(gt_turb["turbulent"].values), 0.4, atol=1e-6)

    _, _, gt_mogi = synthgen(
        shape=(21, 21),
        bounds=(0.0, 2000.0, 0.0, 2000.0),
        deformation_source={"type": "mogi", "x0": 1000.0, "y0": 1000.0, "scale": 200.0, "amplitude": 4.0},
    )
    assert np.isclose(gt_mogi["deformation"].values[10, 10], 4.0)

    _, _, gt_gauss = synthgen(
        shape=(21, 21),
        bounds=(0.0, 2000.0, 0.0, 2000.0),
        deformation_source={"type": "gaussian", "x0": 1000.0, "y0": 1000.0, "scale": 200.0, "amplitude": -2.5},
    )
    assert np.isclose(gt_gauss["deformation"].values[10, 10], -2.5)


@pytest.mark.parametrize("nan_mode", ["random", "patches", "sea"])
def test_nan_masks(nan_mode):
    A, B, gt = synthgen(
        shape=(40, 40),
        c0=lambda x, y: np.zeros_like(x),
        nan_fraction=0.2,
        nan_mode=nan_mode,
        nan_target="both",
        seed=5,
    )
    if nan_mode != "sea":
        assert np.any(np.isnan(A.values))
        assert np.array_equal(np.isnan(A.values), np.isnan(B.values))
    assert np.array_equal(gt["valid_mask"].values, ~(np.isnan(A.values) | np.isnan(B.values)))

    A_only, B_clean, gt_a = synthgen(shape=(30, 30), nan_fraction=0.25, nan_mode="random", nan_target="A", seed=5)
    assert np.any(np.isnan(A_only.values))
    assert not np.any(np.isnan(B_clean.values))
    assert np.array_equal(gt_a["valid_mask"].values, ~np.isnan(A_only.values))


def test_copernicus_local_dem_and_attribution(tmp_path):
    dem_file = _write_fake_copernicus_nc(tmp_path / "fake_copernicus.nc")
    A, B, gt = synthgen(
        source="copernicus",
        dem_path=dem_file,
        c0="smooth",
        c1="smooth",
        turbulent_std=0.2,
        turbulent_scale=0.08,
        deformation_source={"type": "mogi", "amplitude": 1.5},
        seed=17,
    )
    assert A.shape == (36, 40)
    assert np.all(np.diff(B.y.values) < 0)
    assert B.attrs["attribution"] == COPERNICUS_ATTRIBUTION_GLO90
    assert B.attrs["disclaimer"] == COPERNICUS_DISCLAIMER
    assert A.attrs["attribution"] == COPERNICUS_ATTRIBUTION_GLO90
    assert gt.attrs["disclaimer"] == COPERNICUS_DISCLAIMER

    # Direct file path passed via copernicus_region also loads cleanly
    A2, B2, _ = synthgen(
        source="copernicus",
        copernicus_region=dem_file,
        c0="smooth",
        c1="smooth",
        turbulent_std=0.2,
        turbulent_scale=0.08,
        deformation_source={"type": "mogi", "amplitude": 1.5},
        seed=17,
    )
    assert np.allclose(B2.values, B.values, equal_nan=True)
    assert np.allclose(A2.values, A.values, equal_nan=True)


def test_copernicus_pooch_fetch_mocked(tmp_path, monkeypatch):
    dem_file = _write_fake_copernicus_nc(tmp_path / "cached_preset.nc")
    captured = {}

    def fake_retrieve(url, known_hash, fname, path):
        captured["url"] = url
        captured["known_hash"] = known_hash
        captured["fname"] = fname
        captured["path"] = Path(path)
        return str(dem_file)

    monkeypatch.setitem(
        COPERNICUS_PRESETS,
        "preset",
        {
            **COPERNICUS_PRESETS["preset"],
            "url": "https://example.invalid/copernicus_preset_glo90.nc",
            "known_hash": "sha256:0000",
        },
    )
    monkeypatch.setattr(synthgen_mod.pooch, "retrieve", fake_retrieve)

    A, B, _ = synthgen(source="copernicus", cache_dir=tmp_path / "cache", seed=4)
    assert captured["url"] == "https://example.invalid/copernicus_preset_glo90.nc"
    assert captured["known_hash"] == "sha256:0000"
    assert captured["path"] == tmp_path / "cache"
    assert B.shape == (36, 40)
    assert A.attrs["attribution"] == COPERNICUS_ATTRIBUTION_GLO90


def test_copernicus_unconfigured_preset_raises(monkeypatch):
    monkeypatch.setitem(
        COPERNICUS_PRESETS,
        "preset",
        {**COPERNICUS_PRESETS["preset"], "url": None, "known_hash": None},
    )
    with pytest.raises(RuntimeError, match="build_sample.py"):
        synthgen(source="copernicus")


def test_cli_main(tmp_path):
    rc = synthgen_main(
        [
            "--shape",
            "20",
            "24",
            "--smooth-coeffs",
            "--deformation",
            "--save-truth",
            "--output-dir",
            str(tmp_path),
            "--prefix",
            "demo",
        ]
    )
    assert rc == 0
    A_loaded = xr.load_dataarray(tmp_path / "demo_A.grd")
    B_loaded = xr.load_dataarray(tmp_path / "demo_B.grd")
    truth_loaded = xr.load_dataset(tmp_path / "demo_truth.nc")
    assert A_loaded.shape == (20, 24)
    assert B_loaded.shape == (20, 24)
    assert np.allclose(A_loaded.values, truth_loaded["correlated"].values + truth_loaded["epsilon"].values)


def test_build_sample_tile_urls():
    build_sample = _load_build_sample_module()
    tiles = build_sample.tile_urls_for_bbox(COPERNICUS_PRESETS["preset"]["bbox"], product="glo90")
    assert len(tiles) == 16
    fnames = [fname for fname, _ in tiles]
    assert fnames[0] == "Copernicus_DSM_COG_30_N44_00_E011_00_DEM.tif"
    assert fnames[-1] == "Copernicus_DSM_COG_30_N47_00_E014_00_DEM.tif"
    assert "Copernicus_DSM_COG_30_N46_00_E013_00_DEM.tif" in fnames

    sw_tiles = build_sample.tile_urls_for_bbox((-16.8, -2.2, -16.1, -1.8), product="glo30")
    assert sw_tiles == [
        (
            "Copernicus_DSM_COG_10_S03_00_W017_00_DEM.tif",
            "https://copernicus-dem-30m.s3.amazonaws.com/"
            "Copernicus_DSM_COG_10_S03_00_W017_00_DEM/"
            "Copernicus_DSM_COG_10_S03_00_W017_00_DEM.tif",
        ),
        (
            "Copernicus_DSM_COG_10_S02_00_W017_00_DEM.tif",
            "https://copernicus-dem-30m.s3.amazonaws.com/"
            "Copernicus_DSM_COG_10_S02_00_W017_00_DEM/"
            "Copernicus_DSM_COG_10_S02_00_W017_00_DEM.tif",
        ),
    ]
