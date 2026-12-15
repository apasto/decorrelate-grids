#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Synthetic and Copernicus-DEM-backed test data generator for decorrelate-grids.
"""
import argparse
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pooch
import xarray as xr
from scipy.ndimage import gaussian_filter

COPERNICUS_ATTRIBUTION_GLO30 = (
    "Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and "
    "© Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS "
    "by the European Union and ESA; all rights reserved."
)
COPERNICUS_ATTRIBUTION_GLO90 = (
    "Produced using Copernicus WorldDEM-90 © DLR e.V. 2010-2014 and "
    "© Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS "
    "by the European Union and ESA; all rights reserved."
)
COPERNICUS_DISCLAIMER = (
    "The organisations in charge of the Copernicus programme by law or by "
    "delegation do not incur any liability for any use of the Copernicus "
    "WorldDEM-30 or WorldDEM-90."
)

COPERNICUS_PRESETS = {
    "preset": {
        "bbox": (11.4, 44.8, 15.0, 47.2),
        "center": (13.2, 46.0),
        "product": "glo90",
        "fname": "copernicus_preset_glo90.nc",
        "url": None,
        "known_hash": None,
        "description": (
            "Full Sentinel-1 IW slice/frame footprint centered on N46.0, E13.2 "
            "(NE Italy / Alps / northern Adriatic) from Copernicus DEM GLO-90."
        ),
    }
}


def copernicus_metadata(product: str = "glo90") -> dict[str, str]:
    """Return mandatory Copernicus WorldDEM attribution and disclaimer metadata."""
    normalized = product.lower()
    if normalized == "glo30":
        attribution = COPERNICUS_ATTRIBUTION_GLO30
    elif normalized == "glo90":
        attribution = COPERNICUS_ATTRIBUTION_GLO90
    else:
        raise ValueError(f"Unsupported Copernicus product {product!r}; expected 'glo30' or 'glo90'.")
    return {
        "source": f"Copernicus DEM ({normalized.upper()})",
        "attribution": attribution,
        "disclaimer": COPERNICUS_DISCLAIMER,
    }


def _validate_dem_dataarray(da: xr.DataArray) -> xr.DataArray:
    """Validate that a loaded DEM is 2D with uniform ('y', 'x') coordinates."""
    if da.ndim != 2:
        raise ValueError(f"Expected 2D DEM DataArray, got shape {da.shape} with dims {da.dims}.")
    if set(da.dims) != {"y", "x"}:
        raise ValueError(f"Expected dimensions ('y', 'x'), got {da.dims}.")
    if da.dims != ("y", "x"):
        da = da.transpose("y", "x")

    dx = np.diff(da.x.values.astype(float))
    dy = np.diff(da.y.values.astype(float))
    if dx.size == 0 or dy.size == 0:
        raise ValueError("DEM grid must contain at least 2 nodes along both 'x' and 'y'.")
    if not np.allclose(dx, dx[0]) or np.isclose(dx[0], 0.0):
        raise ValueError("DEM 'x' coordinates must be uniformly spaced and non-zero.")
    if not np.allclose(dy, dy[0]) or np.isclose(dy[0], 0.0):
        raise ValueError("DEM 'y' coordinates must be uniformly spaced and non-zero.")

    return da.astype(np.float64)


def fetch_copernicus_sample(
    region: str | Path = "preset",
    cache_dir: str | Path | None = None,
    dem_path: str | Path | None = None,
) -> xr.DataArray:
    """
    Load a curated Copernicus DEM NetCDF crop via local path or pooch cache.

    Attribution
    -----------
    Produced using Copernicus WorldDEM-30 / WorldDEM-90 © DLR e.V. 2010-2014
    and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by
    the European Union and ESA; all rights reserved.
    """
    if dem_path is not None:
        local_path = Path(dem_path)
        if not local_path.exists():
            raise FileNotFoundError(f"DEM file not found: {local_path}")
        da = _validate_dem_dataarray(xr.load_dataarray(local_path))
        if "attribution" not in da.attrs:
            da.attrs.update(copernicus_metadata("glo90"))
        return da

    if isinstance(region, Path) or (
        isinstance(region, str) and Path(region).suffix in {".nc", ".grd"} and Path(region).exists()
    ):
        da = _validate_dem_dataarray(xr.load_dataarray(Path(region)))
        if "attribution" not in da.attrs:
            da.attrs.update(copernicus_metadata("glo90"))
        return da

    if region not in COPERNICUS_PRESETS:
        available = ", ".join(sorted(COPERNICUS_PRESETS))
        raise ValueError(f"Unknown Copernicus preset {region!r}. Available presets: {available}.")

    preset = COPERNICUS_PRESETS[region]
    if not preset["url"]:
        raise RuntimeError(
            f"Remote URL for Copernicus preset {region!r} is not configured yet. "
            "Generate a local NetCDF crop with scripts/build_sample.py and pass "
            "dem_path='/path/to/copernicus_preset_glo90.nc'."
        )

    target_dir = Path(cache_dir) if cache_dir is not None else pooch.os_cache("decorrelategrids")
    retrieved = pooch.retrieve(
        url=preset["url"],
        known_hash=preset["known_hash"],
        fname=preset["fname"],
        path=target_dir,
    )
    da = _validate_dem_dataarray(xr.load_dataarray(retrieved))
    meta = copernicus_metadata(preset.get("product", "glo90"))
    for k, v in meta.items():
        da.attrs.setdefault(k, v)
    return da


def _make_synthetic_coords(
    shape: tuple[int, int],
    bounds: tuple[float, float, float, float],
    descending_y: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Create 1D coordinate vectors (x, y) for a synthetic grid."""
    if len(shape) != 2 or shape[0] < 2 or shape[1] < 2:
        raise ValueError(f"shape must be two integers >= 2, got {shape}.")
    if len(bounds) != 4:
        raise ValueError(f"bounds must be (xmin, xmax, ymin, ymax), got {bounds}.")
    xmin, xmax, ymin, ymax = (float(v) for v in bounds)
    if xmin >= xmax or ymin >= ymax:
        raise ValueError(f"Invalid bounds {bounds}: require xmin < xmax and ymin < ymax.")

    ny, nx = int(shape[0]), int(shape[1])
    x = np.linspace(xmin, xmax, nx, dtype=np.float64)
    y = np.linspace(ymax, ymin, ny, dtype=np.float64) if descending_y else np.linspace(ymin, ymax, ny, dtype=np.float64)
    return x, y


def _generate_synthetic_terrain(
    x: np.ndarray,
    y: np.ndarray,
    terrain_mode: str,
    relief: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate procedural 2D topography over coordinates (x, y)."""
    if relief < 0:
        raise ValueError(f"relief must be non-negative, got {relief}.")

    ny, nx = y.size, x.size
    if terrain_mode == "gaussian_hills":
        x_norm = (x - x.min()) / (x.max() - x.min())
        y_norm = (y - y.min()) / (y.max() - y.min())
        xn, yn = np.meshgrid(x_norm, y_norm)

        z = 0.25 * (xn + 0.5 * yn)
        n_peaks = 6
        for idx in range(n_peaks):
            cx = rng.uniform(0.15, 0.85)
            cy = rng.uniform(0.15, 0.85)
            sx = rng.uniform(0.08, 0.28)
            sy = rng.uniform(0.08, 0.28)
            amp = rng.uniform(0.4, 1.0) * (1.2 if idx == 0 else 1.0)
            z += amp * np.exp(-0.5 * (((xn - cx) / sx) ** 2 + ((yn - cy) / sy) ** 2))
    elif terrain_mode == "fractal":
        white = rng.standard_normal((ny, nx))
        ky = np.fft.fftfreq(ny)[:, None]
        kx = np.fft.fftfreq(nx)[None, :]
        k2 = kx**2 + ky**2
        with np.errstate(divide="ignore"):
            spectrum = np.where(k2 > 0.0, k2 ** (-1.1), 0.0)
        z = np.fft.ifft2(np.fft.fft2(white) * spectrum).real
    else:
        raise ValueError(
            f"Unknown terrain_mode {terrain_mode!r}; expected 'gaussian_hills' or 'fractal'."
        )

    z_min, z_max = float(np.min(z)), float(np.max(z))
    if np.isclose(z_max, z_min):
        return np.zeros((ny, nx), dtype=np.float64)
    return (z - z_min) / (z_max - z_min) * float(relief)


def _resolve_coeff_field(
    spec: float | int | str | Callable | np.ndarray,
    x2d: np.ndarray,
    y2d: np.ndarray,
    rng: np.random.Generator,
    kind: str,
) -> np.ndarray:
    """Resolve constant, 'smooth', callable, or array coefficient specification."""
    if isinstance(spec, (int, float, np.number)):
        return np.full(x2d.shape, float(spec), dtype=np.float64)

    if isinstance(spec, str):
        if spec != "smooth":
            raise ValueError(f"Unsupported string spec {spec!r} for {kind}; expected 'smooth'.")
        x_span = float(x2d.max() - x2d.min())
        y_span = float(y2d.max() - y2d.min())
        xn = (x2d - x2d.min()) / x_span
        yn = (y2d - y2d.min()) / y_span
        phi_x = rng.uniform(0.0, 2.0 * np.pi)
        phi_y = rng.uniform(0.0, 2.0 * np.pi)
        smooth_unit = 0.6 * np.sin(np.pi * xn + phi_x) * np.cos(np.pi * yn + phi_y) + 0.4 * np.cos(
            2.0 * np.pi * (0.5 * xn - 0.3 * yn) + phi_x
        )
        if kind == "c0":
            return 1.0 * smooth_unit
        return 0.005 + 0.002 * smooth_unit

    if callable(spec):
        arr = np.asarray(spec(x2d, y2d), dtype=np.float64)
        if arr.shape != x2d.shape:
            raise ValueError(f"Callable {kind} returned shape {arr.shape}, expected {x2d.shape}.")
        return arr

    arr = np.asarray(spec, dtype=np.float64)
    if arr.shape != x2d.shape:
        raise ValueError(f"Array {kind} has shape {arr.shape}, expected {x2d.shape}.")
    return arr


def _generate_turbulence(
    shape: tuple[int, int],
    dx: float,
    dy: float,
    x_span: float,
    y_span: float,
    turbulent_std: float,
    turbulent_scale: float | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate spatially correlated Gaussian-filtered turbulent phase noise."""
    if turbulent_std < 0:
        raise ValueError(f"turbulent_std must be non-negative, got {turbulent_std}.")
    if turbulent_scale is not None and turbulent_scale <= 0:
        raise ValueError(f"turbulent_scale must be positive, got {turbulent_scale}.")
    if turbulent_std == 0.0:
        return np.zeros(shape, dtype=np.float64)

    scale = turbulent_scale if turbulent_scale is not None else 0.1 * min(x_span, y_span)
    sigma_y = scale / abs(dy)
    sigma_x = scale / abs(dx)
    raw = rng.standard_normal(shape)
    filtered = gaussian_filter(raw, sigma=(sigma_y, sigma_x), mode="reflect")
    filtered -= np.mean(filtered)
    std = float(np.std(filtered))
    if np.isclose(std, 0.0):
        return np.zeros(shape, dtype=np.float64)
    return filtered / std * float(turbulent_std)


def _generate_deformation(
    x2d: np.ndarray,
    y2d: np.ndarray,
    deformation_source: dict | None,
) -> np.ndarray:
    """Generate an optional local non-topographic deformation phase anomaly."""
    if deformation_source is None:
        return np.zeros(x2d.shape, dtype=np.float64)
    if not isinstance(deformation_source, dict):
        raise TypeError("deformation_source must be a dict or None.")

    kind = deformation_source.get("type", "mogi")
    x0 = float(deformation_source.get("x0", 0.5 * (x2d.min() + x2d.max())))
    y0 = float(deformation_source.get("y0", 0.5 * (y2d.min() + y2d.max())))
    x_span = float(x2d.max() - x2d.min())
    y_span = float(y2d.max() - y2d.min())
    scale = float(deformation_source.get("scale", 0.1 * min(x_span, y_span)))
    amplitude = float(deformation_source.get("amplitude", 3.0))
    if scale <= 0:
        raise ValueError(f"deformation_source['scale'] must be positive, got {scale}.")

    r2 = (x2d - x0) ** 2 + (y2d - y0) ** 2
    if kind == "mogi":
        return amplitude * (1.0 + r2 / (scale**2)) ** (-1.5)
    if kind == "gaussian":
        return amplitude * np.exp(-0.5 * r2 / (scale**2))
    raise ValueError(f"Unknown deformation_source['type'] {kind!r}; expected 'mogi' or 'gaussian'.")


def _build_single_mask(
    shape: tuple[int, int],
    b_vals: np.ndarray,
    nan_fraction: float,
    nan_mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build a 2D boolean mask where True marks nodes to be set to NaN."""
    if nan_fraction == 0.0 and nan_mode != "sea":
        return np.zeros(shape, dtype=bool)
    if nan_mode == "random":
        return rng.random(shape) < nan_fraction
    if nan_mode == "patches":
        field = gaussian_filter(rng.standard_normal(shape), sigma=max(2.0, min(shape) / 15.0), mode="reflect")
        threshold = np.quantile(field, nan_fraction)
        return field <= threshold
    if nan_mode == "sea":
        return b_vals <= 0.0
    raise ValueError(f"Unknown nan_mode {nan_mode!r}; expected 'random', 'patches', or 'sea'.")


def _apply_nan_masks(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    nan_fraction: float,
    nan_mode: str,
    nan_target: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply NaN masks to A and/or B according to nan_mode and nan_target."""
    if not (0.0 <= nan_fraction < 1.0):
        raise ValueError(f"nan_fraction must be in [0.0, 1.0), got {nan_fraction}.")
    if nan_target not in {"both", "A", "B", "independent"}:
        raise ValueError(
            f"Unknown nan_target {nan_target!r}; expected 'both', 'A', 'B', or 'independent'."
        )

    a_out = a_vals.copy()
    b_out = b_vals.copy()
    if nan_fraction == 0.0 and nan_mode != "sea":
        return a_out, b_out

    mask_1 = _build_single_mask(a_vals.shape, b_vals, nan_fraction, nan_mode, rng)
    if nan_target == "both":
        a_out[mask_1] = np.nan
        b_out[mask_1] = np.nan
    elif nan_target == "A":
        a_out[mask_1] = np.nan
    elif nan_target == "B":
        b_out[mask_1] = np.nan
    else:  # independent
        mask_2 = _build_single_mask(a_vals.shape, b_vals, nan_fraction, nan_mode, rng)
        a_out[mask_1] = np.nan
        b_out[mask_2] = np.nan
    return a_out, b_out


def synthgen(
    source: str = "synthetic",
    shape: tuple[int, int] = (300, 300),
    bounds: tuple[float, float, float, float] = (0.0, 30000.0, 0.0, 30000.0),
    descending_y: bool = False,
    terrain_mode: str = "gaussian_hills",
    relief: float = 2000.0,
    c0: float | int | str | Callable | np.ndarray = 0.0,
    c1: float | int | str | Callable | np.ndarray = 0.005,
    noise_std: float = 0.1,
    turbulent_std: float = 0.0,
    turbulent_scale: float | None = None,
    deformation_source: dict | None = None,
    nan_fraction: float = 0.0,
    nan_mode: str = "random",
    nan_target: str = "both",
    seed: int | None = None,
    copernicus_region: str | Path = "preset",
    cache_dir: str | Path | None = None,
    dem_path: str | Path | None = None,
) -> tuple[xr.DataArray, xr.DataArray, xr.Dataset]:
    """
    Generate co-registered 2D test grids (A: response, B: predictor) with known ground truth.

    The forward model is:
        A(x, y) = c0(x, y) + c1(x, y) * B(x, y) + turbulent + noise + deformation

    Parameters
    ----------
    source : {'synthetic', 'copernicus'}, default 'synthetic'
        Topography source: procedural synthetic terrain or Copernicus DEM preset/file.
    shape : tuple of int, default (300, 300)
        Grid dimensions (ny, nx) used when source='synthetic'.
    bounds : tuple of float, default (0.0, 30000.0, 0.0, 30000.0)
        Coordinate extent (xmin, xmax, ymin, ymax) used when source='synthetic'.
    descending_y : bool, default False
        If True, reverse 'y' coordinates in synthetic mode (negative dy spacing).
    terrain_mode : {'gaussian_hills', 'fractal'}, default 'gaussian_hills'
        Procedural terrain generator used when source='synthetic'.
    relief : float, default 2000.0
        Peak elevation relief (meters) used when source='synthetic'.
    c0, c1 : float, 'smooth', callable, or np.ndarray
        True regression intercept and slope fields. Passing 'smooth' generates a
        spatially varying smooth 2D field.
    noise_std : float, default 0.1
        Standard deviation of uncorrelated Gaussian noise added to A.
    turbulent_std : float, default 0.0
        Standard deviation of spatially correlated Gaussian-filtered noise added to A.
    turbulent_scale : float or None, default None
        Correlation length scale (in grid coordinate units) for turbulent noise.
    deformation_source : dict or None, default None
        Optional local anomaly specification ({'type': 'mogi'|'gaussian', ...}).
    nan_fraction : float, default 0.0
        Fraction of elements to mask as NaN in [0.0, 1.0).
    nan_mode : {'random', 'patches', 'sea'}, default 'random'
        Pattern used to create NaN masks ('sea' masks elevations B <= 0).
    nan_target : {'both', 'A', 'B', 'independent'}, default 'both'
        Which output grid(s) receive NaN masks.
    seed : int or None, default None
        Seed for NumPy's random generator.
    copernicus_region : str or Path, default 'preset'
        Copernicus preset name (or direct local NetCDF path) when source='copernicus'.
    cache_dir : str, Path, or None, default None
        Cache directory for pooch downloads when source='copernicus'.
    dem_path : str, Path, or None, default None
        Optional local Copernicus DEM NetCDF file path (bypasses remote fetch).

    Returns
    -------
    A : xr.DataArray
        Synthetic dependent variable grid (e.g., unwrapped phase in radians).
    B : xr.DataArray
        Topography / predictor grid (elevation in meters).
    ground_truth : xr.Dataset
        Dataset containing true 'c0', 'c1', 'correlated', 'turbulent', 'noise',
        'deformation', 'epsilon', and 'valid_mask'.

    Attribution
    -----------
    When source='copernicus':
    Produced using Copernicus WorldDEM-30 / WorldDEM-90 © DLR e.V. 2010-2014
    and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by
    the European Union and ESA; all rights reserved.
    """
    if noise_std < 0:
        raise ValueError(f"noise_std must be non-negative, got {noise_std}.")

    rng = np.random.default_rng(seed)

    if source == "synthetic":
        x, y = _make_synthetic_coords(shape=shape, bounds=bounds, descending_y=descending_y)
        b_clean = _generate_synthetic_terrain(x=x, y=y, terrain_mode=terrain_mode, relief=relief, rng=rng)
        extra_attrs = {"source": f"synthetic:{terrain_mode}", "crs": "local"}
    elif source == "copernicus":
        dem_da = fetch_copernicus_sample(region=copernicus_region, cache_dir=cache_dir, dem_path=dem_path)
        x = dem_da.x.values.astype(np.float64)
        y = dem_da.y.values.astype(np.float64)
        b_clean = dem_da.values.astype(np.float64)
        extra_attrs = {k: v for k, v in dem_da.attrs.items() if k in {"source", "attribution", "disclaimer", "crs"}}
        if "attribution" not in extra_attrs:
            extra_attrs.update(copernicus_metadata("glo90"))
    else:
        raise ValueError(f"Unknown source {source!r}; expected 'synthetic' or 'copernicus'.")

    x2d, y2d = np.meshgrid(x, y)
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    x_span = float(x.max() - x.min())
    y_span = float(y.max() - y.min())

    c0_field = _resolve_coeff_field(c0, x2d=x2d, y2d=y2d, rng=rng, kind="c0")
    c1_field = _resolve_coeff_field(c1, x2d=x2d, y2d=y2d, rng=rng, kind="c1")
    correlated = c0_field + c1_field * b_clean
    turbulent = _generate_turbulence(
        shape=b_clean.shape,
        dx=dx,
        dy=dy,
        x_span=x_span,
        y_span=y_span,
        turbulent_std=turbulent_std,
        turbulent_scale=turbulent_scale,
        rng=rng,
    )
    noise = rng.normal(0.0, float(noise_std), size=b_clean.shape) if noise_std > 0 else np.zeros_like(b_clean)
    deformation = _generate_deformation(x2d=x2d, y2d=y2d, deformation_source=deformation_source)
    epsilon_clean = turbulent + noise + deformation
    a_clean = correlated + epsilon_clean

    a_masked, b_masked = _apply_nan_masks(
        a_vals=a_clean,
        b_vals=b_clean,
        nan_fraction=nan_fraction,
        nan_mode=nan_mode,
        nan_target=nan_target,
        rng=rng,
    )
    valid_mask = ~(np.isnan(a_masked) | np.isnan(b_masked))

    coords = {"y": ("y", y), "x": ("x", x)}
    a_attrs = {"long_name": "synthetic unwrapped phase", "units": "rad", **extra_attrs}
    b_attrs = {"long_name": "topographic elevation", "units": "m", **extra_attrs}

    A = xr.DataArray(a_masked, dims=("y", "x"), coords=coords, name="unwrapped_phase", attrs=a_attrs)
    B = xr.DataArray(b_masked, dims=("y", "x"), coords=coords, name="elevation", attrs=b_attrs)
    ground_truth = xr.Dataset(
        data_vars={
            "c0": (["y", "x"], c0_field),
            "c1": (["y", "x"], c1_field),
            "correlated": (["y", "x"], correlated),
            "turbulent": (["y", "x"], turbulent),
            "noise": (["y", "x"], noise),
            "deformation": (["y", "x"], deformation),
            "epsilon": (["y", "x"], epsilon_clean),
            "valid_mask": (["y", "x"], valid_mask),
        },
        coords=coords,
        attrs={"title": "Synthetic decorrelation ground truth", **extra_attrs},
    )
    return A, B, ground_truth


def _parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for synthetic grid generation."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic (or Copernicus-DEM-based) A and B NetCDF grids for decorrelategrids."
    )
    parser.add_argument("--source", choices=["synthetic", "copernicus"], default="synthetic")
    parser.add_argument("--region", default="preset", help="Copernicus preset name (default: 'preset').")
    parser.add_argument("--dem-path", type=Path, default=None, help="Local Copernicus DEM NetCDF path.")
    parser.add_argument("--shape", type=int, nargs=2, default=[300, 300], metavar=("NY", "NX"))
    parser.add_argument(
        "--bounds",
        type=float,
        nargs=4,
        default=[0.0, 30000.0, 0.0, 30000.0],
        metavar=("XMIN", "XMAX", "YMIN", "YMAX"),
    )
    parser.add_argument("--descending-y", action="store_true", help="Order synthetic y coordinates descending.")
    parser.add_argument("--terrain-mode", choices=["gaussian_hills", "fractal"], default="gaussian_hills")
    parser.add_argument("--relief", type=float, default=2000.0)
    parser.add_argument("--c0", type=float, default=0.0, help="Constant c0 intercept (ignored with --smooth-coeffs).")
    parser.add_argument("--c1", type=float, default=0.005, help="Constant c1 slope (ignored with --smooth-coeffs).")
    parser.add_argument("--smooth-coeffs", action="store_true", help="Use smooth spatially varying c0 and c1.")
    parser.add_argument("--noise-std", type=float, default=0.1)
    parser.add_argument("--turbulent-std", type=float, default=0.0)
    parser.add_argument("--turbulent-scale", type=float, default=None)
    parser.add_argument("--deformation", action="store_true", help="Include a default Mogi deformation anomaly.")
    parser.add_argument("--nan-fraction", type=float, default=0.0)
    parser.add_argument("--nan-mode", choices=["random", "patches", "sea"], default="random")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--prefix", default="synth")
    parser.add_argument("--save-truth", action="store_true", help="Also write ground-truth NetCDF file.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m decorrelategrids.synthgen` and `decorrelategrids-synthgen`."""
    args = _parse_cli_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    c0_val: float | str = "smooth" if args.smooth_coeffs else args.c0
    c1_val: float | str = "smooth" if args.smooth_coeffs else args.c1
    deformation_spec = {"type": "mogi"} if args.deformation else None

    A, B, ground_truth = synthgen(
        source=args.source,
        shape=tuple(args.shape),
        bounds=tuple(args.bounds),
        descending_y=args.descending_y,
        terrain_mode=args.terrain_mode,
        relief=args.relief,
        c0=c0_val,
        c1=c1_val,
        noise_std=args.noise_std,
        turbulent_std=args.turbulent_std,
        turbulent_scale=args.turbulent_scale,
        deformation_source=deformation_spec,
        nan_fraction=args.nan_fraction,
        nan_mode=args.nan_mode,
        seed=args.seed,
        copernicus_region=args.region,
        dem_path=args.dem_path,
    )

    a_path = args.output_dir / f"{args.prefix}_A.grd"
    b_path = args.output_dir / f"{args.prefix}_B.grd"
    A.to_netcdf(a_path, format="NETCDF4", encoding={A.name: {"zlib": True, "complevel": 9}})
    B.to_netcdf(b_path, format="NETCDF4", encoding={B.name: {"zlib": True, "complevel": 9}})
    print(f"Wrote {a_path} and {b_path}")

    if args.save_truth:
        truth_path = args.output_dir / f"{args.prefix}_truth.nc"
        encoding = {var: {"zlib": True, "complevel": 9} for var in ground_truth.data_vars}
        ground_truth.to_netcdf(truth_path, format="NETCDF4", encoding=encoding)
        print(f"Wrote {truth_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
