#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build a cropped Copernicus DEM (GLO-30 / GLO-90) NetCDF sample from AWS Open Data COGs.

Requires the optional `sample-builder` dependency (`rasterio`):
    pip install "decorrelategrids[sample-builder]"
"""
import argparse
import hashlib
import math
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import xarray as xr

from decorrelategrids.synthgen import COPERNICUS_PRESETS, copernicus_metadata

AWS_BUCKETS = {
    "glo30": ("copernicus-dem-30m", "10"),
    "glo90": ("copernicus-dem-90m", "30"),
}


def tile_urls_for_bbox(bbox: tuple[float, float, float, float], product: str = "glo90") -> list[tuple[str, str]]:
    """Return (filename, url) pairs for all 1x1 degree Copernicus DEM tiles intersecting bbox."""
    min_lon, min_lat, max_lon, max_lat = bbox
    if not (-180.0 <= min_lon < max_lon <= 180.0):
        raise ValueError(f"Invalid longitude range in bbox {bbox}.")
    if not (-90.0 <= min_lat < max_lat <= 90.0):
        raise ValueError(f"Invalid latitude range in bbox {bbox}.")

    normalized = product.lower()
    if normalized not in AWS_BUCKETS:
        raise ValueError(f"Unsupported product {product!r}; expected 'glo30' or 'glo90'.")
    bucket, res_code = AWS_BUCKETS[normalized]

    lon_indices = range(math.floor(min_lon), math.ceil(max_lon))
    lat_indices = range(math.floor(min_lat), math.ceil(max_lat))

    tiles: list[tuple[str, str]] = []
    for lat in lat_indices:
        ns = f"N{lat:02d}_00" if lat >= 0 else f"S{abs(lat):02d}_00"
        for lon in lon_indices:
            ew = f"E{lon:03d}_00" if lon >= 0 else f"W{abs(lon):03d}_00"
            stem = f"Copernicus_DSM_COG_{res_code}_{ns}_{ew}_DEM"
            url = f"https://{bucket}.s3.amazonaws.com/{stem}/{stem}.tif"
            tiles.append((f"{stem}.tif", url))
    return tiles


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_copernicus_netcdf(
    bbox: tuple[float, float, float, float],
    output_path: Path,
    product: str = "glo90",
    tile_cache_dir: Path | None = None,
) -> tuple[Path, str]:
    """Download, merge, crop, and export Copernicus DEM COG tiles as a NetCDF4 DataArray."""
    try:
        import rasterio
        from rasterio.merge import merge
    except ImportError as exc:
        raise SystemExit(
            "rasterio is required to run build_sample.py. "
            "Install it with: pip install 'decorrelategrids[sample-builder]'"
        ) from exc

    tiles = tile_urls_for_bbox(bbox=bbox, product=product)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _process_in_dir(work_dir: Path) -> None:
        local_files: list[Path] = []
        for fname, url in tiles:
            dest = work_dir / fname
            if not dest.exists():
                print(f"Downloading {url} -> {dest}")
                urllib.request.urlretrieve(url, dest)
            local_files.append(dest)

        datasets = [rasterio.open(path) for path in local_files]
        try:
            mosaic, out_transform = merge(datasets, bounds=bbox)
            nodata = datasets[0].nodata
        finally:
            for ds in datasets:
                ds.close()

        band = mosaic[0].astype(np.float32, copy=True)
        if nodata is not None and not np.isnan(nodata):
            band[band == nodata] = np.nan

        height, width = band.shape
        x = out_transform.c + (np.arange(width, dtype=np.float64) + 0.5) * out_transform.a
        y = out_transform.f + (np.arange(height, dtype=np.float64) + 0.5) * out_transform.e

        attrs = {
            "long_name": "Copernicus DEM elevation",
            "units": "m",
            "crs": "EPSG:4326",
            "bbox": str(tuple(bbox)),
            **copernicus_metadata(product),
        }
        da = xr.DataArray(
            band,
            dims=("y", "x"),
            coords={"y": ("y", y), "x": ("x", x)},
            name="elevation",
            attrs=attrs,
        )
        da.to_netcdf(
            output_path,
            format="NETCDF4",
            encoding={"elevation": {"zlib": True, "complevel": 9}},
        )

    if tile_cache_dir is not None:
        tile_cache_dir.mkdir(parents=True, exist_ok=True)
        _process_in_dir(tile_cache_dir)
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            _process_in_dir(Path(tmpdir))

    checksum = f"sha256:{sha256_file(output_path)}"
    return output_path, checksum


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for building a Copernicus DEM NetCDF sample."""
    parser = argparse.ArgumentParser(
        description="Download and crop Copernicus DEM (GLO-30/GLO-90) COG tiles into a NetCDF4 grid."
    )
    parser.add_argument(
        "--region",
        choices=sorted(COPERNICUS_PRESETS),
        default="preset",
        help="Named preset bbox from decorrelategrids.synthgen.COPERNICUS_PRESETS (default: 'preset').",
    )
    parser.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        default=None,
        metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"),
        help="Optional custom WGS84 bounding box overriding --region.",
    )
    parser.add_argument("--product", choices=["glo30", "glo90"], default="glo90")
    parser.add_argument("--output", type=Path, default=None, help="Output NetCDF path.")
    parser.add_argument("--tile-cache", type=Path, default=None, help="Optional directory to cache raw COG tiles.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for scripts/build_sample.py."""
    args = parse_args(argv)
    bbox = tuple(args.bbox) if args.bbox is not None else COPERNICUS_PRESETS[args.region]["bbox"]
    out_path = args.output or Path(f"copernicus_{args.region}_{args.product}.nc")

    written, checksum = build_copernicus_netcdf(
        bbox=bbox,
        output_path=out_path,
        product=args.product,
        tile_cache_dir=args.tile_cache,
    )
    print(f"Wrote {written} ({written.stat().st_size / (1024 * 1024):.2f} MiB)")
    print(f"Checksum: {checksum}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
