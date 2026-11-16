"""
Utilities for reading and writing single-band georeferenced rasters.

Band indices in this module are 0-based, like numpy axes, whereas rasterio uses 1-based band numbers.
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.profiles import Profile
from rasterio.warp import reproject


class RasterBand(NamedTuple):
    """A single raster band as float64 with nodata cells set to NaN, plus the source profile."""

    data: np.ndarray
    profile: Profile


def read_raster_band(path: str | Path, band_index: int = 0) -> RasterBand:
    """
    Read one band of a raster.

    Cells equal to the raster's nodata value, or marked invalid by its mask, are returned as NaN. The profile of the
    source (CRS, transform, size, ...) is returned so that a derived raster can be written on the same grid.

    Parameters
    ----------
    path : path to any raster format readable by GDAL
    band_index : 0-based index of the band to read

    Raises
    ------
    IndexError
        If band_index is not a valid band of the raster.
    """
    with rasterio.open(path) as src:
        _check_band_index(src, band_index, path)
        masked = src.read(band_index + 1, masked=True)
        data = masked.astype(np.float64).filled(np.nan)
        return RasterBand(data, src.profile)


def read_raster_band_like(
    path: str | Path,
    reference_profile: Profile | dict,
    band_index: int = 0,
    resampling: Resampling = Resampling.nearest,
) -> np.ndarray:
    """
    Read one band of a raster, resampled onto the grid of another raster.

    The result has the CRS, extent and cell size described by reference_profile, so it can be combined cell by cell
    with the raster the profile came from, even when the two rasters were produced on different grids or in different
    spatial references. Cells that are nodata in the source, or that fall outside its extent, are NaN.

    Parameters
    ----------
    path : path to the raster to read
    reference_profile : rasterio profile of the target grid, such as from read_raster_band()
    band_index : 0-based index of the band to read
    resampling : how to resample the source. Nearest keeps categorical values, such as emissivity assigned by land
        cover class, intact. Use bilinear for continuous values.

    Raises
    ------
    IndexError
        If band_index is not a valid band of the raster.
    """
    with rasterio.open(path) as src:
        _check_band_index(src, band_index, path)
        source = src.read(band_index + 1, masked=True).astype(np.float64).filled(np.nan)
        destination = np.full((reference_profile["height"], reference_profile["width"]), np.nan)
        reproject(
            source=source,
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=np.nan,
            dst_transform=reference_profile["transform"],
            dst_crs=reference_profile["crs"],
            dst_nodata=np.nan,
            resampling=resampling,
        )
    return destination


def _check_band_index(src: rasterio.DatasetReader, band_index: int, path: str | Path) -> None:
    if not 0 <= band_index < src.count:
        raise IndexError(
            f"band_index {band_index} is out of range for {path}, which has {src.count} band(s)"
        )


def write_raster_band(
    path: str | Path,
    data: np.ndarray,
    profile: Profile | dict,
    nodata: float = np.nan,
) -> Path:
    """
    Write a 2D array as a single-band float32 GeoTIFF using the grid and spatial reference from profile.

    NaN cells are written as nodata.

    Parameters
    ----------
    path : output file
    data : 2D array whose shape matches the height and width in profile
    profile : rasterio profile of the raster whose grid is reused, such as from read_raster_band()
    nodata : value marking invalid cells in the output

    Raises
    ------
    ValueError
        If data does not match the grid size in profile.
    """
    if data.shape != (profile["height"], profile["width"]):
        raise ValueError(
            f"data has shape {data.shape} but the profile describes a "
            f"({profile['height']}, {profile['width']}) grid"
        )
    out_profile = dict(profile)
    out_profile.update(driver="GTiff", count=1, dtype="float32", nodata=nodata, compress="deflate")
    # Settings of the source's band layout can be invalid for a different dtype or count.
    for key in ("photometric", "interleave", "predictor"):
        out_profile.pop(key, None)

    out = data.astype(np.float32)
    if not np.isnan(nodata):
        out = np.where(np.isnan(data), np.float32(nodata), out)

    path = Path(path)
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(out, 1)
    return path
