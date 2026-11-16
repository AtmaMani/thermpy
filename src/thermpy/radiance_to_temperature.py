"""Invert Planck's law, to go from radiance to temperature.
Using Planck's law, we first compute the blackbody radiance for the
given bandwidth of the camera's bands. Then we use this as a look up table
to find the temperature for a measured radiance. Hence, Planck's inversion.
"""

from pathlib import Path

import numpy as np
from rasterio.enums import Resampling

from thermpy.defaults import DEFAULT_LWIR_BAND, TEMPERATURE_BAND
from thermpy.emissivity import correct_radiance_for_emissivity
from thermpy.radiance_utilities import (
    Rad2TempLUT,
    build_rad2temp_lut,
)
from thermpy.raster_utilities import (
    read_raster_band,
    read_raster_band_like,
    write_raster_band,
)


def radiance_to_temperature(
    radiance: float | np.ndarray,
    wavelength_band: tuple[float, float] = DEFAULT_LWIR_BAND,
    rad2temp_lut: Rad2TempLUT | None = None,
    emissivity: float | np.ndarray | None = None,
) -> float | np.ndarray:
    """
    Convert radiance to temperature by inverting Planck's law.

    The temperature is linearly interpolated from the input lookup table. Radiance outside the
    table's range returns NaN rather than being clamped to the table's end temperatures. If the
    look up table is None, then it is computed for the given wavelengths and an assumed temperature
    interval.

    If emissivity is given, the radiance is first divided by it (see
    emissivity.correct_radiance_for_emissivity()), so that the result is the kinetic temperature of the surface rather
    than its radiant temperature. Where emissivity is not valid, the temperature is NaN.

    Parameters
    ----------
    radiance : float or np.ndarray
        Measured integral radiance in W/m^2/sr in the given wave band
    wavelength_band : tuple of start and end wavelengths in micrometers of
        the instrument or camera that recorded the radiance
    rad2temp_lut : optional lookup table for inversion. Use radiance_utilities.build_rad2temp_lut() for this.
        If omitted, a table is built for wavelength_band over TEMPERATURE_BAND.
    emissivity : optional float or np.ndarray
        Emissivity of the surface, between 0 and 1. A single value for all of the radiance, or an array that
        broadcasts to its shape. If omitted, the surface is assumed to be a blackbody (emissivity of 1).

    Returns
    -------
    float or np.ndarray
        Temperature in kelvin corresponding to the radiance.

    Raises
    ------
    ValueError
        If rad2temp_lut was built for a different wavelength_band, or if radiance and emissivity do not
        have compatible shapes.
    """
    wavelength_band = (float(wavelength_band[0]), float(wavelength_band[1]))
    if rad2temp_lut is None:
        rad2temp_lut = build_rad2temp_lut(
            wavelength_bands=wavelength_band, temperature_band=TEMPERATURE_BAND
        )
    if tuple(rad2temp_lut.wavelength_band) != wavelength_band:
        raise ValueError(
            f"LUT was built for wavelength band {rad2temp_lut.wavelength_band}, "
            f"not {wavelength_band}"
        )

    if emissivity is not None:
        radiance = correct_radiance_for_emissivity(radiance, emissivity)

    # interpolate to find temperature using the look up table.
    return np.interp(
        x=radiance,  # measured radiance
        xp=rad2temp_lut.radiance,  # Known x-coordinates
        fp=rad2temp_lut.temperature,  # Known y-coordinates
        left=np.nan,  # return NaN if below
        right=np.nan,  # return NaN if above
    )


def img_radiance_to_temperature(
    input_path: str | Path,
    output_path: str | Path,
    band_index: int = 0,
    wavelength_band: tuple[float, float] = DEFAULT_LWIR_BAND,
    rad2temp_lut: Rad2TempLUT | None = None,
    emissivity_path: str | Path | None = None,
    emissivity_band_index: int = 0,
    emissivity_resampling: Resampling = Resampling.nearest,
) -> Path:
    """
    Convert a radiance raster to a temperature raster by inverting Planck's law.

    One band of the input is converted. The output is a single-band float32 GeoTIFF on the same grid as the input,
    with the same spatial reference, extent and cell size. Temperature is in kelvin. Cells that are nodata in the
    input, and cells whose radiance falls outside the look up table, are NaN, which is also the output's nodata value.

    If an emissivity raster is given, the radiance is corrected for it before inversion, giving kinetic temperature.
    The emissivity raster does not need to share the grid of the radiance raster. It is resampled onto the radiance
    grid, reprojecting if needed. Cells where it is nodata, outside its extent or not a valid emissivity are NaN in
    the output.

    Parameters
    ----------
    input_path : radiance raster in W/m^2/sr for the given wavelength band. Any format readable by GDAL.
    output_path : where to write the temperature GeoTIFF
    band_index : 0-based index of the band holding radiance
    wavelength_band : tuple of start and end wavelengths in micrometers of the sensor that recorded the radiance
    rad2temp_lut : optional lookup table for inversion. See radiance_to_temperature().
    emissivity_path : optional raster of emissivity values between 0 and 1. If omitted, a blackbody is assumed.
    emissivity_band_index : 0-based index of the band holding emissivity
    emissivity_resampling : how to resample emissivity onto the radiance grid. Nearest, the default, keeps class
        based emissivity values intact. Use bilinear for smoothly varying emissivity.

    Returns
    -------
    Path
        The path of the written temperature raster.

    Raises
    ------
    IndexError
        If band_index or emissivity_band_index is not a band of the respective raster.
    ValueError
        If rad2temp_lut was built for a different wavelength_band, or if the emissivity raster has no valid values
        within the extent of the radiance raster.
    """
    band = read_raster_band(input_path, band_index)
    emissivity = None
    if emissivity_path is not None:
        emissivity = read_raster_band_like(
            emissivity_path,
            band.profile,
            band_index=emissivity_band_index,
            resampling=emissivity_resampling,
        )
        if not np.isfinite(emissivity).any():
            raise ValueError(
                f"Emissivity raster {emissivity_path} has no valid values within the extent of {input_path}"
            )
    temperature = radiance_to_temperature(
        band.data,
        wavelength_band=wavelength_band,
        rad2temp_lut=rad2temp_lut,
        emissivity=emissivity,
    )
    return write_raster_band(output_path, np.asarray(temperature), band.profile)
