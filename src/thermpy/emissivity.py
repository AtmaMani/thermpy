"""
Emissivity correction of radiance.

A real surface emits less radiance than a blackbody at the same temperature. The ratio is its emissivity, a value
between 0 (exclusive) and 1. Dividing the ground-leaving radiance a sensor measured by the emissivity of the surface
gives the radiance of a blackbody at the same kinetic temperature, which Planck's inversion can then convert to
temperature.
"""

import numpy as np


def correct_radiance_for_emissivity(
    radiance: float | np.ndarray,
    emissivity: float | np.ndarray,
) -> float | np.ndarray:
    """
    Correct ground-leaving radiance for emissivity, so it equals the radiance of a blackbody at the same temperature.

    The correction is `radiance / emissivity`. Radiance and emissivity are broadcast against each other, so any mix of
    scalar, 1D vector and N-D array works: for example one emissivity for an entire image, or a per-pixel emissivity
    raster read with raster_utilities.read_raster_band(). No atmospheric or sky-reflected terms are considered.

    Emissivity that is not physically valid, that is NaN, less than or equal to 0, or greater than 1, gives NaN radiance
    rather than a misleading value. This is how nodata in an emissivity raster, or unclassified cells, propagate.

    Parameters
    ----------
    radiance : float or array-like
        Ground-leaving radiance in W/m^2/sr
    emissivity : float or array-like
        Emissivity, unitless. A scalar, or an array that broadcasts to the shape of radiance.

    Returns
    -------
    float or np.ndarray
        Corrected radiance in W/m^2/sr. A float if both inputs are scalars, otherwise an array with the broadcast shape.

    Raises
    ------
    ValueError
        If radiance and emissivity can not be broadcast to a common shape.
    """
    radiance_arr = np.asarray(radiance, dtype=np.float64)
    emissivity_arr = np.asarray(emissivity, dtype=np.float64)
    try:
        np.broadcast_shapes(radiance_arr.shape, emissivity_arr.shape)
    except ValueError:
        raise ValueError(
            f"radiance shape {radiance_arr.shape} and emissivity shape {emissivity_arr.shape} "
            "can not be broadcast together"
        ) from None

    # NaN compares False, so it is invalid too
    valid = (emissivity_arr > 0) & (emissivity_arr <= 1)
    safe_emissivity = np.where(valid, emissivity_arr, np.nan)
    corrected = radiance_arr / safe_emissivity

    if corrected.ndim == 0:
        return float(corrected)
    return corrected
