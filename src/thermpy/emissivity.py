"""
Emissivity correction of radiance.

A real surface emits less radiance than a blackbody at the same temperature. The ratio is its emissivity, a value
between 0 (exclusive) and 1. Dividing the ground-leaving radiance a sensor measured by the emissivity of the surface
gives the radiance of a blackbody at the same kinetic temperature, which Planck's inversion can then convert to
temperature.
"""

import re
from pathlib import Path
from typing import NamedTuple

import numpy as np

from thermpy.radiance_utilities import to_radiance


class EcostressSpectra(NamedTuple):
    """ECOSTRESS metadata and spectral reflectance measurements, sorted by wavelength."""

    metadata: dict[str, str]
    wavelengths: np.ndarray
    values: np.ndarray

    def _unit(self, key: str, quantity: str | None = None) -> str:
        """Return normalized unit for a metadata key."""
        raw = self.metadata.get(key, "")
        match = re.fullmatch(r"\s*([^()]+?)\s*\(\s*([^()]+?)\s*\)\s*", raw)
        if match is None or (
            quantity is not None and match.group(1).strip().casefold() != quantity
        ):
            label = "wavelength" if key == "x units" else "measurement"
            raise ValueError(f"unsupported {label} units: {raw!r}")
        unit = " ".join(match.group(2).casefold().split())
        return {
            "micrometer": "um",
            "micrometers": "um",
            "percentage": "percent",
        }.get(unit, unit)

    @property
    def wavelength_unit(self) -> str:
        """Wavelength unit, normalized to ``um`` for micrometers."""
        return self._unit("x units")

    @property
    def value_unit(self) -> str:
        """Measurement unit, normalized to ``percent`` for percentages."""
        return self._unit("y units")

    def is_valid(self) -> bool:
        """Return True for a valid spectrum; raise TypeError or ValueError otherwise."""
        measurement = self.metadata.get("measurement", "").strip().casefold()
        if self._unit("x units", "wavelength") != "um":
            raise ValueError(f"unsupported wavelength units: {self.metadata['x units']!r}")
        if self._unit("y units", "reflectance") != "percent":
            raise ValueError(f"unsupported measurement units: {self.metadata['y units']!r}")
        if "reflectance" not in measurement or "transmittance" in measurement:
            raise ValueError(f"unsupported measurement: {measurement!r}")

        if not isinstance(self.wavelengths, np.ndarray) or not isinstance(self.values, np.ndarray):
            raise TypeError("wavelengths and values must be one-dimensional NumPy arrays")
        wavelengths = np.asarray(self.wavelengths, dtype=np.float64)
        values = np.asarray(self.values, dtype=np.float64)
        if (
            wavelengths.ndim != 1
            or values.ndim != 1
            or values.shape != wavelengths.shape
            or wavelengths.size < 2
            or not np.isfinite(wavelengths).all()
            or not np.isfinite(values).all()
            or np.any(wavelengths <= 0)
            or np.any(np.diff(wavelengths) <= 0)
        ):
            raise ValueError(
                "spectrum must contain finite values at increasing positive wavelengths"
            )
        if np.any((values < 0) | (values > 100)):
            raise ValueError("reflectance must be between 0 and 100 percent")
        return True

    @staticmethod
    def read(path: str | Path) -> EcostressSpectra:
        """Read an ECOSTRESS spectra text file, preserving its header metadata.

        Metadata keys are lowercased; wavelengths and values retain their original
        units, described by the ``x units`` and ``y units`` metadata. Ancillary
        metadata files are not spectrum files.
        """
        metadata: dict[str, str] = {}
        rows: list[tuple[float, float]] = []

        # region: read file
        with Path(path).open(encoding="iso-8859-1") as source:
            # read lines and assign line numbers
            for line_number, line in enumerate(source, 1):
                line = line.strip()
                if not line:
                    continue

                # parse metadata lines first. They have a ':'
                if not rows and ":" in line:
                    key, value = line.split(":", 1)
                    key = key.strip().lower()
                    if not key or key in metadata:
                        raise ValueError(f"{path}:{line_number}: invalid or duplicate metadata key")
                    metadata[key] = value.strip().lower()
                    continue

                # parse data lines, they are space-separated numbers
                fields = line.split()
                if len(fields) != 2:
                    raise ValueError(f"{path}:{line_number}: expected two numeric columns")
                try:
                    rows.append((float(fields[0]), float(fields[1])))
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid numeric data") from exc
        # endregion

        if len(rows) < 2:
            raise ValueError(f"{path}: spectrum must contain at least two measurements")
        data = np.asarray(rows, dtype=np.float64)
        if not np.isfinite(data).all() or np.any(data[:, 0] <= 0):
            raise ValueError(
                f"{path}: spectrum contains non-finite values or non-positive wavelengths"
            )
        # sort by wavelength
        data = data[np.argsort(data[:, 0])]
        if np.any(np.diff(data[:, 0]) <= 0):
            raise ValueError(f"{path}: spectrum contains duplicate wavelengths")
        if "number of x values" in metadata:
            try:
                count = int(metadata["number of x values"])
            except ValueError as exc:
                raise ValueError(f"{path}: invalid number of x values") from exc
            if count != len(data):
                raise ValueError(f"{path}: expected {count} measurements, found {len(data)}")
        wavelengths = data[:, 0]
        values = data[:, 1]
        spectrum = EcostressSpectra(metadata, wavelengths, values)
        spectrum.is_valid()
        return spectrum


def band_emissivity(
    spectra: EcostressSpectra,
    wavelength_band: tuple[float, float],
    temperature_k: float = 300.0,
) -> float:
    """Calculate band emissivity for the given material between the wavelength bands from an ECOSTRESS reflectance spectrum.

    Wavelengths and band limits are in micrometers; reflectance must be in
    percent. Use the EcostressSpectra.read() to load the specturm file.
    Assumes an opaque material, compatible reflectance measurement
    geometry, and a flat sensor response. This approximation neglects
    transmittance and the actual sensor spectral response.

    Temperature in K is the average sample temperature when the spectra was measured. The default
    value 300 assumes, the sample was at room temperature.
    Both band endpoints must be covered by the provided spectrum.
    """
    start, end = wavelength_band
    if not np.isfinite([start, end]).all() or not 0 < start < end:
        raise ValueError("wavelength band must have finite, positive, increasing limits")
    if not np.isfinite(temperature_k) or temperature_k <= 0:
        raise ValueError("temperature must be finite and positive")
    spectra.is_valid()
    wavelengths = np.asarray(spectra.wavelengths, dtype=np.float64)
    values = np.asarray(spectra.values, dtype=np.float64)
    if start < wavelengths[0] or end > wavelengths[-1]:
        raise ValueError("spectrum does not cover the full wavelength band")

    # select wavelengths inside the band. We cannot use >= or <= because the steps in the spectra may not match exact user inputs
    inside = (wavelengths > start) & (wavelengths < end)
    # add band edges to the selected wavelengths
    band_wavelengths = np.concatenate(([start], wavelengths[inside], [end]))
    # interpolate reflectance to band wavelengths
    reflectance = np.interp(band_wavelengths, wavelengths, values)
    # calculate blackbody radiance for the material at the given temperature
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        radiance = np.asarray(to_radiance(band_wavelengths, temperature_k))
    denominator = np.trapezoid(radiance, band_wavelengths)
    if not np.isfinite(radiance).all() or not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("cannot calculate finite Planck weights for this band and temperature")
    # perform Planck-weighted integration to get band emissivity
    emissivity = float(
        np.trapezoid((1 - reflectance / 100) * radiance, band_wavelengths) / denominator
    )
    # validate emissivity
    if not np.isfinite(emissivity) or emissivity <= 0 or emissivity > 1:
        raise ValueError("invalid emissivity")
    return emissivity


def correct_radiance(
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
