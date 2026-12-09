import numpy as np
import pytest

from thermpy.emissivity import (
    EcostressSpectra,
    band_emissivity,
    correct_radiance,
)
from thermpy.radiance_utilities import to_radiance


def test_read_ecostress_spectrum_preserves_metadata_and_sorts(tmp_path):
    path = tmp_path / "spectrum.txt"
    path.write_text(
        "Name: Test: sample\n"
        "X Units: Wavelength (micrometers)\n"
        "Y Units:Reflectance (percent)\n"
        "Measurement: Hemispherical reflectance\n"
        "Number of X Values: 3\n\n"
        "10 30\n9 20\n8 10\n",
        encoding="utf-8",
    )
    spectrum = EcostressSpectra.read(path)
    assert spectrum.metadata["name"] == "test: sample"
    assert spectrum.wavelength_unit == "um"
    assert spectrum.value_unit == "percent"
    assert spectrum.is_valid() is True
    assert spectrum.wavelengths.ndim == spectrum.values.ndim == 1
    np.testing.assert_array_equal(spectrum.wavelengths, [8, 9, 10])
    np.testing.assert_array_equal(spectrum.values, [10, 20, 30])


@pytest.mark.parametrize(
    "wavelengths, values",
    [
        (np.array([[8.0, 9.0]]), np.array([10.0, 20.0])),
        (np.array([8.0, 9.0]), np.array([[10.0, 20.0]])),
    ],
)
def test_is_valid_rejects_non_one_dimensional_spectra(wavelengths, values):
    spectrum = EcostressSpectra(
        {
            "x units": "Wavelength (micrometers)",
            "y units": "Reflectance (percent)",
            "measurement": "Hemispherical reflectance",
        },
        wavelengths,
        values,
    )
    with pytest.raises(ValueError, match="spectrum must contain"):
        spectrum.is_valid()


@pytest.mark.parametrize(
    "y_units, values, error",
    [
        ("Reflectance (percent)", "8 10\n9 101\n", "between 0 and 100"),
        ("Transmittance (percent)", "8 10\n9 20\n", "measurement units"),
    ],
)
def test_read_validates_spectral_metadata_and_values(tmp_path, y_units, values, error):
    path = tmp_path / "spectrum.txt"
    path.write_text(
        "X Units: Wavelength (micrometers)\n"
        f"Y Units: {y_units}\n"
        "Measurement: Hemispherical reflectance\n\n" + values,
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=error):
        EcostressSpectra.read(path)


@pytest.mark.parametrize(
    "x_units, y_units",
    [
        (" Wavelength ( Micrometer ) ", " Reflectance ( Percentage ) "),
        ("WAVELENGTH(MICROMETERS)", "REFLECTANCE(PERCENT)"),
    ],
)
def test_spectrum_units_normalize_for_direct_construction(x_units, y_units):
    spectrum = EcostressSpectra(
        {
            "x units": x_units,
            "y units": y_units,
            "measurement": "Hemispherical Reflectance",
        },
        np.array([8.0, 9.0, 10.0]),
        np.array([10.0, 10.0, 10.0]),
    )
    assert spectrum.wavelength_unit == "um"
    assert spectrum.value_unit == "percent"
    assert band_emissivity(spectrum, (8.0, 10.0)) == pytest.approx(0.9)
    assert spectrum.metadata["x units"] == x_units


def test_spectrum_units_do_not_hide_missing_or_unsupported_units():
    spectrum = EcostressSpectra(
        {"x units": "Wavelength (nanometers)", "y units": "Reflectance (percent)"},
        np.array([8.0, 9.0]),
        np.array([10.0, 20.0]),
    )
    assert spectrum.wavelength_unit == "nanometers"
    with pytest.raises(ValueError, match="wavelength units"):
        band_emissivity(spectrum, (8.0, 9.0))
    with pytest.raises(ValueError, match="measurement units"):
        _ = spectrum._replace(metadata={"x units": "Wavelength (micrometers)"}).value_unit


@pytest.mark.parametrize(
    "key, value, error",
    [
        ("x units", "Wavenumber (micrometers)", "wavelength units"),
        ("y units", "Transmittance (percent)", "measurement units"),
    ],
)
def test_band_emissivity_rejects_wrong_unit_quantity(key, value, error):
    spectrum = EcostressSpectra(
        {
            "x units": "Wavelength (micrometers)",
            "y units": "Reflectance (percent)",
            "measurement": "Hemispherical reflectance",
            key: value,
        },
        np.array([8.0, 9.0]),
        np.array([10.0, 20.0]),
    )
    with pytest.raises(ValueError, match=error):
        band_emissivity(spectrum, (8.0, 9.0))


def test_band_emissivity_rejects_invalid_reflectance_outside_band():
    spectrum = EcostressSpectra(
        {
            "x units": "Wavelength (micrometers)",
            "y units": "Reflectance (percent)",
            "measurement": "Hemispherical reflectance",
        },
        np.array([7.0, 8.0, 9.0, 10.0]),
        np.array([101.0, 10.0, 10.0, 10.0]),
    )
    with pytest.raises(ValueError, match="between 0 and 100"):
        band_emissivity(spectrum, (8.0, 9.0))


@pytest.mark.parametrize(
    "contents, error",
    [
        ("Name: ancillary only\n", "at least two"),
        ("Name: test\n8 10\ninvalid line\n", "invalid numeric"),
        ("Number of X Values: 3\n8 10\n9 20\n", "expected 3"),
        ("Name: test\n8 10\n8 20\n", "duplicate wavelengths"),
    ],
)
def test_read_ecostress_spectrum_rejects_bad_files(tmp_path, contents, error):
    path = tmp_path / "invalid.txt"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        EcostressSpectra.read(path)


def test_effective_emissivity_interpolates_band_edges_and_weights_by_planck():
    spectrum = EcostressSpectra(
        {
            "x units": "Wavelength (micrometers)",
            "y units": "Reflectance (percent)",
            "measurement": "Hemispherical reflectance",
        },
        np.array([8.0, 9.0, 10.0, 11.0]),
        np.array([10.0, 20.0, 40.0, 60.0]),
    )
    wavelengths = np.array([8.5, 9.0, 10.0, 10.5])
    emissivities = np.array([0.85, 0.8, 0.6, 0.5])
    weights = to_radiance(wavelengths, 280.0)
    expected = np.trapezoid(emissivities * weights, wavelengths) / np.trapezoid(
        weights, wavelengths
    )
    assert band_emissivity(spectrum, (8.5, 10.5), 280.0) == pytest.approx(expected)


def test_effective_emissivity_rejects_unsupported_inputs():
    spectrum = EcostressSpectra(
        {
            "x units": "Wavelength (micrometer)",
            "y units": "Reflectance (percentage)",
            "measurement": "Hemispherical reflectance",
        },
        np.array([8.0, 9.0, 10.0]),
        np.array([10.0, 10.0, 10.0]),
    )
    assert band_emissivity(spectrum, (8.0, 10.0)) == pytest.approx(0.9)
    with pytest.raises(ValueError, match="cover"):
        band_emissivity(spectrum, (7.0, 10.0))
    with pytest.raises(ValueError, match="temperature"):
        band_emissivity(spectrum, (8.0, 10.0), 0)
    with pytest.raises(ValueError, match="measurement units"):
        band_emissivity(
            spectrum._replace(metadata={**spectrum.metadata, "y units": "Emissivity"}),
            (8.0, 10.0),
        )
    with pytest.raises(ValueError, match="between 0 and 100"):
        band_emissivity(spectrum._replace(values=np.array([10.0, 101.0, 10.0])), (8.0, 10.0))


def test_scalar_in_scalar_out():
    result = correct_radiance(9.0, 0.9)
    assert isinstance(result, float)
    assert result == pytest.approx(10.0)


def test_emissivity_of_one_leaves_radiance_unchanged():
    radiance = np.array([1.0, 2.5, 40.0])
    np.testing.assert_allclose(correct_radiance(radiance, 1.0), radiance)


def test_lower_emissivity_raises_radiance():
    assert correct_radiance(10.0, 0.5) > 10.0


def test_vector_with_scalar_emissivity():
    result = correct_radiance([9.0, 18.0, 27.0], 0.9)
    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, [10.0, 20.0, 30.0])


def test_vector_with_vector_emissivity():
    result = correct_radiance([9.0, 8.0, 5.0], [0.9, 0.8, 0.5])
    np.testing.assert_allclose(result, [10.0, 10.0, 10.0])


def test_2d_array_with_per_pixel_emissivity():
    radiance = np.array([[9.0, 8.0], [5.0, 4.0]])
    emissivity = np.array([[0.9, 0.8], [0.5, 0.4]])
    result = correct_radiance(radiance, emissivity)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, 10.0)


def test_emissivity_broadcasts_along_axis():
    radiance = np.ones((3, 2))
    result = correct_radiance(radiance, np.array([1.0, 0.5]))
    np.testing.assert_allclose(result, [[1.0, 2.0]] * 3)


def test_scalar_radiance_with_emissivity_array_returns_array():
    result = correct_radiance(9.0, np.array([0.9, 0.45]))
    np.testing.assert_allclose(result, [10.0, 20.0])


@pytest.mark.parametrize("bad", [0.0, -0.5, 1.0001, 2.0, np.nan, np.inf])
def test_invalid_emissivity_gives_nan(bad):
    assert np.isnan(correct_radiance(10.0, bad))


def test_invalid_emissivity_only_affects_its_own_cells():
    result = correct_radiance(np.array([9.0, 9.0, 9.0, 9.0]), np.array([0.9, 0.0, np.nan, 1.0]))
    assert result[0] == pytest.approx(10.0)
    assert np.isnan(result[1]) and np.isnan(result[2])
    assert result[3] == pytest.approx(9.0)


def test_nan_radiance_stays_nan():
    assert np.isnan(correct_radiance(np.nan, 0.9))


def test_no_warnings_on_zero_emissivity(recwarn):
    correct_radiance(np.ones(3), np.zeros(3))
    assert len(recwarn) == 0


def test_inputs_are_not_modified():
    radiance = np.array([9.0, 8.0])
    emissivity = np.array([0.9, 0.0])
    correct_radiance(radiance, emissivity)
    np.testing.assert_array_equal(radiance, [9.0, 8.0])
    np.testing.assert_array_equal(emissivity, [0.9, 0.0])


def test_incompatible_shapes_raise_value_error():
    with pytest.raises(ValueError, match="broadcast"):
        correct_radiance(np.ones((3, 4)), np.ones((4, 3)))
