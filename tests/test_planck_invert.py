import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from thermpy.defaults import DEFAULT_LWIR_BAND, TEMPERATURE_BAND
from thermpy.radiance_to_temperature import (
    img_radiance_to_temperature,
    radiance_to_temperature,
)
from thermpy.radiance_utilities import blackbody_spectral_radiance, build_rad2temp_lut


def band_radiance(temperature_k: float, band=DEFAULT_LWIR_BAND) -> float:
    return blackbody_spectral_radiance(band[0], band[1], float(temperature_k))


@pytest.mark.parametrize("temperature_k", [253.0, 260.0, 273.15, 288.5, 293.0])
def test_round_trip_on_lut_grid_is_exact(temperature_k):
    radiance = band_radiance(temperature_k)
    assert radiance_to_temperature(radiance) == pytest.approx(temperature_k, abs=1e-9)


@pytest.mark.parametrize("temperature_k", [254.3721, 275.0345, 290.8888])
def test_round_trip_between_grid_points_is_accurate(temperature_k):
    radiance = band_radiance(temperature_k)
    assert radiance_to_temperature(radiance) == pytest.approx(temperature_k, abs=0.01)


def test_array_input_returns_array_of_same_shape():
    temperatures = np.array([[260.0, 270.0, 280.0], [285.0, 290.0, 293.0]])
    radiances = np.vectorize(band_radiance)(temperatures)
    result = radiance_to_temperature(radiances)
    assert isinstance(result, np.ndarray)
    assert result.shape == temperatures.shape
    np.testing.assert_allclose(result, temperatures, atol=1e-9)


def test_scalar_input_returns_scalar():
    result = radiance_to_temperature(band_radiance(273.15))
    assert np.ndim(result) == 0
    assert result == pytest.approx(273.15, abs=1e-9)


def test_radiance_outside_table_returns_nan():
    below = band_radiance(TEMPERATURE_BAND[0] - 10.0)
    above = band_radiance(TEMPERATURE_BAND[1] + 10.0)
    assert np.isnan(radiance_to_temperature(below))
    assert np.isnan(radiance_to_temperature(above))


def test_nan_outside_table_does_not_affect_inside_values():
    radiances = np.array([0.0, band_radiance(280.0), 1e9])
    result = radiance_to_temperature(radiances)
    assert np.isnan(result[0])
    assert result[1] == pytest.approx(280.0, abs=1e-9)
    assert np.isnan(result[2])


def test_monotonic_radiance_gives_monotonic_temperature():
    temperatures = np.linspace(255.0, 290.0, 50)
    radiances = np.array([band_radiance(t) for t in temperatures])
    result = radiance_to_temperature(radiances)
    assert np.all(np.diff(result) > 0)


def test_list_wavelength_band_is_accepted():
    radiance = band_radiance(275.0)
    result = radiance_to_temperature(radiance, wavelength_band=list(DEFAULT_LWIR_BAND))
    assert result == pytest.approx(275.0, abs=1e-9)


def test_default_band_matches_explicit_band():
    radiance = band_radiance(280.0)
    assert radiance_to_temperature(radiance) == pytest.approx(
        radiance_to_temperature(radiance, wavelength_band=DEFAULT_LWIR_BAND)
    )


def test_custom_lut_is_used_when_band_matches():
    lut = build_rad2temp_lut(wavelength_bands=DEFAULT_LWIR_BAND, temperature_band=(280.0, 320.0))
    result = radiance_to_temperature(
        band_radiance(300.0), wavelength_band=DEFAULT_LWIR_BAND, rad2temp_lut=lut
    )
    assert result == pytest.approx(300.0, abs=1e-9)


def test_custom_lut_narrower_range_returns_nan_outside_it():
    lut = build_rad2temp_lut(wavelength_bands=DEFAULT_LWIR_BAND, temperature_band=(280.0, 320.0))
    result = radiance_to_temperature(
        band_radiance(260.0), wavelength_band=DEFAULT_LWIR_BAND, rad2temp_lut=lut
    )
    assert np.isnan(result)


def test_lut_for_different_band_raises_value_error():
    other_band = (8.0, 14.0)
    lut = build_rad2temp_lut(wavelength_bands=other_band)
    with pytest.raises(ValueError, match="LUT was built for wavelength band"):
        radiance_to_temperature(
            band_radiance(275.0),
            wavelength_band=DEFAULT_LWIR_BAND,
            rad2temp_lut=lut,
        )


# --- img_radiance_to_temperature ---

IMG_TRANSFORM = from_origin(-92.5, 42.5, 0.001, 0.001)


def write_radiance_raster(path, bands, crs="EPSG:4326", nodata=None):
    bands = np.asarray(bands, dtype="float32")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=bands.shape[1],
        width=bands.shape[2],
        count=bands.shape[0],
        dtype="float32",
        crs=crs,
        transform=IMG_TRANSFORM,
        nodata=nodata,
    ) as dst:
        dst.write(bands)


def radiance_of(temperatures):
    return np.vectorize(band_radiance)(np.asarray(temperatures, dtype=float))


def test_img_converts_radiance_to_temperature(tmp_path):
    temperatures = np.array([[255.0, 265.0, 275.0], [280.0, 288.0, 292.0]])
    src, out = tmp_path / "rad.tif", tmp_path / "temp.tif"
    write_radiance_raster(src, [radiance_of(temperatures)])

    result = img_radiance_to_temperature(src, out)

    assert result == out
    with rasterio.open(out) as dst:
        assert dst.dtypes == ("float32",)
        np.testing.assert_allclose(dst.read(1), temperatures, atol=0.01)


def test_img_preserves_crs_and_grid(tmp_path):
    src, out = tmp_path / "rad.tif", tmp_path / "temp.tif"
    write_radiance_raster(src, [radiance_of(np.full((4, 5), 280.0))], crs="EPSG:32615")

    img_radiance_to_temperature(src, out)

    with rasterio.open(src) as a, rasterio.open(out) as b:
        assert b.crs == a.crs == CRS.from_epsg(32615)
        assert b.transform == a.transform
        assert (b.height, b.width) == (a.height, a.width)
        assert b.bounds == a.bounds


def test_img_band_index_defaults_to_first_band(tmp_path):
    src, out = tmp_path / "rad.tif", tmp_path / "temp.tif"
    write_radiance_raster(
        src, [radiance_of(np.full((2, 2), 270.0)), radiance_of(np.full((2, 2), 290.0))]
    )
    img_radiance_to_temperature(src, out)
    with rasterio.open(out) as dst:
        np.testing.assert_allclose(dst.read(1), 270.0, atol=0.01)


def test_img_selects_band_by_index(tmp_path):
    src, out = tmp_path / "rad.tif", tmp_path / "temp.tif"
    write_radiance_raster(
        src, [radiance_of(np.full((2, 2), 270.0)), radiance_of(np.full((2, 2), 290.0))]
    )
    img_radiance_to_temperature(src, out, band_index=1)
    with rasterio.open(out) as dst:
        assert dst.count == 1
        np.testing.assert_allclose(dst.read(1), 290.0, atol=0.01)


def test_img_invalid_band_index_raises(tmp_path):
    src = tmp_path / "rad.tif"
    write_radiance_raster(src, [radiance_of(np.full((2, 2), 270.0))])
    with pytest.raises(IndexError):
        img_radiance_to_temperature(src, tmp_path / "temp.tif", band_index=1)
    assert not (tmp_path / "temp.tif").exists()


def test_img_nodata_and_out_of_range_cells_are_nan(tmp_path):
    src, out = tmp_path / "rad.tif", tmp_path / "temp.tif"
    radiance = radiance_of([[270.0, 270.0, 270.0, 270.0]])
    radiance[0, 1] = -9999.0  # nodata
    radiance[0, 2] = radiance_of(350.0)  # hotter than the default table
    write_radiance_raster(src, [radiance], nodata=-9999.0)

    img_radiance_to_temperature(src, out)

    with rasterio.open(out) as dst:
        values = dst.read(1)
        assert values[0, 0] == pytest.approx(270.0, abs=0.01)
        assert np.isnan(values[0, 1])
        assert np.isnan(values[0, 2])
        assert values[0, 3] == pytest.approx(270.0, abs=0.01)
        assert np.isnan(dst.nodata)


def test_img_unflagged_fill_values_become_nan(tmp_path):
    src, out = tmp_path / "rad.tif", tmp_path / "temp.tif"
    radiance = radiance_of(np.full((2, 2), 270.0))
    radiance[1, 1] = -8388608.0
    write_radiance_raster(src, [radiance])
    img_radiance_to_temperature(src, out)
    with rasterio.open(out) as dst:
        assert np.isnan(dst.read(1)[1, 1])


def test_img_uses_custom_band_and_lut(tmp_path):
    band = (8.0, 14.0)
    lut = build_rad2temp_lut(band, (250.0, 350.0))
    src, out = tmp_path / "rad.tif", tmp_path / "temp.tif"
    radiance = np.full((2, 2), band_radiance(320.0, band))
    write_radiance_raster(src, [radiance])
    img_radiance_to_temperature(src, out, wavelength_band=band, rad2temp_lut=lut)
    with rasterio.open(out) as dst:
        np.testing.assert_allclose(dst.read(1), 320.0, atol=0.01)


def test_img_lut_for_different_band_raises(tmp_path):
    lut = build_rad2temp_lut((8.0, 14.0), (250.0, 350.0))
    src = tmp_path / "rad.tif"
    write_radiance_raster(src, [radiance_of(np.full((2, 2), 270.0))])
    with pytest.raises(ValueError, match="LUT was built"):
        img_radiance_to_temperature(src, tmp_path / "temp.tif", rad2temp_lut=lut)
