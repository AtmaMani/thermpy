import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from thermpy.raster_utilities import read_raster_band, write_raster_band


def make_raster(path, bands, nodata=None, crs="EPSG:32615", dtype="float32"):
    bands = np.asarray(bands)
    transform = from_origin(500000, 4600000, 30, 30)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=bands.shape[1],
        width=bands.shape[2],
        count=bands.shape[0],
        dtype=dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(bands.astype(dtype))
    return transform


def test_read_defaults_to_first_band(tmp_path):
    path = tmp_path / "in.tif"
    make_raster(path, [np.full((3, 4), 1.0), np.full((3, 4), 2.0)])
    band = read_raster_band(path)
    assert band.data.shape == (3, 4)
    assert band.data.dtype == np.float64
    assert np.all(band.data == 1.0)


def test_read_selects_band_by_zero_based_index(tmp_path):
    path = tmp_path / "in.tif"
    make_raster(path, [np.full((3, 4), 1.0), np.full((3, 4), 2.0)])
    assert np.all(read_raster_band(path, band_index=1).data == 2.0)


@pytest.mark.parametrize("band_index", [-1, 2])
def test_read_invalid_band_index_raises(tmp_path, band_index):
    path = tmp_path / "in.tif"
    make_raster(path, [np.ones((3, 4)), np.ones((3, 4))])
    with pytest.raises(IndexError, match="out of range"):
        read_raster_band(path, band_index=band_index)


def test_read_converts_nodata_to_nan(tmp_path):
    path = tmp_path / "in.tif"
    data = np.array([[1.0, -9999.0], [3.0, 4.0]])
    make_raster(path, [data], nodata=-9999.0)
    result = read_raster_band(path).data
    assert np.isnan(result[0, 1])
    assert np.count_nonzero(np.isnan(result)) == 1


def test_read_returns_source_profile(tmp_path):
    path = tmp_path / "in.tif"
    transform = make_raster(path, [np.ones((3, 4))])
    profile = read_raster_band(path).profile
    assert profile["crs"] == CRS.from_epsg(32615)
    assert profile["transform"] == transform
    assert (profile["height"], profile["width"]) == (3, 4)


def test_write_round_trip_preserves_grid_and_marks_nan_as_nodata(tmp_path):
    src = tmp_path / "in.tif"
    transform = make_raster(src, [np.ones((3, 4))])
    band = read_raster_band(src)
    data = np.arange(12, dtype=float).reshape(3, 4)
    data[1, 1] = np.nan

    out = write_raster_band(tmp_path / "out.tif", data, band.profile)

    with rasterio.open(out) as dst:
        assert dst.count == 1
        assert dst.dtypes == ("float32",)
        assert dst.crs == CRS.from_epsg(32615)
        assert dst.transform == transform
        assert np.isnan(dst.nodata)
        values = dst.read(1)
        assert np.isnan(values[1, 1])
        assert dst.read_masks(1)[1, 1] == 0
    np.testing.assert_allclose(np.delete(values.ravel(), 5), np.delete(data.ravel(), 5))


def test_write_with_numeric_nodata(tmp_path):
    src = tmp_path / "in.tif"
    make_raster(src, [np.ones((2, 2))])
    data = np.array([[1.0, np.nan], [3.0, 4.0]])
    out = write_raster_band(
        tmp_path / "out.tif", data, read_raster_band(src).profile, nodata=-9999.0
    )
    with rasterio.open(out) as dst:
        assert dst.nodata == -9999.0
        assert dst.read(1)[0, 1] == -9999.0


def test_write_rejects_shape_mismatch(tmp_path):
    src = tmp_path / "in.tif"
    make_raster(src, [np.ones((3, 4))])
    with pytest.raises(ValueError, match="shape"):
        write_raster_band(tmp_path / "out.tif", np.ones((4, 3)), read_raster_band(src).profile)


def test_write_from_multiband_integer_source(tmp_path):
    src = tmp_path / "in.tif"
    make_raster(src, [np.ones((3, 4)), np.ones((3, 4))], dtype="uint16")
    profile = read_raster_band(src).profile
    out = write_raster_band(tmp_path / "out.tif", np.ones((3, 4)), profile)
    with rasterio.open(out) as dst:
        assert dst.count == 1
        assert dst.dtypes == ("float32",)
