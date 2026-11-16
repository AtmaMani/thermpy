import numpy as np
import pytest
import rasterio
import rasterio.transform
import rasterio.warp
from rasterio.crs import CRS
from rasterio.transform import from_origin

from thermpy.raster_utilities import (
    read_raster_band,
    read_raster_band_like,
    write_raster_band,
)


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


# --- read_raster_band_like ---


def test_like_same_grid_returns_same_values(tmp_path):
    ref, other = tmp_path / "ref.tif", tmp_path / "other.tif"
    make_raster(ref, [np.ones((3, 4))])
    data = np.arange(12, dtype=float).reshape(3, 4)
    make_raster(other, [data])
    result = read_raster_band_like(other, read_raster_band(ref).profile)
    np.testing.assert_allclose(result, data)


def test_like_resamples_coarser_source_onto_finer_grid(tmp_path):
    ref, other = tmp_path / "ref.tif", tmp_path / "other.tif"
    make_raster(ref, [np.ones((4, 4))])  # 30 m cells
    coarse = np.array([[1.0, 2.0], [3.0, 4.0]])
    write_coarse(other, coarse, cell=60)  # same extent, 60 m cells
    result = read_raster_band_like(other, read_raster_band(ref).profile)
    assert result.shape == (4, 4)
    expected = np.kron(coarse, np.ones((2, 2)))
    np.testing.assert_allclose(result, expected)


def test_like_cells_outside_source_extent_are_nan(tmp_path):
    ref, other = tmp_path / "ref.tif", tmp_path / "other.tif"
    make_raster(ref, [np.ones((4, 4))])
    write_coarse(other, np.full((1, 2), 7.0), cell=60)  # covers only the top half
    result = read_raster_band_like(other, read_raster_band(ref).profile)
    np.testing.assert_allclose(result[:2], 7.0)
    assert np.isnan(result[2:]).all()


def test_like_source_nodata_is_nan(tmp_path):
    ref, other = tmp_path / "ref.tif", tmp_path / "other.tif"
    make_raster(ref, [np.ones((3, 4))])
    data = np.full((3, 4), 5.0)
    data[1, 2] = -9999.0
    make_raster(other, [data], nodata=-9999.0)
    result = read_raster_band_like(other, read_raster_band(ref).profile)
    assert np.isnan(result[1, 2])
    assert np.count_nonzero(np.isnan(result)) == 1


def test_like_reprojects_from_a_different_crs(tmp_path):
    ref, other = tmp_path / "ref.tif", tmp_path / "other.tif"
    make_raster(ref, [np.ones((5, 5))], crs="EPSG:32615")
    # same ground area, but the source is in geographic coordinates
    with rasterio.open(ref) as src:
        bounds = rasterio.warp.transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    transform = rasterio.transform.from_bounds(*bounds, 20, 20)
    with rasterio.open(
        other,
        "w",
        driver="GTiff",
        height=20,
        width=20,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(np.full((20, 20), 0.95, dtype="float32"), 1)
    result = read_raster_band_like(other, read_raster_band(ref).profile)
    assert result.shape == (5, 5)
    # the edges of a reprojected extent may miss by a cell, the interior must be filled
    np.testing.assert_allclose(result[1:-1, 1:-1], 0.95, rtol=1e-6)


def test_like_band_index_selects_band_and_validates(tmp_path):
    ref, other = tmp_path / "ref.tif", tmp_path / "other.tif"
    make_raster(ref, [np.ones((3, 4))])
    make_raster(other, [np.full((3, 4), 1.0), np.full((3, 4), 2.0)])
    profile = read_raster_band(ref).profile
    np.testing.assert_allclose(read_raster_band_like(other, profile, band_index=1), 2.0)
    with pytest.raises(IndexError, match="out of range"):
        read_raster_band_like(other, profile, band_index=2)


def write_coarse(path, data, cell):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:32615",
        transform=from_origin(500000, 4600000, cell, cell),
    ) as dst:
        dst.write(data.astype("float32"), 1)
