import numpy as np
import pytest

from thermpy.emissivity import correct_radiance_for_emissivity


def test_scalar_in_scalar_out():
    result = correct_radiance_for_emissivity(9.0, 0.9)
    assert isinstance(result, float)
    assert result == pytest.approx(10.0)


def test_emissivity_of_one_leaves_radiance_unchanged():
    radiance = np.array([1.0, 2.5, 40.0])
    np.testing.assert_allclose(correct_radiance_for_emissivity(radiance, 1.0), radiance)


def test_lower_emissivity_raises_radiance():
    assert correct_radiance_for_emissivity(10.0, 0.5) > 10.0


def test_vector_with_scalar_emissivity():
    result = correct_radiance_for_emissivity([9.0, 18.0, 27.0], 0.9)
    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, [10.0, 20.0, 30.0])


def test_vector_with_vector_emissivity():
    result = correct_radiance_for_emissivity([9.0, 8.0, 5.0], [0.9, 0.8, 0.5])
    np.testing.assert_allclose(result, [10.0, 10.0, 10.0])


def test_2d_array_with_per_pixel_emissivity():
    radiance = np.array([[9.0, 8.0], [5.0, 4.0]])
    emissivity = np.array([[0.9, 0.8], [0.5, 0.4]])
    result = correct_radiance_for_emissivity(radiance, emissivity)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, 10.0)


def test_emissivity_broadcasts_along_axis():
    radiance = np.ones((3, 2))
    result = correct_radiance_for_emissivity(radiance, np.array([1.0, 0.5]))
    np.testing.assert_allclose(result, [[1.0, 2.0]] * 3)


def test_scalar_radiance_with_emissivity_array_returns_array():
    result = correct_radiance_for_emissivity(9.0, np.array([0.9, 0.45]))
    np.testing.assert_allclose(result, [10.0, 20.0])


@pytest.mark.parametrize("bad", [0.0, -0.5, 1.0001, 2.0, np.nan, np.inf])
def test_invalid_emissivity_gives_nan(bad):
    assert np.isnan(correct_radiance_for_emissivity(10.0, bad))


def test_invalid_emissivity_only_affects_its_own_cells():
    result = correct_radiance_for_emissivity(
        np.array([9.0, 9.0, 9.0, 9.0]), np.array([0.9, 0.0, np.nan, 1.0])
    )
    assert result[0] == pytest.approx(10.0)
    assert np.isnan(result[1]) and np.isnan(result[2])
    assert result[3] == pytest.approx(9.0)


def test_nan_radiance_stays_nan():
    assert np.isnan(correct_radiance_for_emissivity(np.nan, 0.9))


def test_no_warnings_on_zero_emissivity(recwarn):
    correct_radiance_for_emissivity(np.ones(3), np.zeros(3))
    assert len(recwarn) == 0


def test_inputs_are_not_modified():
    radiance = np.array([9.0, 8.0])
    emissivity = np.array([0.9, 0.0])
    correct_radiance_for_emissivity(radiance, emissivity)
    np.testing.assert_array_equal(radiance, [9.0, 8.0])
    np.testing.assert_array_equal(emissivity, [0.9, 0.0])


def test_incompatible_shapes_raise_value_error():
    with pytest.raises(ValueError, match="broadcast"):
        correct_radiance_for_emissivity(np.ones((3, 4)), np.ones((4, 3)))
