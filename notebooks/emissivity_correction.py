import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Emissivity correction
    ## From radiant temperature to kinetic temperature

    Converting radiance to temperature with Planck's law (see [From radiance to temperature](radiance_to_temperature.html)) assumes the surface is a **blackbody**, one that emits the maximum possible radiance at its temperature. However, real world materials emit less. The ratio of what a surface emits to what a blackbody at the same temperature would emit is its **emissivity**, $\varepsilon$, a number between 0 and 1.

    When converting from **radiant** to **kinetic** temperature, ignoring **emissivity** results in temperature values that are too low. To get the real-world **kinetic temperature** of the surface, we divide the measured radiance by emissivity, to get a hypothetical blackbody radiance at that temperature, then invert using Planck's law to get the true kinetic temperature:

    $$L_{blackbody} = \frac{L_{measured}}{\varepsilon}$$

    This notebook shows how to apply that correction with `thermpy`, first to single values and then to a thermal image using an emissivity raster, and compares the results on an interactive map.
    """)


@app.cell
def _():
    import tempfile
    from pathlib import Path

    import branca.colormap as bcm
    import folium
    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    from rasterio.enums import Resampling
    from rasterio.transform import array_bounds
    from rasterio.warp import transform_bounds

    from thermpy import constants, emissivity, radiance_utilities, raster_utilities
    from thermpy.radiance_to_temperature import img_radiance_to_temperature

    return (
        Path,
        Resampling,
        array_bounds,
        bcm,
        constants,
        emissivity,
        folium,
        go,
        img_radiance_to_temperature,
        mo,
        np,
        radiance_utilities,
        raster_utilities,
        tempfile,
        transform_bounds,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Correcting single values and arrays

    `correct_radiance_for_emissivity()` works on a scalar, a vector, or a whole raster. Emissivity can be a single value or an array that broadcasts against the radiance. Values that are not a valid emissivity (NaN, $\le 0$ or $> 1$) give NaN instead of a misleading number.
    """)


@app.cell
def _(emissivity, np):
    measured = np.array([6.0, 6.0, 6.0, 6.0])
    surface_emissivity = np.array([1.0, 0.95, 0.90, 0.0])

    print(
        "Converting scalars:",
        emissivity.correct_radiance_for_emissivity(radiance=6.0, emissivity=0.95),
    )
    print(
        "Converting arrays using scalar emissivity:",
        emissivity.correct_radiance_for_emissivity(radiance=measured, emissivity=0.95),
    )
    print(
        "Converting arrays using emissivity array:",
        emissivity.correct_radiance_for_emissivity(
            radiance=measured, emissivity=surface_emissivity
        ),
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A lower emissivity means the surface emitted less than a blackbody, so the corrected radiance it would emit as a blackbody is higher, and so is the temperature. The last element in the example above has an invalid emissivity of 0, which gives NaN.

    ## The sample data

    The sample comes from a 2011 airborne thermal survey of the city of Cedar Falls. See https://arxiv.org/abs/2001.09191 for details. It has two rasters:

    - **`orthoLWIR2075.tif`**: the thermal image, as band-integrated radiance in $W/m^2/sr$.
    - **`emissivity_2075.tif`**: an emissivity raster for the same area. It is derived from land cover classes and is on a coarser spatial resolution than the thermal image.

    Both are in a geographic coordinate system (`EPSG:4326`). The radiance cells that hold no data in the source carry a large negative fill value, which falls outside the look up table and so becomes NaN.

    The radiance is **at-sensor** radiance. It has not been corrected for the atmosphere or calibrated against ground targets, so the absolute temperatures below are lower than the true surface temperatures. The point of this notebook is the effect of emissivity, which is the same size regardless.
    """)


@app.cell
def _(Path, mo):
    notebook_dir = mo.notebook_dir() or Path.cwd()
    data_dir = (notebook_dir / ".." / "data" / "sample_thermal").resolve()
    radiance_path = data_dir / "orthoLWIR2075.tif"
    emissivity_path = data_dir / "emissivity_2075.tif"
    return emissivity_path, radiance_path


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The utility function `raster_utilities.read_raster_band_like()` allows the user to read raster files in the CRS (coordinate system) and spatial resolution of a different dataset. In the example below, since the emissivity raster (which is derived from a landcover raster) is of a different spatial resolution than the thermal image, we use this utility function to normalize it and match the raster image. This normalization allows downstream calculations such as emissivity correction.
    """)


@app.cell
def _(Resampling, emissivity_path, np, radiance_path, raster_utilities):
    radiance = raster_utilities.read_raster_band(radiance_path)
    # The two rasters are on different grids. Resample emissivity onto the radiance grid so that
    # the two can be combined cell by cell. Nearest neighbour keeps class based values intact.
    emissivity_grid = raster_utilities.read_raster_band_like(
        emissivity_path, radiance.profile, resampling=Resampling.nearest
    )

    print("Radiance raster  :", radiance.data.shape, "cells, CRS", radiance.profile["crs"])
    print(
        "Radiance range   :",
        np.nanmin(radiance.data),
        "to",
        np.nanmax(radiance.data),
        "W/m^2/sr",
    )
    print(
        "Emissivity range :",
        np.nanmin(emissivity_grid),
        "to",
        np.nanmax(emissivity_grid),
    )
    return (emissivity_grid,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Converting the image to temperature

    The sensor band and temperature range decide the look up table used to invert Planck's law. Below, we know the thermal image was recorded in the `lwir2_l` band, $8 - 9.2\,\mu m$, and use a LUT from $230\,K$ to $330\,K$ so that the whole range of surface temperatures is covered.

    The `radiance_to_tempearture.img_radiance_to_temperature()` reads a radiance raster, converts it and writes a GeoTIFF on the same grid and in the same spatial reference. We run it twice: once with no emissivity correction, and once with the emissivity correction applied. The emissivity raster does not need to be on the same grid, `thermpy` resamples it.
    """)


@app.cell
def _(
    Path,
    constants,
    emissivity_path,
    img_radiance_to_temperature,
    radiance_path,
    radiance_utilities,
    raster_utilities,
    tempfile,
):
    band = constants.lwir2_l
    lut = radiance_utilities.build_rad2temp_lut(wavelength_bands=band, temperature_band=(230, 330))

    output_dir = Path(tempfile.mkdtemp(prefix="thermpy_"))
    raw_path = img_radiance_to_temperature(
        radiance_path,
        output_dir / "temperature_raw.tif",
        wavelength_band=band,
        rad2temp_lut=lut,
    )
    corrected_path = img_radiance_to_temperature(
        radiance_path,
        output_dir / "temperature_corrected.tif",
        wavelength_band=band,
        rad2temp_lut=lut,
        emissivity_path=emissivity_path,
    )

    raw = raster_utilities.read_raster_band(raw_path)
    corrected = raster_utilities.read_raster_band(corrected_path)
    return corrected, raw


@app.cell
def _(corrected, emissivity_grid, np, raw):
    valid = np.isfinite(raw.data) & np.isfinite(corrected.data)
    difference = corrected.data - raw.data

    print(f"Cells with a temperature : {valid.sum():,} of {valid.size:,}")
    print(f"Mean raw temperature     : {np.nanmean(raw.data[valid]):.2f} K")
    print(f"Mean corrected temp      : {np.nanmean(corrected.data[valid]):.2f} K")
    print(f"Mean emissivity          : {np.nanmean(emissivity_grid[valid]):.3f}")
    print(f"Mean correction          : {np.nanmean(difference[valid]):+.2f} K")
    print(f"Largest correction       : {np.nanmax(difference[valid]):+.2f} K")
    return (valid,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Comparing on a map

    The map below has three layers: the **emissivity** raster, the **raw temperature** that assumes a blackbody, and the **corrected temperature** that accounts for emissivity. Use the layer control at the top right to toggle them. The two temperature layers share one colour scale, so a difference in colour is a real difference in temperature.

    Cells with no valid value are transparent.
    """)


@app.cell(hide_code=True)
def _(np):
    def colorize(values, colormap, vmin, vmax):
        """Map a 2D array to an RGBA image through a branca colormap. NaN cells are transparent."""
        ramp = np.array([colormap.rgba_floats_tuple(v) for v in np.linspace(vmin, vmax, 256)])
        scaled = np.clip((values - vmin) / (vmax - vmin), 0, 1)
        rgba = ramp[np.nan_to_num(scaled * 255, nan=0).astype(np.uint8)]
        rgba[~np.isfinite(values), 3] = 0
        return rgba

    return (colorize,)


@app.cell(hide_code=True)
def _(
    array_bounds,
    bcm,
    colorize,
    corrected,
    emissivity_grid,
    folium,
    mo,
    np,
    raw,
    transform_bounds,
    valid,
):
    profile = raw.profile
    height, width = raw.data.shape
    west, south, east, north = transform_bounds(
        profile["crs"], "EPSG:4326", *array_bounds(height, width, profile["transform"])
    )
    bounds = [[south, west], [north, east]]

    temp_min, temp_max = np.nanpercentile(
        np.concatenate([raw.data[valid], corrected.data[valid]]), [1, 99]
    )
    temp_colormap = bcm.linear.YlOrRd_09.scale(temp_min, temp_max)
    temp_colormap.caption = "Temperature (K)"

    emis_min, emis_max = np.nanpercentile(emissivity_grid[valid], [0, 100])
    emis_colormap = bcm.linear.viridis.scale(emis_min, emis_max)

    layers = [
        (
            f"Emissivity ({emis_min:.2f} to {emis_max:.2f})",
            emissivity_grid,
            emis_colormap,
            emis_min,
            emis_max,
            False,
        ),
        (
            "Raw temperature (blackbody)",
            raw.data,
            temp_colormap,
            temp_min,
            temp_max,
            False,
        ),
        (
            "Corrected temperature",
            corrected.data,
            temp_colormap,
            temp_min,
            temp_max,
            True,
        ),
    ]

    thermal_map = folium.Map(
        location=[(south + north) / 2, (west + east) / 2], zoom_start=18, max_zoom=22
    )
    folium.TileLayer("OpenStreetMap", max_zoom=22, max_native_zoom=19).add_to(thermal_map)
    folium.TileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri, Maxar, Earthstar Geographics",
        name="Satellite",
        max_zoom=22,
        max_native_zoom=19,
        show=False,
    ).add_to(thermal_map)
    for name, values, colormap, vmin, vmax, visible in layers:
        folium.raster_layers.ImageOverlay(
            image=colorize(values, colormap, vmin, vmax),
            bounds=bounds,
            name=name,
            opacity=0.8,
            show=visible,
        ).add_to(thermal_map)
    temp_colormap.add_to(thermal_map)
    thermal_map.fit_bounds(bounds)
    folium.LayerControl(collapsed=False).add_to(thermal_map)

    mo.iframe(thermal_map.get_root().render(), height="650px")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The size of the correction

    The corrected temperatures are higher everywhere the emissivity is below 1. The histogram shows how the whole image shifts. The shift at a cell depends on its emissivity: the lower the emissivity, the larger the correction.
    """)


@app.cell
def _(corrected, go, np, raw, valid):
    bins = np.linspace(np.nanmin(raw.data[valid]) - 1, np.nanmax(corrected.data[valid]) + 1, 120)
    centers = (bins[:-1] + bins[1:]) / 2

    histogram = go.Figure()
    for label, data in [("Raw (blackbody)", raw.data), ("Corrected", corrected.data)]:
        counts, _ = np.histogram(data[valid], bins=bins)
        histogram.add_trace(go.Bar(x=centers, y=counts, name=label, opacity=0.7))
    histogram.update_layout(
        barmode="overlay",
        xaxis_title="Temperature (K)",
        yaxis_title="Number of cells",
        height=380,
    )
    histogram.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How to use this

    ```python
    from thermpy import constants, radiance_utilities
    from thermpy.radiance_to_temperature import img_radiance_to_temperature

    band = constants.lwir2_l
    lut = radiance_utilities.build_rad2temp_lut(band, (230, 330))

    img_radiance_to_temperature(
        "radiance.tif",
        "temperature.tif",
        wavelength_band=band,
        rad2temp_lut=lut,
        emissivity_path="emissivity.tif",
    )
    ```

    The output has the same spatial reference, extent and cell size as the radiance raster. To work with arrays instead of files, use `radiance_to_temperature(radiance, band, lut, emissivity=...)` with a scalar, array or raster data read into a 2D array.
    """)


if __name__ == "__main__":
    app.run()
