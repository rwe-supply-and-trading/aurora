#!/usr/bin/env python
"""Copyright (c) RWE Supply & Trading GmbH. Licensed under the MIT license.

Bokeh app to browse latents on a global map, drag to zoom, and box-select spatial_location ids.
"""

import argparse
import functools
import json
from collections.abc import Sequence
from typing import Literal

import numpy as np
import xarray as xr

N_LEV = 4
N_LAT = 180
N_LON = 360
# Image origin: west edge of the lon_i=180 patch and south edge of the lat_i=179 patch.
# Patches are offset half a 0.25-degree cell (0.125) from integer degrees because
# Batch.crop drops the -90 row.
IMAGE_X0 = -180.125
IMAGE_Y0 = -89.875
PREVIEW_CELLS = 50

Convention = Literal["geos_json", "true"]


def wrap_lon(lon: np.ndarray | float) -> np.ndarray:
    """Wrap longitudes from 0..360 to [-180, 180).

    Args:
        lon: Longitude(s) in degrees.

    Returns:
        Longitude(s) in [-180, 180).
    """
    return ((np.asarray(lon, dtype=np.float64) + 180.0) % 360.0) - 180.0


def decode_spatial_location(g: np.ndarray | int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split global spatial_location ids into (lev, lat_i, lon_i).

    Inverse of the flattening in forecast_utils.get_spatial_indices_from_bounds.

    Args:
        g: Global flat id(s), ``lev * N_LAT * N_LON + lat_i * N_LON + lon_i``.

    Returns:
        Tuple of integer arrays (lev, lat_i, lon_i).

    Raises:
        ValueError: If any id is outside the 4 x 180 x 360 token grid.
    """
    g = np.asarray(g, dtype=np.int64)
    if np.any(g < 0) or np.any(g >= N_LEV * N_LAT * N_LON):
        raise ValueError("spatial_location outside the 4 x 180 x 360 token grid")
    lev, rem = np.divmod(g, N_LAT * N_LON)
    lat_i, lon_i = np.divmod(rem, N_LON)
    return lev, lat_i, lon_i


def cell_centre(
    lat_i: np.ndarray | int, lon_i: np.ndarray | int, convention: Convention
) -> tuple[np.ndarray, np.ndarray]:
    """Centre (lat, lon) of 1-degree token patches.

    Args:
        lat_i: Patch row index, 0 at the north pole.
        lon_i: Patch column index, 0 at 0 degrees east.
        convention: "geos_json" for the centres forecast_utils assumes when deriving indices,
            "true" for the centre of the four 0.25-degree cells Aurora actually patches.

    Returns:
        Tuple of (lat, lon) arrays, lon in [-180, 180).
    """
    lat_i = np.asarray(lat_i, dtype=np.float64)
    lon_i = np.asarray(lon_i, dtype=np.float64)
    if convention == "geos_json":
        return 89.5 - lat_i, wrap_lon(0.5 + lon_i)
    return 89.625 - lat_i, wrap_lon(0.375 + lon_i)


def patch_bounds(
    lat_i: np.ndarray | int, lon_i: np.ndarray | int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """True cell-edge footprint of 1-degree token patches.

    Args:
        lat_i: Patch row index, 0 at the north pole.
        lon_i: Patch column index, 0 at 0 degrees east.

    Returns:
        Tuple of (bottom, top, left, right) arrays; left/right in [-180, 180] around the centre.
    """
    lat_c, lon_c = cell_centre(lat_i, lon_i, "true")
    return lat_c - 0.5, lat_c + 0.5, lon_c - 0.5, lon_c + 0.5


def cells_in_box(
    spatial_locations: np.ndarray,
    lat_range: tuple[float, float],
    lon_range: tuple[float, float],
    level: int | None,
) -> np.ndarray:
    """Store positions whose geos.json-convention centre lies in a lat/lon box.

    Uses the same inclusive centre-in-box rule as get_spatial_indices_from_bounds.

    Args:
        spatial_locations: Global ids in store order.
        lat_range: (min, max) latitude.
        lon_range: (min, max) longitude in [-180, 180]; min > max wraps across 180.
        level: Latent level to keep, or None for all levels.

    Returns:
        Sorted store positions (indices into spatial_locations).
    """
    lev, lat_i, lon_i = decode_spatial_location(spatial_locations)
    lat_c, lon_c = cell_centre(lat_i, lon_i, "geos_json")
    lat_min, lat_max = lat_range
    lon_min, lon_max = lon_range
    lat_ok = (lat_c >= lat_min) & (lat_c <= lat_max)
    if lon_min <= lon_max:
        lon_ok = (lon_c >= lon_min) & (lon_c <= lon_max)
    else:
        lon_ok = (lon_c >= lon_min) | (lon_c <= lon_max)
    mask = lat_ok & lon_ok
    if level is not None:
        mask &= lev == level
    return np.flatnonzero(mask)


def snap_box(
    lat_range: tuple[float, float], lon_range: tuple[float, float]
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Snap a box outward to the true edges of the patches whose centres it contains.

    The snapped box selects exactly the same cells under cells_in_box.

    Args:
        lat_range: (min, max) latitude.
        lon_range: (min, max) longitude in [-180, 180]; min > max wraps across 180.

    Returns:
        Snapped (lat_range, lon_range), or None if no patch centre is inside the box.
    """
    lat_c = 89.5 - np.arange(N_LAT, dtype=np.float64)
    lon_c = np.sort(wrap_lon(0.5 + np.arange(N_LON, dtype=np.float64)))
    lat_min, lat_max = lat_range
    lon_min, lon_max = lon_range
    lats = lat_c[(lat_c >= lat_min) & (lat_c <= lat_max)]
    if lon_min <= lon_max:
        east = lon_c[(lon_c >= lon_min) & (lon_c <= lon_max)]
        west = lon_c[:0]
    else:
        east = lon_c[lon_c >= lon_min]
        west = lon_c[lon_c <= lon_max]
    if lats.size == 0 or east.size + west.size == 0:
        return None
    # geos.json centre -> true patch edges: lat (-0.375, +0.625), lon (-0.625, +0.375).
    snapped_lat = (float(lats.min()) - 0.375, float(lats.max()) + 0.625)
    if east.size + west.size == N_LON:
        snapped_lon = (IMAGE_X0, IMAGE_X0 + N_LON)
    elif east.size and west.size:
        snapped_lon = (float(east.min()) - 0.625, float(west.max()) + 0.375)
    else:
        part = east if east.size else west
        snapped_lon = (float(part.min()) - 0.625, float(part.max()) + 0.375)
    return snapped_lat, snapped_lon


def box_quads(
    lat_range: tuple[float, float], lon_range: tuple[float, float]
) -> dict[str, list[float]]:
    """Quad columns for drawing a box, split in two when it wraps across 180 degrees.

    Args:
        lat_range: (min, max) latitude.
        lon_range: (min, max) longitude; min > max wraps.

    Returns:
        Dict of bottom/top/left/right lists for a ColumnDataSource.
    """
    lon_min, lon_max = lon_range
    if lon_min <= lon_max:
        spans = [(lon_min, lon_max)]
    else:
        spans = [(lon_min, IMAGE_X0 + N_LON), (IMAGE_X0, lon_max)]
    return {
        "bottom": [lat_range[0]] * len(spans),
        "top": [lat_range[1]] * len(spans),
        "left": [s[0] for s in spans],
        "right": [s[1] for s in spans],
    }


def validate_box(
    lat_min: float | None, lat_max: float | None, lon_min: float | None, lon_max: float | None
) -> str | None:
    """Check typed box values.

    Args:
        lat_min: Southern edge.
        lat_max: Northern edge.
        lon_min: Western edge; greater than lon_max for a box across 180 degrees.
        lon_max: Eastern edge.

    Returns:
        An error message, or None if the box is usable.
    """
    if lat_min is None or lat_max is None or lon_min is None or lon_max is None:
        return "Fill in all four values."
    if not (-90 <= lat_min < lat_max <= 90):
        return "Need -90 <= lat min < lat max <= 90."
    if not (-180 <= lon_min <= 180 and -180 <= lon_max <= 180):
        return "Longitudes must be in [-180, 180]."
    if lon_min == lon_max:
        return "lon min and lon max must differ (lon min > lon max crosses 180)."
    return None


def build_selection(
    *,
    spatial_locations: np.ndarray,
    lat_range: tuple[float, float],
    lon_range: tuple[float, float],
    level: int,
    geo: str | None,
    store: str,
) -> dict:
    """Describe the cells of one level inside a box, plus the same footprint on all levels.

    Args:
        spatial_locations: Global ids in store order.
        lat_range: (min, max) latitude of the box.
        lon_range: (min, max) longitude of the box in [-180, 180].
        level: Latent level shown on the map.
        geo: catalog store name, or None for a store given by path.
        store: Store path.

    Returns:
        JSON-serialisable selection description.
    """
    spatial_locations = np.asarray(spatial_locations, dtype=np.int64)
    positions = cells_in_box(spatial_locations, lat_range, lon_range, level)
    all_positions = cells_in_box(spatial_locations, lat_range, lon_range, None)

    g = spatial_locations[positions]
    lev, lat_i, lon_i = decode_spatial_location(g)
    lat_g, lon_g = cell_centre(lat_i, lon_i, "geos_json")
    lat_t, lon_t = cell_centre(lat_i, lon_i, "true")
    bottom, top, left, right = patch_bounds(lat_i, lon_i)

    cells = [
        {
            "spatial_location": int(g[k]),
            "store_pos": int(positions[k]),
            "lev": int(lev[k]),
            "lat_i": int(lat_i[k]),
            "lon_i": int(lon_i[k]),
            "centre_geos_json": [float(lat_g[k]), float(lon_g[k])],
            "centre_true": [float(lat_t[k]), float(lon_t[k])],
            "lat_bounds": [float(bottom[k]), float(top[k])],
            "lon_bounds": [float(left[k]), float(right[k])],
        }
        for k in range(len(positions))
    ]
    return {
        "geo": geo,
        "store": store,
        "box": {
            "lat_range": [float(lat_range[0]), float(lat_range[1])],
            "lon_range": [float(lon_range[0]), float(lon_range[1])],
        },
        "level": level,
        "n_cells": len(cells),
        "cells": cells,
        "spatial_location_all_levels": sorted(int(x) for x in spatial_locations[all_positions]),
    }


def preview_json(selection: dict, max_cells: int = PREVIEW_CELLS) -> str:
    """Indented JSON with the cell list truncated for on-page display.

    Args:
        selection: Output of build_selection.
        max_cells: Cells to keep in the preview.

    Returns:
        JSON text; notes how many cells were left out when truncated.
    """
    if selection["n_cells"] <= max_cells:
        return json.dumps(selection, indent=1)
    shown = dict(selection, cells=selection["cells"][:max_cells])
    shown["spatial_location_all_levels"] = (
        f"<{len(selection['spatial_location_all_levels'])} ids, see download>"
    )
    note = f"// showing {max_cells} of {selection['n_cells']} cells; Download JSON has all\n"
    return note + json.dumps(shown, indent=1)


def level_image(values: np.ndarray, spatial_locations: np.ndarray, level: int) -> np.ndarray:
    """Scatter one level's values into a global image, NaN where the store has no cell.

    Args:
        values: One value per spatial_location, in store order.
        spatial_locations: Global ids in store order.
        level: Latent level to draw.

    Returns:
        (N_LAT, N_LON) float32 array, row 0 southernmost, column 0 at IMAGE_X0.
    """
    img = np.full((N_LAT, N_LON), np.nan, dtype=np.float32)
    lev, lat_i, lon_i = decode_spatial_location(spatial_locations)
    mask = lev == level
    img[N_LAT - 1 - lat_i[mask], (lon_i[mask] + N_LON // 2) % N_LON] = values[mask]
    return img


class LatentReader:
    """Reads one feature map at a time from a latent store, caching whole store chunks."""

    def __init__(self, ds: xr.Dataset, cache_blocks: int = 8) -> None:
        """Wrap an opened latent dataset.

        Args:
            ds: Dataset with ``lv(init_time, lead_time, spatial_location, feature)``.
            cache_blocks: Number of store chunks to keep in memory.
        """
        self.ds = ds
        self.lead_times = [int(x) for x in ds.lead_time.values]
        chunks = ds.lv.encoding.get("chunks") or ds.lv.shape
        self.lead_block = int(chunks[1])
        self.feature_block = int(chunks[3])
        self._block = functools.lru_cache(maxsize=cache_blocks)(self._read_block)

    def _read_block(self, init_pos: int, lead_blk: int, feature_blk: int) -> np.ndarray:
        """Load one store chunk as (lead_block, spatial_location, feature_block)."""
        lead0 = lead_blk * self.lead_block
        feature0 = feature_blk * self.feature_block
        return self.ds.lv.isel(
            init_time=init_pos,
            lead_time=slice(lead0, lead0 + self.lead_block),
            feature=slice(feature0, feature0 + self.feature_block),
        ).values

    def values(self, *, init_pos: int, lead_time: int, feature: int) -> np.ndarray:
        """Latent values for every spatial_location in store order.

        Args:
            init_pos: Position along init_time.
            lead_time: Lead time value in hours (a value of the lead_time coordinate).
            feature: Feature index.

        Returns:
            1-D array of length spatial_location.
        """
        lead_pos = self.lead_times.index(lead_time)
        block = self._block(init_pos, lead_pos // self.lead_block, feature // self.feature_block)
        return block[lead_pos % self.lead_block, :, feature % self.feature_block]


Lines = tuple[list[list[float]], list[list[float]]]

# label -> (Natural Earth category, dataset name, colour, width, dash)
OVERLAYS: dict[str, tuple[str, str, str, float, str]] = {
    "coastlines": ("physical", "coastline", "black", 0.8, "solid"),
    "country borders": ("cultural", "admin_0_boundary_lines_land", "black", 0.8, "solid"),
    "state lines": ("cultural", "admin_1_states_provinces_lines", "dimgray", 0.5, "dashed"),
}


def load_natural_earth_lines(category: str, name: str, tolerance: float = 0.02) -> Lines:
    """Global Natural Earth 10m line layer, simplified to keep the page light.

    Args:
        category: Natural Earth category, "physical" or "cultural".
        name: Dataset name, e.g. "coastline" or "admin_1_states_provinces_lines".
        tolerance: Shapely simplify tolerance in degrees.

    Returns:
        Tuple of (xs, ys) line lists for a Bokeh multi_line.
    """
    import cartopy.io.shapereader as shpreader

    path = shpreader.natural_earth(resolution="10m", category=category, name=name)
    xs: list[list[float]] = []
    ys: list[list[float]] = []
    for geom in shpreader.Reader(path).geometries():
        simple = geom.simplify(tolerance)
        for line in getattr(simple, "geoms", [simple]):
            x, y = line.xy
            xs.append(list(x))
            ys.append(list(y))
    return xs, ys


def load_overlays(tolerance: float = 0.02) -> dict[str, Lines]:
    """Load every OVERLAYS layer.

    Args:
        tolerance: Shapely simplify tolerance in degrees.

    Returns:
        Dict of label -> (xs, ys).
    """
    return {
        label: load_natural_earth_lines(category, name, tolerance)
        for label, (category, name, *_style) in OVERLAYS.items()
    }


def make_document(
    doc, *, reader: LatentReader, geo: str | None, store: str, overlays: dict[str, Lines]
) -> None:
    """Build one Bokeh session: global map, controls and selection output.

    Args:
        doc: Bokeh Document for the session.
        reader: Shared latent reader.
        geo: catalog store name, or None for a store given by path.
        store: Store path.
        overlays: Line layers keyed by OVERLAYS label, from load_overlays.
    """
    from bokeh.events import SelectionGeometry
    from bokeh.layouts import column, row
    from bokeh.models import (
        BoxSelectTool,
        BoxZoomTool,
        Button,
        CheckboxGroup,
        ColorBar,
        ColumnDataSource,
        CustomJS,
        Div,
        HoverTool,
        LinearColorMapper,
        NumericInput,
        PreText,
        RadioButtonGroup,
        Select,
        Slider,
        Spinner,
    )
    from bokeh.palettes import Viridis256
    from bokeh.plotting import figure

    ds = reader.ds
    spatial_locations = ds.spatial_location.values.astype(np.int64)
    init_times = ds.init_time.values
    n_feature = ds.sizes["feature"]
    levels = sorted({int(x) for x in decode_spatial_location(spatial_locations)[0]})

    def index_slider(title: str, n: int) -> Slider:
        """Position slider; disabled when there is only one position."""
        return Slider(title=title, start=0, end=max(n - 1, 1), value=0, step=1, disabled=n == 1)

    init_slider = index_slider("init_time index", len(init_times))
    lead_slider = index_slider("lead_time index", len(reader.lead_times))
    position_label = Div()
    level_select = Select(
        title="latent level", value=str(levels[0]), options=[str(x) for x in levels]
    )
    feature_spinner = Spinner(
        title="feature", low=0, high=n_feature - 1, step=1, value=0, width=120
    )
    lock_colour = CheckboxGroup(labels=["lock colour range"], active=[])
    drag_mode = RadioButtonGroup(labels=["Drag to zoom", "Drag to select"], active=0)
    output = PreText(
        text="Switch to 'Drag to select' and drag a box to select cells.", width=900, height=300
    )
    full_json = PreText(text="", visible=False)
    download = Button(label="Download JSON", button_type="primary")

    def coord_input(title: str) -> NumericInput:
        """Float input for one box edge."""
        return NumericInput(title=title, mode="float", value=None, width=95)

    lat_min_in = coord_input("lat min")
    lat_max_in = coord_input("lat max")
    lon_min_in = coord_input("lon min")
    lon_max_in = coord_input("lon max")
    apply_box = Button(label="Select & zoom to box")
    box_message = Div()

    image_source = ColumnDataSource(data={"image": [np.full((N_LAT, N_LON), np.nan)]})
    selected_source = ColumnDataSource(data={"bottom": [], "top": [], "left": [], "right": []})
    box_source = ColumnDataSource(data={"bottom": [], "top": [], "left": [], "right": []})
    mapper = LinearColorMapper(palette=Viridis256, nan_color="rgba(0, 0, 0, 0)")

    p = figure(
        title=f"{geo or store}: lv",
        x_axis_label="longitude",
        y_axis_label="latitude",
        match_aspect=True,
        width=1100,
        height=600,
        tools="pan,wheel_zoom,reset,save",
        output_backend="webgl",
    )
    p.x_range.bounds = (IMAGE_X0, IMAGE_X0 + N_LON)
    p.y_range.bounds = (IMAGE_Y0, IMAGE_Y0 + N_LAT)
    image = p.image(
        source=image_source,
        image="image",
        x=IMAGE_X0,
        y=IMAGE_Y0,
        dw=N_LON,
        dh=N_LAT,
        color_mapper=mapper,
    )
    overlay_renderers = []
    for label, (xs, ys) in overlays.items():
        _category, _name, colour, width, dash = OVERLAYS[label]
        overlay_renderers.append(
            p.multi_line(xs=xs, ys=ys, line_color=colour, line_width=width, line_dash=dash)
        )
    show_overlays = CheckboxGroup(
        labels=list(overlays), active=list(range(len(overlays))), inline=True
    )
    selected_quads = p.quad(
        source=selected_source,
        bottom="bottom",
        top="top",
        left="left",
        right="right",
        fill_alpha=0.0,
        line_color="red",
        line_width=1.5,
        nonselection_line_alpha=1.0,
        nonselection_fill_alpha=0.0,
    )
    p.quad(
        source=box_source,
        bottom="bottom",
        top="top",
        left="left",
        right="right",
        fill_alpha=0.0,
        line_color="black",
        line_width=2,
        line_dash="dashed",
    )
    box_zoom = BoxZoomTool(match_aspect=True)
    # SelectionGeometry fires whatever the hit test finds, so the outline layer is enough.
    box_select = BoxSelectTool(renderers=[selected_quads])
    p.add_tools(
        box_zoom,
        box_select,
        HoverTool(
            renderers=[image],
            tooltips=[("lon, lat", "$x{0.00}, $y{0.00}"), ("value", "@image{0.0000}")],
        ),
    )
    p.toolbar.active_drag = box_zoom
    p.add_layout(ColorBar(color_mapper=mapper), "right")

    last_box: dict[str, tuple[float, float] | None] = {
        "lat": None,
        "lon": None,
        "requested_lat": None,
        "requested_lon": None,
    }

    def refresh() -> None:
        """Redraw the map for the current widget values."""
        init_pos = int(init_slider.value)
        lead_time = reader.lead_times[int(lead_slider.value)]
        position_label.text = (
            f"init_time <b>{np.datetime_as_string(init_times[init_pos], unit='m')}</b>, "
            f"lead <b>{lead_time} h</b>"
        )
        values = reader.values(
            init_pos=init_pos, lead_time=lead_time, feature=int(feature_spinner.value)
        )
        img = level_image(values, spatial_locations, int(level_select.value))
        image_source.data = {"image": [img]}
        if 0 not in lock_colour.active:
            mapper.low = float(np.nanmin(img))
            mapper.high = float(np.nanmax(img))
        apply_selection()

    def on_widget(attr: str, old: object, new: object) -> None:
        """Widget callback; Bokeh requires the (attr, old, new) signature."""
        refresh()

    def on_overlays(attr: str, old: object, new: object) -> None:
        """Show only the ticked line layers."""
        for k, renderer in enumerate(overlay_renderers):
            renderer.visible = k in show_overlays.active

    def on_drag_mode(attr: str, old: object, new: object) -> None:
        """Switch the active drag tool between box zoom and box select."""
        p.toolbar.active_drag = box_zoom if drag_mode.active == 0 else box_select

    def apply_selection() -> None:
        """Recompute the selection for the last drawn box on the current level."""
        if last_box["lat"] is None or last_box["lon"] is None:
            return
        selection = build_selection(
            spatial_locations=spatial_locations,
            lat_range=last_box["lat"],
            lon_range=last_box["lon"],
            level=int(level_select.value),
            geo=geo,
            store=store,
        )
        selection["requested_box"] = {
            "lat_range": list(last_box["requested_lat"] or last_box["lat"]),
            "lon_range": list(last_box["requested_lon"] or last_box["lon"]),
        }
        cells = selection["cells"]
        selected_source.data = {
            "bottom": [c["lat_bounds"][0] for c in cells],
            "top": [c["lat_bounds"][1] for c in cells],
            "left": [c["lon_bounds"][0] for c in cells],
            "right": [c["lon_bounds"][1] for c in cells],
        }
        selected_source.selected.indices = []
        output.text = preview_json(selection)
        full_json.text = json.dumps(selection, indent=1)

    def set_box(lat_range: tuple[float, float], lon_range: tuple[float, float], zoom: bool) -> None:
        """Snap a requested box, draw it, fill the inputs and select its cells."""
        snapped = snap_box(lat_range, lon_range)
        if snapped is None:
            box_message.text = "No cell centres inside that box; nothing selected."
            return
        box_message.text = ""
        last_box["requested_lat"], last_box["requested_lon"] = lat_range, lon_range
        last_box["lat"], last_box["lon"] = snapped
        lat_min_in.value, lat_max_in.value = snapped[0]
        lon_min_in.value, lon_max_in.value = snapped[1]
        box_source.data = box_quads(*snapped)
        apply_selection()
        if zoom:
            (south, north), (west, east) = snapped
            if west > east:
                west, east = IMAGE_X0, IMAGE_X0 + N_LON
            pad = max(north - south, east - west) * 0.1 + 1.0
            p.x_range.start = max(west - pad, IMAGE_X0)
            p.x_range.end = min(east + pad, IMAGE_X0 + N_LON)
            p.y_range.start = max(south - pad, IMAGE_Y0)
            p.y_range.end = min(north + pad, IMAGE_Y0 + N_LAT)

    def on_box(event: SelectionGeometry) -> None:
        """Snap and select the dragged box."""
        if not event.final or event.geometry.get("type") != "rect":
            return
        geom = event.geometry
        x0, x1 = sorted((float(geom["x0"]), float(geom["x1"])))
        y0, y1 = sorted((float(geom["y0"]), float(geom["y1"])))
        set_box((y0, y1), (x0, x1), zoom=False)

    def on_apply_box() -> None:
        """Validate the typed box, then snap, select and zoom to it."""
        values = (lat_min_in.value, lat_max_in.value, lon_min_in.value, lon_max_in.value)
        error = validate_box(*values)
        if error is not None:
            box_message.text = error
            return
        lat_min, lat_max, lon_min, lon_max = (float(v) for v in values)
        set_box((lat_min, lat_max), (lon_min, lon_max), zoom=True)

    for widget in (init_slider, lead_slider):
        widget.on_change("value_throttled", on_widget)
    for widget in (level_select, feature_spinner):
        widget.on_change("value", on_widget)
    lock_colour.on_change("active", on_widget)
    drag_mode.on_change("active", on_drag_mode)
    show_overlays.on_change("active", on_overlays)
    p.on_event(SelectionGeometry, on_box)
    apply_box.on_click(on_apply_box)
    download.js_on_click(
        CustomJS(
            args={"out": full_json},
            code="""
            if (!out.text) { return; }
            const blob = new Blob([out.text], {type: "application/json"});
            const a = document.createElement("a");
            a.href = URL.createObjectURL(blob);
            a.download = "latent_selection.json";
            a.click();
            URL.revokeObjectURL(a.href);
            """,
        )
    )

    help_text = Div(
        text=(
            "Grey/transparent areas have no latents in this store. A cell is selected when its "
            "geos.json-convention centre lies inside the box (same rule as "
            "<code>get_spatial_indices_from_bounds</code>), and the box (dashed) snaps outward "
            "to those cells' true 1&deg; edges, offset 0.125&deg; from the centres. For a box "
            "across 180&deg;, set lon min &gt; lon max."
        ),
        width=300,
    )
    controls = column(
        drag_mode,
        row(lat_min_in, lat_max_in),
        row(lon_min_in, lon_max_in),
        apply_box,
        box_message,
        init_slider,
        lead_slider,
        position_label,
        level_select,
        feature_spinner,
        lock_colour,
        show_overlays,
        help_text,
        download,
        full_json,
    )
    refresh()
    doc.add_root(column(row(p, controls), output))
    doc.title = f"Latent map: {geo or 'local store'}"


def open_latent_store(geo: str | None, store: str | None) -> tuple[xr.Dataset, str]:
    """Open a latent store from a catalog v1p5 store name or a local zarr path.

    Args:
        geo: v1p5 store name from latents/catalog.toml.
        store: Local zarr path.

    Returns:
        Tuple of (dataset, store path).

    Raises:
        ValueError: Unless exactly one of geo and store is given.
    """
    if store is not None and geo is None:
        return xr.open_zarr(store, consolidated=False, chunks=None), store
    if geo is None or store is not None:
        raise ValueError("pass exactly one of geo or store")

    import catalog
    from obstore_utils import open_s3_zarr_store

    g = catalog.geo(geo)
    ds = xr.open_zarr(
        open_s3_zarr_store(g["store"], profile=g.get("profile"), read_only=True),
        consolidated=False,
        chunks=None,
    )
    return ds, g["store"]


def main(geo: str | None, store: str | None, port: int, allow_websocket_origin: list[str]) -> None:
    """Open the latent store and serve the map app.

    Args:
        geo: v1p5 store name from latents/catalog.toml.
        store: Local zarr path, used instead of geo.
        port: Port for the Bokeh server.
        allow_websocket_origin: Host:port origins allowed to connect.
    """
    from bokeh.server.server import Server

    ds, store_path = open_latent_store(geo, store)
    reader = LatentReader(ds)
    overlays = load_overlays()

    server = Server(
        {
            "/": functools.partial(
                make_document, reader=reader, geo=geo, store=store_path, overlays=overlays
            )
        },
        port=port,
        allow_websocket_origin=allow_websocket_origin,
    )
    server.start()
    print(f"Serving {store_path} at http://localhost:{port}/")
    server.io_loop.start()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Arguments to parse; defaults to sys.argv.

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--geo", type=str, default=None, help="v1p5 store from catalog.toml, e.g. uk_a15_era5"
    )
    source.add_argument("--store", type=str, default=None, help="local latent zarr path")
    parser.add_argument("--port", type=int, default=5006)
    parser.add_argument(
        "--allow-websocket-origin",
        type=str,
        nargs="+",
        default=None,
        help="Allowed browser origins; defaults to localhost:<port>",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    main(
        geo=args.geo,
        store=args.store,
        port=args.port,
        allow_websocket_origin=args.allow_websocket_origin or [f"localhost:{args.port}"],
    )
