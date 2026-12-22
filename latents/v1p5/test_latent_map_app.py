"""Tests for latent_map_app geometry, selection and reading."""

import json

import catalog
import numpy as np
import pytest
import xarray as xr
from forecast_utils import get_spatial_indices_from_bounds
from latent_map_app import (
    IMAGE_X0,
    IMAGE_Y0,
    OVERLAYS,
    LatentReader,
    box_quads,
    build_selection,
    cell_centre,
    cells_in_box,
    decode_spatial_location,
    level_image,
    load_overlays,
    make_document,
    open_latent_store,
    parse_args,
    patch_bounds,
    preview_json,
    snap_box,
    validate_box,
    wrap_lon,
)

UK = catalog.geo("uk_a15_era5")
UK_INDICES = np.asarray(catalog.derive_indices(UK), dtype=np.int64)


def test_wrap_lon() -> None:
    """0..360 maps to [-180, 180)."""
    np.testing.assert_allclose(wrap_lon([0.0, 179.5, 180.0, 359.5]), [0.0, 179.5, -180.0, -0.5])


def test_decode_round_trip() -> None:
    """Decoding inverts the lev/lat/lon flattening."""
    lev, lat_i, lon_i = decode_spatial_location(np.array([0, 361, 2 * 64800 + 5 * 360 + 7]))
    assert lev.tolist() == [0, 0, 2]
    assert lat_i.tolist() == [0, 1, 5]
    assert lon_i.tolist() == [0, 1, 7]


@pytest.mark.parametrize("bad", [-1, 4 * 180 * 360])
def test_decode_rejects_out_of_grid(bad: int) -> None:
    """Ids outside the token grid raise."""
    with pytest.raises(ValueError):
        decode_spatial_location(bad)


def test_uk_indices_decode_to_uk_box() -> None:
    """The UK store's indices are 4 levels x 16 x 16 inside the UK bounds."""
    lev, lat_i, lon_i = decode_spatial_location(UK_INDICES)
    assert sorted(set(lev.tolist())) == [0, 1, 2, 3]
    assert len(set(lat_i.tolist())) == 16
    assert len(set(lon_i.tolist())) == 16
    lat_c, lon_c = cell_centre(lat_i, lon_i, "geos_json")
    assert lat_c.min() >= UK["lat_range"][0] and lat_c.max() <= UK["lat_range"][1]
    assert lon_c.min() >= UK["lon_range"][0] and lon_c.max() <= UK["lon_range"][1]


def test_centres_and_bounds_first_patch() -> None:
    """Patch (0, 0) spans grid cells 90..89.25N, 0..0.75E; geos.json centre is 0.125 off."""
    assert [float(x) for x in cell_centre(0, 0, "geos_json")] == [89.5, 0.5]
    assert [float(x) for x in cell_centre(0, 0, "true")] == [89.625, 0.375]
    bottom, top, left, right = patch_bounds(0, 0)
    assert [float(bottom), float(top), float(left), float(right)] == [89.125, 90.125, -0.125, 0.875]


def test_bounds_wrap_west_of_greenwich() -> None:
    """The last column sits just west of 0 degrees."""
    _, _, left, right = patch_bounds(0, 359)
    assert [float(left), float(right)] == [-1.125, -0.125]


ALL_LEVEL_GRID = np.arange(4 * 180 * 360, dtype=np.int64)


@pytest.mark.parametrize(
    ("lat_range", "lon_range"),
    [
        ((46.0, 62.0), (-12.0, 4.0)),
        ((50.2, 53.7), (-3.3, 1.9)),
        ((10.0, 12.0), (178.0, -178.0)),
        ((-5.0, 5.0), (100.0, 110.0)),
    ],
)
def test_cells_in_box_matches_forecast_utils(
    lat_range: tuple[float, float], lon_range: tuple[float, float]
) -> None:
    """All-level selection on the full grid equals get_spatial_indices_from_bounds."""
    positions = cells_in_box(ALL_LEVEL_GRID, lat_range, lon_range, None)
    expected = get_spatial_indices_from_bounds(lat_range=lat_range, lon_range=lon_range)
    np.testing.assert_array_equal(ALL_LEVEL_GRID[positions], expected)


def test_full_uk_box_reproduces_geos_json() -> None:
    """Selecting the UK bounds on level 0 gives 256 cells and the UK store's index list."""
    sel = build_selection(
        spatial_locations=UK_INDICES,
        lat_range=tuple(UK["lat_range"]),
        lon_range=tuple(UK["lon_range"]),
        level=0,
        geo="uk",
        store=UK["store"],
    )
    assert sel["n_cells"] == 256
    assert all(c["lev"] == 0 for c in sel["cells"])
    assert sel["spatial_location_all_levels"] == UK_INDICES.tolist()
    json.dumps(sel)


def test_build_selection_cell_fields() -> None:
    """A one-cell box reports positions, both centres and the footprint."""
    sel = build_selection(
        spatial_locations=UK_INDICES,
        lat_range=(51.3, 51.7),
        lon_range=(-0.6, -0.4),
        level=2,
        geo="uk",
        store="s3://x",
    )
    assert sel["n_cells"] == 1
    cell = sel["cells"][0]
    assert cell["centre_geos_json"] == [51.5, -0.5]
    assert cell["centre_true"] == [51.625, -0.625]
    assert cell["lat_bounds"] == [51.125, 52.125]
    assert cell["lon_bounds"] == [-1.125, -0.125]
    assert UK_INDICES[cell["store_pos"]] == cell["spatial_location"]
    assert cell["lev"] == 2
    assert len(sel["spatial_location_all_levels"]) == 4


def test_empty_box() -> None:
    """A box between centres selects nothing."""
    sel = build_selection(
        spatial_locations=UK_INDICES,
        lat_range=(51.6, 51.9),
        lon_range=(-0.4, -0.1),
        level=0,
        geo="uk",
        store="s3://x",
    )
    assert sel["n_cells"] == 0
    assert sel["spatial_location_all_levels"] == []


def _lv_dataset(lv: np.ndarray, spatial_locations: np.ndarray, chunks: tuple) -> xr.Dataset:
    """In-memory latent dataset with a store-like chunk encoding."""
    n_init, n_lead = lv.shape[:2]
    ds = xr.Dataset(
        {"lv": (("init_time", "lead_time", "spatial_location", "feature"), lv)},
        coords={
            "init_time": np.datetime64("2021-01-01T00", "ns")
            + np.arange(n_init) * np.timedelta64(6, "h"),
            "lead_time": np.arange(1, n_lead + 1),
            "spatial_location": spatial_locations,
        },
    )
    ds.lv.encoding["chunks"] = chunks
    return ds


def test_latent_reader_uk_style_chunks() -> None:
    """All leads and 128 features per chunk: lead changes inside a chunk hit the cache."""
    lv = np.arange(2 * 3 * 5 * 256, dtype=np.float32).reshape(2, 3, 5, 256)
    reader = LatentReader(_lv_dataset(lv, np.arange(5), (1, 3, 5, 128)), cache_blocks=2)
    np.testing.assert_array_equal(
        reader.values(init_pos=1, lead_time=3, feature=131), lv[1, 2, :, 131]
    )
    reader.values(init_pos=1, lead_time=1, feature=132)
    info = reader._block.cache_info()
    assert (info.hits, info.misses) == (1, 1)


def test_latent_reader_one_map_per_chunk() -> None:
    """Global-style chunks (1, 1, n, 1) read exactly one feature map."""
    lv = np.arange(1 * 2 * 4 * 3, dtype=np.float32).reshape(1, 2, 4, 3)
    reader = LatentReader(_lv_dataset(lv, np.arange(4), (1, 1, 4, 1)))
    np.testing.assert_array_equal(reader.values(init_pos=0, lead_time=2, feature=2), lv[0, 1, :, 2])
    assert reader._read_block(0, 1, 2).shape == (1, 4, 1)


def test_latent_reader_unchunked_falls_back_to_one_block() -> None:
    """Without chunk encoding the whole array is one block."""
    lv = np.ones((1, 2, 3, 4), dtype=np.float32)
    ds = _lv_dataset(lv, np.arange(3), (1, 1, 1, 1))
    del ds.lv.encoding["chunks"]
    reader = LatentReader(ds)
    assert (reader.lead_block, reader.feature_block) == (2, 4)


def test_level_image_places_cells() -> None:
    """Cells land at row 179 - lat_i and column (lon_i + 180) % 360; the rest is NaN."""
    ids = np.array([0 * 64800 + 0 * 360 + 0, 0 * 64800 + 179 * 360 + 359, 1 * 64800 + 5 * 360 + 7])
    img = level_image(np.array([1.0, 2.0, 3.0]), ids, level=0)
    assert img.shape == (180, 360)
    assert img[179, 180] == 1.0
    assert img[0, 179] == 2.0
    assert np.isnan(img).sum() == 180 * 360 - 2


def test_level_image_matches_image_extent() -> None:
    """Pixel (row, col) spans the true footprint of the patch drawn there."""
    lat_i, lon_i = 38, 359  # the London-ish patch, just west of Greenwich
    bottom, top, left, right = patch_bounds(lat_i, lon_i)
    row, col = 179 - lat_i, (lon_i + 180) % 360
    assert float(bottom) == IMAGE_Y0 + row and float(top) == IMAGE_Y0 + row + 1
    assert float(left) == IMAGE_X0 + col and float(right) == IMAGE_X0 + col + 1


def test_preview_json_truncates() -> None:
    """Large selections are cut to max_cells with a note; small ones are untouched."""
    sel = build_selection(
        spatial_locations=UK_INDICES,
        lat_range=tuple(UK["lat_range"]),
        lon_range=tuple(UK["lon_range"]),
        level=0,
        geo="uk",
        store="s3://x",
    )
    text = preview_json(sel, max_cells=3)
    assert text.startswith("// showing 3 of 256 cells")
    assert len(json.loads(text.split("\n", 1)[1])["cells"]) == 3
    assert json.loads(preview_json(sel, max_cells=1000)) == sel


def test_snap_box_uk() -> None:
    """The UK bounds snap to the true edges of the 16 x 16 patches they contain."""
    assert snap_box((46.0, 62.0), (-12.0, 4.0)) == ((46.125, 62.125), (-12.125, 3.875))


def test_snap_box_single_cell() -> None:
    """A box around one centre snaps to that patch's footprint."""
    assert snap_box((51.3, 51.7), (-0.6, -0.4)) == ((51.125, 52.125), (-1.125, -0.125))


def test_snap_box_wrap_and_empty() -> None:
    """Boxes across 180 keep min > max; boxes between centres snap to None."""
    assert snap_box((10.0, 11.0), (179.0, -179.0)) == ((10.125, 11.125), (178.875, -179.125))
    lat = (10.125, 11.125)
    assert snap_box((10.0, 11.0), (179.6, -170.0)) == (lat, (-180.125, -170.125))
    assert snap_box((10.0, 11.0), (170.0, -179.6)) == (lat, (169.875, 179.875))
    assert snap_box((10.0, 11.0), (179.6, -179.6)) is None
    assert snap_box((10.0, 11.0), (0.7, 0.6)) == (lat, (IMAGE_X0, IMAGE_X0 + 360))
    assert snap_box((51.6, 51.9), (0.0, 10.0)) is None
    assert snap_box((0.0, 10.0), (0.6, 0.9)) is None


def test_snap_box_selects_same_cells() -> None:
    """Snapping never changes which cells a box selects, and is idempotent."""
    rng = np.random.default_rng(1)
    for _ in range(300):
        lat = tuple(sorted(rng.uniform(-90, 90, 2)))
        lon = tuple(rng.uniform(-180, 180, 2))
        snapped = snap_box(lat, lon)
        before = cells_in_box(ALL_LEVEL_GRID, lat, lon, None)
        if snapped is None:
            assert before.size == 0
            continue
        np.testing.assert_array_equal(cells_in_box(ALL_LEVEL_GRID, *snapped, None), before)
        assert snap_box(*snapped) == snapped


def test_box_quads() -> None:
    """Plain boxes are one quad; wrapped boxes split at the image edges."""
    assert box_quads((0.0, 1.0), (2.0, 3.0))["left"] == [2.0]
    wrapped = box_quads((0.0, 1.0), (178.875, -179.125))
    assert wrapped["left"] == [178.875, IMAGE_X0]
    assert wrapped["right"] == [IMAGE_X0 + 360, -179.125]


@pytest.mark.parametrize(
    ("values", "ok"),
    [
        ((50.0, 55.0, -5.0, 5.0), True),
        ((50.0, 55.0, 170.0, -170.0), True),
        ((None, 55.0, -5.0, 5.0), False),
        ((55.0, 50.0, -5.0, 5.0), False),
        ((-91.0, 50.0, -5.0, 5.0), False),
        ((50.0, 55.0, -181.0, 5.0), False),
        ((50.0, 55.0, 5.0, 5.0), False),
    ],
)
def test_validate_box(values: tuple, ok: bool) -> None:
    """Typed boxes need four values, ordered latitudes and in-range longitudes."""
    assert (validate_box(*values) is None) == ok


def test_load_overlays_global() -> None:
    """Every layer loads, coastlines span the globe, and state lines cover e.g. Texas."""
    overlays = load_overlays(tolerance=0.5)
    assert list(overlays) == list(OVERLAYS)
    for xs, ys in overlays.values():
        assert len(xs) > 100 and len(xs) == len(ys)
    xs, _ = overlays["coastlines"]
    assert min(min(x) for x in xs) < -170 and max(max(x) for x in xs) > 170
    xs, ys = overlays["state lines"]
    assert any(
        any(-106 < x < -94 for x in line_x) and any(26 < y < 36 for y in line_y)
        for line_x, line_y in zip(xs, ys, strict=True)
    )


def test_overlay_toggle() -> None:
    """Unticking a layer hides its renderer; ticking shows it again."""
    from bokeh.document import Document
    from bokeh.models import CheckboxGroup, MultiLine

    ds = _lv_dataset(np.zeros((1, 1, 4, 2), dtype=np.float32), np.arange(4), (1, 1, 4, 1))
    overlays = {label: ([[0.0, 1.0]], [[0.0, 1.0]]) for label in OVERLAYS}
    doc = Document()
    make_document(doc, reader=LatentReader(ds), geo=None, store="x", overlays=overlays)
    toggle = next(c for c in doc.select({"type": CheckboxGroup}) if "state lines" in c.labels)
    renderers = [
        r for r in doc.roots[0].children[0].children[0].renderers if isinstance(r.glyph, MultiLine)
    ]
    assert len(renderers) == 3 and all(r.visible for r in renderers)
    toggle.active = [0, 1]
    assert [r.visible for r in renderers] == [True, True, False]
    toggle.active = [2]
    assert [r.visible for r in renderers] == [False, False, True]


def test_make_document_selection_flow() -> None:
    """Session draws the image, zooms/selects, and follows level/feature/lead changes."""
    from bokeh.document import Document
    from bokeh.events import ButtonClick, SelectionGeometry
    from bokeh.models import (
        BoxSelectTool,
        BoxZoomTool,
        Button,
        ColumnDataSource,
        Div,
        NumericInput,
        PreText,
        RadioButtonGroup,
        Select,
        Slider,
        Spinner,
    )

    rng = np.random.default_rng(0)
    lv = rng.standard_normal((2, 3, UK_INDICES.size, 8)).astype(np.float32)
    ds = _lv_dataset(lv, UK_INDICES, (1, 3, UK_INDICES.size, 4))
    doc = Document()
    make_document(
        doc,
        reader=LatentReader(ds),
        geo="uk",
        store="s3://x",
        overlays={"coastlines": ([[0.0, 1.0]], [[50.0, 51.0]])},
    )
    img_src = next(s for s in doc.select({"type": ColumnDataSource}) if "image" in s.data)
    sel_src = next(s for s in doc.select({"type": ColumnDataSource}) if "left" in s.data)
    texts = list(doc.select({"type": PreText}))
    out = next(t for t in texts if t.visible)
    full = next(t for t in texts if not t.visible)
    plot = doc.roots[0].children[0].children[0]
    np.testing.assert_array_equal(
        img_src.data["image"][0], level_image(lv[0, 0, :, 0], UK_INDICES, 0)
    )

    radio = next(iter(doc.select({"type": RadioButtonGroup})))
    assert isinstance(plot.toolbar.active_drag, BoxZoomTool)
    radio.active = 1
    assert isinstance(plot.toolbar.active_drag, BoxSelectTool)

    for final in (False, True):
        event = SelectionGeometry(
            plot, geometry={"type": "rect", "x0": 4, "x1": -12, "y0": 62, "y1": 46}, final=final
        )
        for callback in plot._event_callbacks["selectiongeometry"]:
            callback(event)
    sel = json.loads(full.text)
    assert sel["n_cells"] == 256
    assert sel["spatial_location_all_levels"] == UK_INDICES.tolist()
    assert len(sel_src.data["left"]) == 256
    assert out.text.startswith("// showing")

    assert sel["box"] == {"lat_range": [46.125, 62.125], "lon_range": [-12.125, 3.875]}
    assert sel["requested_box"] == {"lat_range": [46.0, 62.0], "lon_range": [-12.0, 4.0]}
    inputs = {i.title: i for i in doc.select({"type": NumericInput})}
    assert (inputs["lat min"].value, inputs["lon max"].value) == (46.125, 3.875)
    box_src = next(
        s for s in doc.select({"type": ColumnDataSource}) if "left" in s.data and s is not sel_src
    )
    assert box_src.data["left"] == [-12.125]

    apply_button = next(b for b in doc.select({"type": Button}) if b.label.startswith("Select"))
    message = next(d for d in doc.select({"type": Div}) if d.text == "")
    inputs["lat min"].value = None
    apply_button._trigger_event(ButtonClick(apply_button))
    assert message.text.startswith("Fill in")
    inputs["lat min"].value, inputs["lat max"].value = 51.3, 51.7
    inputs["lon min"].value, inputs["lon max"].value = -0.6, -0.4
    apply_button._trigger_event(ButtonClick(apply_button))
    sel = json.loads(full.text)
    assert sel["n_cells"] == 1 and sel["box"]["lon_range"] == [-1.125, -0.125]
    assert plot.x_range.start < -1.125 and plot.x_range.end > -0.125
    inputs["lat min"].value, inputs["lat max"].value = 51.6, 51.9
    apply_button._trigger_event(ButtonClick(apply_button))
    assert message.text.startswith("No cell centres")
    assert json.loads(full.text)["n_cells"] == 1

    inputs["lon min"].value, inputs["lon max"].value = 170.0, -170.0
    inputs["lat min"].value, inputs["lat max"].value = 0.0, 1.0
    apply_button._trigger_event(ButtonClick(apply_button))
    assert (plot.x_range.start, plot.x_range.end) == (IMAGE_X0, IMAGE_X0 + 360)

    for final in (False, True):
        event = SelectionGeometry(
            plot, geometry={"type": "rect", "x0": 4, "x1": -12, "y0": 62, "y1": 46}, final=final
        )
        for callback in plot._event_callbacks["selectiongeometry"]:
            callback(event)
    next(iter(doc.select({"type": Select}))).value = "3"
    assert {c["lev"] for c in json.loads(full.text)["cells"]} == {3}
    next(iter(doc.select({"type": Spinner}))).value = 5
    lead = next(s for s in doc.select({"type": Slider}) if s.title.startswith("lead"))
    lead.value = 2
    lead.trigger("value_throttled", 0, 2)
    np.testing.assert_array_equal(
        img_src.data["image"][0], level_image(lv[0, 2, :, 5], UK_INDICES, 3)
    )


def test_make_document_single_init_and_lead() -> None:
    """One init time and one lead give disabled sliders instead of a crash."""
    from bokeh.document import Document
    from bokeh.models import Slider

    lv = np.zeros((1, 1, 4, 2), dtype=np.float32)
    ds = _lv_dataset(lv, np.arange(4), (1, 1, 4, 1))
    doc = Document()
    make_document(doc, reader=LatentReader(ds), geo=None, store="/tmp/x.zarr", overlays={})
    assert all(s.disabled for s in doc.select({"type": Slider}))
    assert doc.title == "Latent map: local store"


def test_open_latent_store_local(tmp_path) -> None:
    """A local zarr opens by path; passing both or neither source raises."""
    ds = _lv_dataset(np.zeros((1, 1, 4, 2), dtype=np.float32), np.arange(4), (1, 1, 4, 1))
    path = str(tmp_path / "lv.zarr")
    ds.to_zarr(path, zarr_format=3, consolidated=False)
    opened, store = open_latent_store(None, path)
    assert store == path and opened.lv.shape == (1, 1, 4, 2)
    with pytest.raises(ValueError):
        open_latent_store("uk", path)
    with pytest.raises(ValueError):
        open_latent_store(None, None)


def test_parse_args_sources() -> None:
    """Exactly one of --geo and --store is required."""
    args = parse_args(["--geo", "uk"])
    assert (args.geo, args.store, args.port, args.allow_websocket_origin) == (
        "uk",
        None,
        5006,
        None,
    )
    assert parse_args(["--store", "x.zarr"]).store == "x.zarr"
    with pytest.raises(SystemExit):
        parse_args(["--geo", "uk", "--store", "x.zarr"])
