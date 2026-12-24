"""Tests for the Map Builder Shiny page (ui/pages/map_builder.py)."""


def test_map_builder_imports_and_registered():
    import ui.pages.map_builder as mb

    assert hasattr(mb, "map_builder_ui") and hasattr(mb, "map_builder_server")
    from pathlib import Path

    app_src = (Path(__file__).resolve().parent.parent / "app.py").read_text()
    assert "map_builder_ui" in app_src and 'value="map_builder"' in app_src
    assert "map_builder_server" in app_src and "'map_builder'" in app_src  # nav-order array


def test_species_choices_from_config():
    from ui.pages.map_builder import _species_choices

    cfg = {"simulation.nspecies": "2", "species.name.sp0": "cod", "species.name.sp1": "herring"}
    assert _species_choices(cfg) == ["cod", "herring"]


def test_existing_maps_discovers_distribution_and_mask():
    from ui.pages.map_builder import _existing_maps

    cfg = {
        "movement.file.map0": "maps/cod.csv",
        "movement.species.map0": "cod",
        "movement.file.map1": "maps/herring.csv",
        "movement.species.map1": "herring",
        "grid.mask.file": "grid/mask.csv",
    }
    out = _existing_maps(cfg)
    paths = [p for _, p in out]
    assert "maps/cod.csv" in paths and "maps/herring.csv" in paths and "grid/mask.csv" in paths


def test_existing_maps_empty_when_none():
    from ui.pages.map_builder import _existing_maps

    assert _existing_maps({}) == []


def test_polygon_paint_value_mask_writes_land():
    """Applying a polygon in mask mode writes land (-99), not the paint value.

    Regression: the apply handler wrote the paint value even in mask mode, so the
    polygon mask tool corrupted cells instead of masking them.
    """
    from ui.pages.map_builder import _polygon_paint_value

    assert _polygon_paint_value("mask", 5.0) == -99.0
    assert _polygon_paint_value("brush", 5.0) == 5.0
    assert _polygon_paint_value("polygon", 1.0) == 1.0


# --- the editing surface: the grid the map is drawn on and the edit array is made for ----------

_GRID_3X2 = {
    "grid.nlon": "3",
    "grid.nlat": "2",
    "grid.upleft.lat": "50.0",
    "grid.upleft.lon": "0.0",
    "grid.lowright.lat": "48.0",
    "grid.lowright.lon": "3.0",
}


def _folder_with_mask(tmp_path, rows: str):
    (tmp_path / "grid").mkdir(exist_ok=True)
    (tmp_path / "grid" / "mask.csv").write_text(rows)
    return tmp_path


def test_a_usable_grid_is_the_regular_grid_of_the_config():
    from osmose.maps.builder import GridSpec
    from ui.pages.map_builder import usable_grid

    assert usable_grid(_GRID_3X2) == GridSpec(3, 2, 50.0, 0.0, 48.0, 3.0)
    assert usable_grid({}) is None
    assert usable_grid({**_GRID_3X2, "grid.nlat": "0"}) is None
    # A NetCDF grid that also declares the regular grid's keys is a regular grid for this page.
    with_netcdf = {**_GRID_3X2, "grid.java.classname": "fr.ird.osmose.grid.NcGrid"}
    assert usable_grid(with_netcdf) == usable_grid(_GRID_3X2)


def test_a_mask_read_as_text_is_no_mask_for_the_editor(tmp_path):
    """A mask file with a header row is read as text: the grid is drawn without it.

    Drawing the grid with such a mask raises (text is compared with a number), and the page now
    draws the grid on every load: an error there would end the session.
    """
    from ui.pages.grid_helpers import build_grid_layers, load_mask
    from ui.pages.map_builder import editing_surface

    folder = _folder_with_mask(tmp_path, "lon0;lon1;lon2\n0;-99;0\n0;0;0\n")
    cfg = {**_GRID_3X2, "grid.mask.file": "grid/mask.csv"}
    as_loaded = load_mask(cfg, config_dir=folder)
    assert as_loaded is not None and as_loaded.dtype == object  # the premise: read as text

    surface = editing_surface(cfg, folder)
    assert surface is not None
    grid, mask = surface
    assert mask is None
    layers = build_grid_layers(
        grid.upleft_lat,
        grid.upleft_lon,
        grid.lowright_lat,
        grid.lowright_lon,
        grid.nlon,
        grid.nlat,
        True,
        mask,
    )
    assert [layer["id"] for layer in layers] == ["grid-extent", "grid-ocean"]


def test_the_page_reads_the_mask_file_in_one_place():
    """Every reader of the mask on the page gets it as numbers: the loader is called once."""
    import inspect

    import ui.pages.map_builder as page

    assert inspect.getsource(page).count("load_mask(") == 1


def test_only_a_map_that_differs_from_the_blank_map_of_its_surface_holds_work():
    """Sea and the mask's own land are a blank map: replacing it loses nothing."""
    import numpy as np

    from osmose.maps.builder import MapGrid
    from ui.pages.map_builder import holds_work, usable_grid

    grid = usable_grid(_GRID_3X2)
    assert grid is not None
    mask = np.array([[0.0, 0.0, -99.0], [0.0, 0.0, 0.0]])
    blank = MapGrid.blank(grid, base_mask=mask)
    assert not holds_work(None, (grid, mask))
    assert not holds_work(blank, (grid, mask))
    blank.apply_cells([(1, 1)], 0.5)
    assert holds_work(blank, (grid, mask))


def test_land_painted_by_the_reader_is_work():
    """A cell made land in mask mode holds the land value, and is the reader's work all the same."""
    import numpy as np

    from osmose.maps.builder import MapGrid
    from ui.pages.map_builder import holds_work, usable_grid

    grid = usable_grid(_GRID_3X2)
    assert grid is not None
    mask = np.array([[0.0, 0.0, -99.0], [0.0, 0.0, 0.0]])
    painted = MapGrid.blank(grid, base_mask=mask)
    painted.set_mask([(1, 1)], True)
    assert painted.array[1, 1] == -99 and np.count_nonzero(painted.array) == 2
    assert holds_work(painted, (grid, mask))

    # Without a mask, every land cell is the reader's.
    only_land = MapGrid.blank(grid)
    assert not holds_work(only_land, (grid, None))
    only_land.set_mask([(0, 0)], True)
    assert holds_work(only_land, (grid, None))

    # A map started on a surface that is gone: anything in it is work.
    assert holds_work(painted, None)


def test_numbers_written_as_text_are_a_mask_for_the_editor():
    """Only a mask that cannot be read as numbers is set aside."""
    import numpy as np

    from ui.pages.map_builder import numeric_mask

    as_text = np.array([["0", "-99"], ["0", "0"]], dtype=object)
    assert np.array_equal(numeric_mask(as_text), [[0.0, -99.0], [0.0, 0.0]])
    whole = np.array([[0, -99], [0, 0]])
    assert np.array_equal(numeric_mask(whole), whole)
    assert numeric_mask(np.array([["lon0", "lon1"], ["0", "-99"]], dtype=object)) is None
    assert numeric_mask(None) is None


def test_a_mask_of_another_shape_is_no_mask_for_the_editor():
    """A mask with fewer rows than the grid must not reach the validator: it raised on Save.

    The Bay of Biscay example is such a config (a 19-row mask file for a 20-row grid).
    """
    import warnings

    import numpy as np
    import pytest

    from osmose.maps.builder import MapGrid, validate
    from ui.pages.map_builder import editor_mask, usable_grid

    grid = usable_grid({**_GRID_3X2, "grid.nlat": "3"})  # three rows of three cells
    assert grid is not None
    fits = np.array([[0.0, 0.0, -99.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    short = fits[:2]  # one row fewer than the grid
    assert editor_mask(fits, grid) is fits
    assert editor_mask(short, grid) is None
    assert editor_mask(None, grid) is None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a blank map says it ignores the mask
        mg = MapGrid.blank(grid, base_mask=short)
    mg.apply_cells([(0, 0)], 1.0)
    with pytest.raises(ValueError):  # what the page handed the validator before
        validate(mg, grid, map_type="zone", base_mask=short)
    validate(mg, grid, map_type="zone", base_mask=editor_mask(short, grid))


def test_a_config_without_a_regular_grid_has_no_editing_surface():
    from ui.pages.map_builder import editing_surface

    assert editing_surface({}, None) is None
    ncgrid = {"grid.java.classname": "fr.ird.osmose.grid.NcGrid", "grid.netcdf.file": "grid.nc"}
    assert editing_surface(ncgrid, None) is None
    assert editing_surface({**_GRID_3X2, "grid.nlon": "three"}, None) is None
    # A grid with no cells, or with no extent (the form's coordinates before they are filled in).
    assert editing_surface({**_GRID_3X2, "grid.nlat": "0"}, None) is None
    no_extent = {**_GRID_3X2, "grid.upleft.lat": "0", "grid.upleft.lon": "0"}
    no_extent |= {"grid.lowright.lat": "0", "grid.lowright.lon": "0"}
    assert editing_surface(no_extent, None) is None


def test_the_editing_surface_is_the_grid_with_its_land_cells(tmp_path):
    import numpy as np

    from osmose.maps.builder import GridSpec
    from ui.pages.grid_helpers import load_mask
    from ui.pages.map_builder import editing_surface

    folder = _folder_with_mask(tmp_path, "0;0;-99\n0;0;0\n")
    cfg = {**_GRID_3X2, "grid.mask.file": "grid/mask.csv"}
    surface = editing_surface(cfg, folder)
    assert surface is not None
    grid, mask = surface
    assert grid == GridSpec.from_config(cfg)
    # The mask as the Domain page reads it (its first row is the grid's last row of the file).
    assert mask is not None and mask.shape == (2, 3)
    assert np.array_equal(mask, load_mask(cfg, config_dir=folder))
    assert mask[1, 2] == -99

    # No mask named, or a mask that is not there: the grid alone.
    assert editing_surface(_GRID_3X2, folder) == (grid, None)
    assert editing_surface(cfg, tmp_path / "elsewhere") == (grid, None)


def test_the_same_grid_with_the_same_land_cells_is_the_same_surface(tmp_path):
    from ui.pages.map_builder import editing_surface, same_surface

    folder = _folder_with_mask(tmp_path, "0;0;-99\n0;0;0\n")
    cfg = {**_GRID_3X2, "grid.mask.file": "grid/mask.csv"}
    first = editing_surface(cfg, folder)
    # Read again, with other keys of the config changed: nothing the editor rests on has moved.
    again = editing_surface(
        {**cfg, "simulation.time.nyear": "50", "species.name.sp0": "cod"}, folder
    )
    assert first is not again and same_surface(first, again)
    assert same_surface(None, None)
    assert same_surface(editing_surface(_GRID_3X2, None), editing_surface(_GRID_3X2, None))


def _surface_with_mask(tmp_path, name: str, rows: str):
    from ui.pages.map_builder import editing_surface

    folder = tmp_path / name
    folder.mkdir()
    return editing_surface(
        {**_GRID_3X2, "grid.mask.file": "grid/mask.csv"}, _folder_with_mask(folder, rows)
    )


def test_sea_written_with_another_number_is_the_same_surface(tmp_path):
    """0, 1 and 2 are all sea: the grid drawn and the blank map are the same, cell for cell."""
    from ui.pages.map_builder import same_surface

    zeros = _surface_with_mask(tmp_path, "zeros", "0;0;-99\n0;0;0\n")
    ones = _surface_with_mask(tmp_path, "ones", "1;1;-99\n1;1;1\n")
    twos = _surface_with_mask(tmp_path, "twos", "2;1;-99\n0;2;1\n")
    assert same_surface(zeros, ones) and same_surface(ones, twos) and same_surface(twos, zeros)


def test_no_mask_and_a_mask_without_land_are_the_same_surface(tmp_path):
    from ui.pages.map_builder import editing_surface, same_surface

    all_sea = _surface_with_mask(tmp_path, "sea", "1;1;1\n1;1;1\n")
    assert all_sea is not None and all_sea[1] is not None
    assert same_surface(all_sea, editing_surface(_GRID_3X2, None))
    assert same_surface(editing_surface(_GRID_3X2, None), all_sea)


def test_a_cell_drawn_as_land_is_another_surface(tmp_path):
    """The grid is drawn with every negative cell as land; a blank map holds only -99 as land.

    Either one changing is a change of what the reader paints on.
    """
    from ui.pages.map_builder import same_surface

    first = _surface_with_mask(tmp_path, "first", "0;0;-99\n0;0;0\n")
    drawn_land = _surface_with_mask(tmp_path, "drawn", "0;0;-99\n-1;0;0\n")
    other_land_value = _surface_with_mask(tmp_path, "value", "0;0;-1\n0;0;0\n")
    assert not same_surface(first, drawn_land)
    assert not same_surface(first, other_land_value)


def test_another_grid_or_other_land_cells_are_another_surface(tmp_path):
    from ui.pages.map_builder import editing_surface, same_surface

    folder = _folder_with_mask(tmp_path, "0;0;-99\n0;0;0\n")
    cfg = {**_GRID_3X2, "grid.mask.file": "grid/mask.csv"}
    first = editing_surface(cfg, folder)

    assert not same_surface(first, None) and not same_surface(None, first)
    # Another extent with the same counts, and other counts.
    assert not same_surface(first, editing_surface({**cfg, "grid.lowright.lon": "6.0"}, folder))
    assert not same_surface(first, editing_surface({**cfg, "grid.nlon": "6"}, folder))
    # The same grid without its mask.
    assert not same_surface(first, editing_surface(_GRID_3X2, folder))
    # The same grid and file name, other land cells: another model on the same grid.
    other = tmp_path / "other"
    other.mkdir()
    _folder_with_mask(other, "0;-99;-99\n0;0;0\n")
    assert not same_surface(first, editing_surface(cfg, other))
