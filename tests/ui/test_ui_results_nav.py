"""The Results entry and its sub-tabs (UI analysis H5)."""

from shiny.types import SilentException


class _Inputs:
    def __init__(self, main, sub=None):
        self._v = {"main_nav": main, "results_nav": sub}

    def __getattr__(self, name):
        def read():
            v = self._v[name]
            if v is None:
                raise SilentException()  # the navset has not reported yet
            return v

        return read


def test_fisheries_builds_only_on_its_sub_tab():
    from ui.pages.fisheries import _on_fisheries_tab

    assert _on_fisheries_tab(_Inputs("results", "fisheries"))
    assert not _on_fisheries_tab(_Inputs("results", "results_overview"))
    assert not _on_fisheries_tab(_Inputs("results", None))  # sub-tab input not yet set
    assert not _on_fisheries_tab(_Inputs("run", "fisheries"))  # remembered sub-tab, other page


def test_app_has_one_results_entry_with_three_sub_tabs():
    import app

    html = str(app.app_ui)
    assert html.count('data-value="results"') >= 1
    assert 'id="results_nav"' in html
    for value in ("results_overview", "fisheries", "spatial_results"):
        assert f'data-value="{value}"' in html
