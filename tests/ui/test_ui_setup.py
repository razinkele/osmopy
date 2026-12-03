"""Species page (ui/pages/setup.py)."""


def test_setup_page_inputs_are_namespaced():
    """H4: the Species page is a Shiny module, so its inputs and outputs (FishBase panel
    included) carry the ``setup-`` prefix and cannot collide with another page's ids."""
    from ui.pages.setup import N_SPECIES_INPUT, setup_ui

    html = str(setup_ui())
    assert f'id="{N_SPECIES_INPUT}"' in html
    assert 'id="setup-species_panels"' in html
    assert 'id="setup-fb_name"' in html
    assert 'id="n_species"' not in html
    assert 'id="split_setup"' in html  # the collapse JS targets the page's DOM id, unprefixed
