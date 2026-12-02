"""Forcing page (ui/pages/forcing.py)."""


def test_forcing_page_inputs_are_namespaced():
    """H4: the Forcing page is a Shiny module, so its inputs and outputs carry the ``forcing-``
    prefix and cannot collide with another page's ids."""
    from ui.pages.forcing import forcing_ui

    html = str(forcing_ui())
    assert 'id="forcing-n_resources"' in html
    assert 'id="forcing-resource_panels"' in html
    assert 'id="n_resources"' not in html
    assert 'id="split_forcing"' in html  # the collapse JS targets the page's DOM id, unprefixed
