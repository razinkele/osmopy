"""Advanced page (ui/pages/advanced.py)."""


def test_advanced_page_inputs_are_namespaced():
    """H4: the Advanced page is a Shiny module, so its inputs and outputs carry the
    ``advanced-`` prefix and cannot collide with another page's ids."""
    from ui.pages.advanced import advanced_ui

    html = str(advanced_ui())
    assert 'id="advanced-adv_search"' in html
    assert 'id="advanced-import_config"' in html
    assert 'id="advanced-param_table"' in html
    assert 'id="adv_search"' not in html
    assert 'id="split_advanced"' in html  # the collapse JS targets the page's DOM id, unprefixed
