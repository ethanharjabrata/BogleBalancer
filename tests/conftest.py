import pytest


def pytest_collection_modifyitems(config, items):
    """Skip tests marked ``slow`` unless the ``-m`` expression mentions ``slow``."""
    if "slow" in (config.getoption("-m") or ""):
        return
    skip = pytest.mark.skip(reason="slow; run with -m slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
