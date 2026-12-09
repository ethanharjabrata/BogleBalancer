import pytest
from test_data_loader import make_loader


def pytest_collection_modifyitems(config, items):
    """Skip tests marked ``slow`` unless the ``-m`` expression mentions ``slow``."""
    if "slow" in (config.getoption("-m") or ""):
        return
    skip = pytest.mark.skip(reason="slow; run with -m slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="module")
def loader(tmp_path_factory):
    """A ``DataLoader`` on synthetic market data, so no network is needed."""
    return make_loader(tmp_path_factory.mktemp("loader"))
