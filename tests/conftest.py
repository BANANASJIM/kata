import os

import pytest


def pytest_configure() -> None:
    # Test runs are not work to watch, and must stay isolated from the user's persistent disk cache.
    os.environ["KATA_RECORD_ROOT"] = os.devnull
    os.environ["KATA_CACHE"] = "0"


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Keep every n-th test for KATA_TEST_SHARD=i/n, with i from 0. The n shards together are all of them."""
    # The long ones first, so that no process is left alone with one at the end.
    items.sort(key=lambda item: "integration" not in item.path.parts)
    shard, _, count = os.environ.get("KATA_TEST_SHARD", "0/1").partition("/")
    items[:] = items[int(shard) :: int(count)]
