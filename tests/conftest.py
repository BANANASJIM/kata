import os


def pytest_configure() -> None:
    # Test runs are not work to watch, and must stay isolated from the user's persistent disk cache.
    os.environ["KATA_RECORD_ROOT"] = os.devnull
    os.environ["KATA_CACHE"] = "0"
