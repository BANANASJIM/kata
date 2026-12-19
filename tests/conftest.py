import os


def pytest_configure() -> None:
    # Test runs are not work to watch. A root without a record directory keeps recording off.
    os.environ["KATA_RECORD_ROOT"] = os.devnull
