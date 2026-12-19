"""Installation smoke test for the package, and the public namespaces."""

from empygrad import kernel, model


def test_package_import():
    import empygrad

    assert empygrad.__version__


def test_all_dir():
    assert set(kernel.__all__) == set(dir(kernel))
    assert set(model.__all__) == set(dir(model))
