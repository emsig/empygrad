"""Installation smoke test for the package, and the public namespaces."""

from empygrad import jacobian, kernel, model


def test_package_import():
    import empygrad

    assert empygrad.__version__


def test_reexports():
    """bipole and dipole are empymod's."""
    import empygrad
    import empymod

    assert empygrad.bipole is empygrad.model.bipole is empymod.bipole
    assert empygrad.dipole is empygrad.model.dipole is empymod.dipole


def test_all_dir():
    assert set(kernel.__all__) == set(dir(kernel))
    assert set(jacobian.__all__) == set(dir(jacobian))
    assert set(model.__all__) == set(dir(model))
