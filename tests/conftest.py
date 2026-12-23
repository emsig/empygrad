"""
Fixture `njit` for the kernel tests: run them compiled and as pure Python.

Coverage cannot measure numba-compiled code. With `py_func`, all compiled
functions of `empygrad.kernel` (also those imported into the test module) are
replaced by their Python versions (`.py_func`), so also the functions they
call run in Python and are measured.
"""
import pytest

from empygrad import kernel


@pytest.fixture(params=['njit', 'py_func'])
def njit(request, monkeypatch):
    if request.param == 'py_func':
        for module in (kernel, request.module):
            for name, obj in list(vars(module).items()):
                py_func = getattr(obj, 'py_func', None)
                if getattr(py_func, '__module__', None) == kernel.__name__:
                    monkeypatch.setattr(module, name, py_func)
    return request.param
