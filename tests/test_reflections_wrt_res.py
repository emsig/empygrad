"""
Tests for the Jacobian extension of `empygrad.kernel.reflections`.

The primal Rp, Rm must equal `empymod.kernel.reflections`. The derivatives
d(Rp)/d(res), d(Rm)/d(res), eq. (2.11)–(2.33) in equations_public.pdf, are
validated against central finite differences of the empymod reflections,
with the seeds of `_stacked_eta_seeds` and `_fill_jac_Gam_TM/TE` as input.
"""
import os
import sys
import subprocess

import numpy as np
import pytest
from numpy.testing import assert_allclose

from empymod import kernel as empymod_kernel

from empygrad.kernel import reflections, _fill_jac_Gam_TM, _fill_jac_Gam_TE
from empygrad.jacobian import _stacked_eta_seeds
from kernel_setup import ANISO, DEPTH, EPERM, FREQ, LAMBD, RES, eta_zeta


# (lsrc, lrec): rec below/above src, rec in first layer above src
# (shiftplus), rec in last layer below src (shiftminus), and same layer.
LAYERS = [(0, 2), (3, 1), (2, 0), (1, 4), (2, 2), (0, 0), (4, 4)]

# (TM, mm): mm = magnetic source and receiver.
MODES = [(True, False), (False, False), (True, True), (False, True)]


def _primal(res, TM, mm):
    """Return e_zH, Gam as computed in `empymod.kernel.greenfct`."""
    etaH, etaV, zetaH, zetaV = eta_zeta(res, FREQ, ANISO, EPERM)
    if mm:  # MM => EE: switch eta and zeta.
        etaH, zetaH = -zetaH, -etaH
        etaV, zetaV = -zetaV, -etaV
    if TM:
        e_zH, e_zV, z_eH = etaH, etaV, zetaH
    else:
        e_zH, e_zV, z_eH = zetaH, zetaV, etaH
    h_div_v = (e_zH/e_zV)[:, None, :, None]
    h_times_h = (z_eH*e_zH)[:, None, :, None]
    Gam = np.sqrt(h_div_v*LAMBD[None, :, None, :]**2 + h_times_h)
    return e_zH, Gam


def _seeds(TM, mm):
    """Return jac_e_zH, jac_Gam w.r.t. res (pre-swap seeds, as the kernel)."""
    etaH, etaV, zetaH, zetaV = eta_zeta(RES, FREQ, ANISO, EPERM)
    jac_etaH, jac_etaV, _ = _stacked_eta_seeds(
        ['res'], etaH, RES, ANISO, FREQ)
    jac_zero = np.zeros_like(jac_etaH)

    _, Gam = _primal(RES, TM, mm)
    jac_Gam = np.zeros(Gam.shape + (1, ), dtype=Gam.dtype)
    if TM != mm:  # TM non-MM and TE-MM
        _fill_jac_Gam_TM(jac_Gam, Gam, LAMBD, etaH, etaV, zetaH,
                         jac_etaH, jac_etaV)
    else:  # TE non-MM and TM-MM
        _fill_jac_Gam_TE(jac_Gam, Gam, LAMBD, zetaH, jac_etaH)

    # e_zH is etaH (TM), zetaH (TE), -zetaH (TM-MM), or -etaH (TE-MM).
    if TM and not mm:
        jac_e_zH = jac_etaH
    elif not TM and mm:
        jac_e_zH = -jac_etaH
    else:
        jac_e_zH = jac_zero
    return jac_e_zH, jac_Gam


def _run(TM, mm, lsrc, lrec):
    """Return Rp, Rm, jRp, jRm of empygrad.kernel.reflections."""
    e_zH, Gam = _primal(RES, TM, mm)
    jac_e_zH, jac_Gam = _seeds(TM, mm)
    return reflections(DEPTH, e_zH, Gam, lrec, lsrc, jac_e_zH, jac_Gam)


@pytest.mark.parametrize("lsrc, lrec", LAYERS)
@pytest.mark.parametrize("TM, mm", MODES)
def test_primal_matches_empymod(TM, mm, lsrc, lrec):
    """Rp, Rm must equal empymod's reflections."""
    e_zH, Gam = _primal(RES, TM, mm)
    Rp_ref, Rm_ref = empymod_kernel.reflections(DEPTH, e_zH, Gam, lrec, lsrc)
    Rp, Rm, jRp, jRm = _run(TM, mm, lsrc, lrec)

    assert_allclose(Rp, Rp_ref, rtol=1e-12, atol=0)
    assert_allclose(Rm, Rm_ref, rtol=1e-12, atol=0)
    assert jRp.shape == Rp.shape + (RES.size, )
    assert jRm.shape == Rm.shape + (RES.size, )


@pytest.mark.parametrize("lsrc, lrec", LAYERS)
@pytest.mark.parametrize("TM, mm", MODES)
def test_jacobian_vs_fd(TM, mm, lsrc, lrec, njit):
    """jRp, jRm must match central finite differences w.r.t. res."""
    _, _, jRp, jRm = _run(TM, mm, lsrc, lrec)

    for k in range(RES.size):
        h = 1e-6*RES[k]
        rp, rm = RES.copy(), RES.copy()
        rp[k] += h
        rm[k] -= h
        Rp_p, Rm_p = empymod_kernel.reflections(
            DEPTH, *_primal(rp, TM, mm), lrec, lsrc)
        Rp_m, Rm_m = empymod_kernel.reflections(
            DEPTH, *_primal(rm, TM, mm), lrec, lsrc)

        # Column k is the derivative w.r.t. res[k]. The absolute tolerance
        # is the round-off floor of the FD (relevant for the air layer).
        for jac, fd, R in [(jRp[..., k], (Rp_p - Rp_m)/(2*h), Rp_p),
                           (jRm[..., k], (Rm_p - Rm_m)/(2*h), Rm_p)]:
            atol = max(1e-8*np.abs(fd).max(),
                       1e2*np.finfo(float).eps*np.abs(R).max()/h)
            assert_allclose(jac, fd, rtol=1e-6, atol=atol)


CACHE_SCRIPT = """
import sys
import numba
import numpy as np
from empygrad import kernel

# Small functions, compiled first, shift the counter of numba.
for i in range(int(sys.argv[1])):
    numba.njit(lambda x: x)(1)

depth = np.array([-np.inf, 0, 100, 200])
lay = np.array(3), np.array(1)
for dtype in sys.argv[2:]:
    e_zH = np.array([[1, 0.1, 2, 0.5]], dtype=dtype)
    Gam = np.full((1, 1, 4, 1), 0.01, dtype=dtype)
    jac = np.zeros((1, 4, 4), dtype=dtype)
    jac[0, range(4), range(4)] = 0.1
    jGam = np.full((1, 1, 4, 1, 1), 0.02, dtype=dtype)
    inp = (depth, e_zH, Gam, *lay, jac, jGam)
    out = kernel.reflections(*inp)
    ref = kernel.reflections.py_func(*inp)
    for a, b in zip(out, ref):
        assert a.shape == b.shape
        np.testing.assert_allclose(a, b)
"""


def test_reflections_numba_cache(tmp_path):
    """Frequency and Laplace domain, cached in different sessions.

    The internal names which numba gives to max([a, b]) and min([a, b]) only
    differ by a counter; from the cache, one could be used for the other.
    """
    env = {**os.environ, 'NUMBA_CACHE_DIR': str(tmp_path)}
    for args in [['2', 'complex'], ['0', 'float'], ['0', 'complex', 'float']]:
        subprocess.run([sys.executable, '-c', CACHE_SCRIPT, *args], env=env,
                       check=True)
