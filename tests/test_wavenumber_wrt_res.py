"""
Tests for the Jacobian extension of `empygrad.kernel.wavenumber`.

The primal PJ0, PJ1, PJ0b must equal `empymod.kernel.wavenumber`. The
derivatives d(PJ*)/d(res), eq. (2.40) in equations_public.pdf (the collection
is linear in GTM, GTE), are validated against central finite differences of
the empymod wavenumber, for all kernel `ab` with EE, EM, ME, and MM
source-receiver combinations.
"""
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose

from empymod import kernel as empymod_kernel

from empygrad.kernel import wavenumber
from empygrad.jacobian import _stacked_eta_seeds
from kernel_setup import (
    ABS, ANISO, DEPTH, EPERM, FREQ, GEOM, ILL, LAMBD, RES, eta_zeta, is_ill)


def _empymod(res, ab, msrc, mrec, geom):
    """Return PJ0, PJ1, PJ0b of empymod's wavenumber."""
    lsrc, lrec, zsrc, zrec, xdirect = geom
    return empymod_kernel.wavenumber(
        zsrc, zrec, lsrc, lrec, DEPTH, *eta_zeta(res, FREQ, ANISO, EPERM),
        LAMBD, ab, xdirect, msrc, mrec)


def _run(ab, msrc, mrec, geom):
    """Return PJ0, PJ1, PJ0b, jPJ0, jPJ1, jPJ0b of empygrad's wavenumber."""
    lsrc, lrec, zsrc, zrec, xdirect = geom
    etaH, etaV, zetaH, zetaV = eta_zeta(RES, FREQ, ANISO, EPERM)
    jac_etaH, jac_etaV, _ = _stacked_eta_seeds(
        ['res'], etaH, RES, ANISO, FREQ)
    return wavenumber(zsrc, zrec, lsrc, lrec, DEPTH, etaH, etaV, zetaH,
                      zetaV, LAMBD, ab, xdirect, msrc, mrec, jac_etaH,
                      jac_etaV)


@pytest.mark.parametrize("geom", GEOM)
@pytest.mark.parametrize("ab, msrc, mrec", ABS)
def test_primal_matches_empymod(ab, msrc, mrec, geom):
    """PJ0, PJ1, PJ0b must equal empymod's wavenumber."""
    refs = _empymod(RES, ab, msrc, mrec, geom)
    out = _run(ab, msrc, mrec, geom)

    for PJ, jPJ, ref in zip(out[:3], out[3:], refs):
        if ref is None:
            assert PJ is None and jPJ is None
        else:
            assert_allclose(PJ, ref, rtol=1e-12, atol=0)
            assert jPJ.shape == PJ.shape + (RES.size, )


def _check_fd(ab, msrc, mrec, geom, ill):
    """Compare jPJ0, jPJ1, jPJ0b with central FD w.r.t. res."""
    jPJs = _run(ab, msrc, mrec, geom)[3:]
    rtol = 1e-3 if ill else 1e-6

    def PJ(k, dh):
        """PJ0, PJ1, PJ0b with res[k] perturbed by dh (None as 0)."""
        res = RES.copy()
        res[k] += dh
        out = _empymod(res, ab, msrc, mrec, geom)
        zero = np.zeros((FREQ.size, *LAMBD.shape))
        return np.array([zero if o is None else o for o in out])

    for k in range(RES.size):
        if ill:  # Fourth-order central FD with a larger step.
            h = 3e-2*RES[k]
            fd = (-PJ(k, 2*h) + 8*PJ(k, h) - 8*PJ(k, -h) + PJ(k, -2*h))/(12*h)
        else:    # Second-order central FD.
            h = 1e-6*RES[k]
            fd = (PJ(k, h) - PJ(k, -h))/(2*h)
        PJref = PJ(k, 0)

        # Column k is the derivative w.r.t. res[k]. The absolute tolerance
        # is the round-off floor of the FD (relevant for the air layer);
        # for the ill-conditioned cases see `kernel_setup.is_ill`.
        for i, jPJ in enumerate(jPJs):
            if jPJ is None:
                continue
            atol = max(1e-8*np.abs(fd[i]).max(),
                       1e2*np.finfo(float).eps*np.abs(PJref[i]).max()/h)
            if ill:
                atol = max(atol, rtol*np.abs(fd[i]).max(),
                           1e-8*np.abs(jPJ).max())
            assert_allclose(jPJ[..., k], fd[i], rtol=rtol, atol=atol)


@pytest.mark.parametrize("geom", GEOM)
@pytest.mark.parametrize("ab, msrc, mrec", ABS)
def test_jacobian_vs_fd(ab, msrc, mrec, geom, njit):
    """jPJ0, jPJ1, jPJ0b must match central finite differences w.r.t. res."""
    _check_fd(ab, msrc, mrec, geom, is_ill(msrc, mrec, geom))


@pytest.mark.parametrize("ab, msrc, mrec, geom", ILL)
def test_jacobian_vs_fd_conductive_top(ab, msrc, mrec, geom, monkeypatch):
    """As above, with a conductive top layer: well-conditioned, strict."""
    res = RES.copy()
    res[0] = 20.
    monkeypatch.setattr(sys.modules[__name__], 'RES', res)
    _check_fd(ab, msrc, mrec, geom, False)
