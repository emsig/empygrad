"""
Tests for the Jacobian extension of `empygrad.kernel.greenfct`.

The primal GTM, GTE must equal `empymod.kernel.greenfct`. The derivatives
d(GTM)/d(res), d(GTE)/d(res), eq. (2.41)–(2.93) in equations_public.pdf,
are validated against central finite differences of the empymod greenfct,
for all kernel `ab` with EE, EM, ME, and MM source-receiver combinations.
"""
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose

from empymod import kernel as empymod_kernel

from empygrad.kernel import greenfct
from empygrad.jacobian import _stacked_eta_seeds
from kernel_setup import (
    ABS, ANISO, DEPTH, EPERM, FREQ, GEOM, ILL, LAMBD, RES, eta_zeta, is_ill)


def _empymod(res, ab, msrc, mrec, geom):
    """Return GTM, GTE of empymod's greenfct."""
    lsrc, lrec, zsrc, zrec, xdirect = geom
    return empymod_kernel.greenfct(
        zsrc, zrec, lsrc, lrec, DEPTH, *eta_zeta(res, FREQ, ANISO, EPERM),
        LAMBD, ab, xdirect, msrc, mrec)


def _run(ab, msrc, mrec, geom):
    """Return GTM, GTE, jGTM, jGTE of empygrad's greenfct."""
    lsrc, lrec, zsrc, zrec, xdirect = geom
    etaH, etaV, zetaH, zetaV = eta_zeta(RES, FREQ, ANISO, EPERM)
    jac_etaH, jac_etaV, _ = _stacked_eta_seeds(
        ['res'], etaH, RES, ANISO, FREQ)
    return greenfct(zsrc, zrec, lsrc, lrec, DEPTH, etaH, etaV, zetaH, zetaV,
                    LAMBD, ab, xdirect, msrc, mrec, jac_etaH, jac_etaV)


@pytest.mark.parametrize("geom", GEOM)
@pytest.mark.parametrize("ab, msrc, mrec", ABS)
def test_primal_matches_empymod(ab, msrc, mrec, geom):
    """GTM, GTE must equal empymod's greenfct."""
    GTM_ref, GTE_ref = _empymod(RES, ab, msrc, mrec, geom)
    GTM, GTE, jGTM, jGTE = _run(ab, msrc, mrec, geom)

    assert_allclose(GTM, GTM_ref, rtol=1e-12, atol=0)
    assert_allclose(GTE, GTE_ref, rtol=1e-12, atol=0)
    assert jGTM.shape == GTM.shape + (RES.size, )
    assert jGTE.shape == GTE.shape + (RES.size, )


def _check_fd(ab, msrc, mrec, geom, ill):
    """Compare jGTM, jGTE with central finite differences w.r.t. res."""
    _, _, jGTM, jGTE = _run(ab, msrc, mrec, geom)
    rtol = 1e-3 if ill else 1e-6

    def G(k, dh):
        """GTM, GTE with res[k] perturbed by dh."""
        res = RES.copy()
        res[k] += dh
        return np.array(_empymod(res, ab, msrc, mrec, geom))

    for k in range(RES.size):
        if ill:  # Fourth-order central FD with a larger step.
            h = 3e-2*RES[k]
            fd = (-G(k, 2*h) + 8*G(k, h) - 8*G(k, -h) + G(k, -2*h))/(12*h)
        else:    # Second-order central FD.
            h = 1e-6*RES[k]
            fd = (G(k, h) - G(k, -h))/(2*h)
        Gref = G(k, 0)

        # Column k is the derivative w.r.t. res[k]. The absolute tolerance
        # is the round-off floor of the FD (relevant for the air layer).
        # In the ill-conditioned cases the FD noise exceeds this floor; it
        # is then rtol relative to the column maximum, and at least 1e-8
        # relative to the full Jacobian.
        for jac, fdi, Gi, jall in [(jGTM[..., k], fd[0], Gref[0], jGTM),
                                   (jGTE[..., k], fd[1], Gref[1], jGTE)]:
            atol = max(1e-8*np.abs(fdi).max(),
                       1e2*np.finfo(float).eps*np.abs(Gi).max()/h)
            if ill:
                atol = max(atol, rtol*np.abs(fdi).max(),
                           1e-8*np.abs(jall).max())
            assert_allclose(jac, fdi, rtol=rtol, atol=atol)


@pytest.mark.parametrize("geom", GEOM)
@pytest.mark.parametrize("ab, msrc, mrec", ABS)
def test_jacobian_vs_fd(ab, msrc, mrec, geom, njit):
    """jGTM, jGTE must match central finite differences w.r.t. res."""
    _check_fd(ab, msrc, mrec, geom, is_ill(msrc, mrec, geom))


@pytest.mark.parametrize("ab, msrc, mrec, geom", ILL)
def test_jacobian_vs_fd_conductive_top(ab, msrc, mrec, geom, monkeypatch):
    """As above, with a conductive top layer: well-conditioned, strict."""
    res = RES.copy()
    res[0] = 20.
    monkeypatch.setattr(sys.modules[__name__], 'RES', res)
    _check_fd(ab, msrc, mrec, geom, False)
