"""
Tests for the kernel helpers `_fill_jac_Gam_TM` and `_fill_jac_Gam_TE`.

The derivatives d(Gam)/d(res), eq. (2.17)–(2.21) in equations_public.pdf,
are validated against central finite differences of Gam, computed as in
`empymod.kernel.greenfct`, for all four mode/source-receiver combinations.
"""
import numpy as np
import pytest
from numpy.testing import assert_allclose


from empygrad.kernel import _fill_jac_Gam_TM, _fill_jac_Gam_TE
from empygrad.jacobian import _stacked_eta_seeds
from kernel_setup import eta_zeta


RES = np.array([2e14, 0.3, 1., 50.])
ANISO = np.array([1., 1.5, 2., 3.])
FREQ = np.array([0.1, 1.0, 100.0])
EPERM = np.array([1., 1., 5., 10.])
LAMBD = np.array([[1e-4, 1e-2, 1e-1, 1., 10.],
                  [2e-4, 3e-3, 5e-2, 7e-1, 3.]])


def _gam(res, TM, mm):
    """Return Gam as computed in `empymod.kernel.greenfct`."""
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
    return np.sqrt(h_div_v*LAMBD[None, :, None, :]**2 + h_times_h)


@pytest.mark.parametrize("TM, mm", [
    (True, False), (False, False), (True, True), (False, True)])
def test_fill_jac_Gam_res_fd(TM, mm, njit):
    """jac_Gam must match central finite differences of Gam w.r.t. res."""
    etaH, etaV, zetaH, zetaV = eta_zeta(RES, FREQ, ANISO, EPERM)
    jac_etaH, jac_etaV, _ = _stacked_eta_seeds(
        ['res'], etaH, RES, ANISO, FREQ)

    Gam = _gam(RES, TM, mm)
    nlay = RES.size
    jac_Gam = np.zeros(Gam.shape + (1, ), dtype=Gam.dtype)

    # Same dispatch as in the kernel: always pre-swap values and seeds.
    if TM != mm:  # TM non-MM and TE-MM
        _fill_jac_Gam_TM(jac_Gam, Gam, LAMBD, etaH, etaV, zetaH,
                         jac_etaH, jac_etaV)
    else:  # TE non-MM and TM-MM
        _fill_jac_Gam_TE(jac_Gam, Gam, LAMBD, zetaH, jac_etaH)

    for k in range(nlay):
        h = 1e-6*RES[k]
        rp, rm = RES.copy(), RES.copy()
        rp[k] += h
        rm[k] -= h
        fd = (_gam(rp, TM, mm) - _gam(rm, TM, mm))/(2*h)

        # Column k is the derivative w.r.t. res[k]. The absolute tolerance
        # is the round-off floor of the FD (relevant for the air layer).
        atol = max(1e-8*np.abs(fd).max(), 1e2*np.finfo(float).eps*abs(
            Gam).max()/h)
        # jac_Gam stores only layer k, as the other layers do not depend on
        # res[k].
        jac = np.zeros_like(fd)
        jac[:, :, k, :] = jac_Gam[:, :, k, :, 0]
        assert_allclose(jac, fd, rtol=1e-6, atol=atol)
