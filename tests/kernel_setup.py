"""
Shared setup for the kernel tests (`test_*_wrt_res.py`, `test_jac_Gam.py`).

A five-layer model with air on top, the kernel `ab` with their source and
receiver types, the source-receiver geometries, and a helper for etaH, etaV,
zetaH, zetaV as computed by empymod.
"""
import numpy as np

from empymod.utils import check_ab, check_frequency


# Five-layer model: air, then four anisotropic layers.
RES = np.array([2e14, 0.3, 1., 50., 10.])
ANISO = np.array([1., 1.5, 2., 3., 1.2])
DEPTH = np.array([-np.inf, 0., 200., 500., 1000.])
FREQ = np.array([0.1, 10.0])
EPERM = np.array([1., 1., 5., 10., 2.])
LAMBD = np.array([[1e-4, 1e-3, 1e-2, 1e-1, 1.],
                  [2e-4, 3e-3, 5e-2, 7e-1, 3.]])

# Kernel ab with (msrc, mrec), as returned by empymod's check_ab for all
# user ab.
ABS = sorted({tuple(check_ab(ab, 0)) for ab in
              [11, 12, 13, 14, 15, 16, 21, 22, 23, 24, 25, 26, 31, 32, 33,
               34, 35, 41, 42, 43, 44, 45, 46, 51, 52, 53, 54, 55, 56, 61,
               62, 63, 64, 65, 66]})

# (lsrc, lrec, zsrc, zrec, xdirect)
GEOM = [
    (2, 2, 250., 350., False),   # same layer, direct field in kernel
    (2, 2, 350., 250., True),    # same layer, no direct field
    (1, 3, 100., 700., False),   # rec below src
    (3, 1, 700., 100., False),   # rec above src
    (1, 4, 100., 1100., False),  # rec below src, in the bottom layer
    (0, 0, -50., -10., False),   # same layer, air
    (0, 2, -50., 300., False),   # src in air, rec below
    (2, 0, 300., -50., False),   # rec in air, src below
    (4, 4, 1100., 1200., False),  # same layer, bottom layer
]


def is_ill(msrc, mrec, geom):
    """True if the (reciprocity-swapped) receiver is in the air above src.

    TM then has Rm ~ -1 at the air interface, and the primal contains
    1 + Rm ~ 1e-8. The round-off error of a double-precision FD of it is
    ~3e-5/h (h the relative step), so it is large for small steps.
    These cases use a fourth-order FD with a larger step and a relaxed rtol
    (the analytical derivative is not affected for the models used here); the
    same geometries are tested strictly with a conductive top layer.
    """
    lsrc, lrec = geom[:2]
    if mrec and not msrc:  # ME => EM: src and rec are swapped.
        lsrc, lrec = lrec, lsrc
    return lrec == 0 and lsrc > 0


# The ill-conditioned (ab, msrc, mrec, geom) combinations.
ILL = [(ab, msrc, mrec, geom) for ab, msrc, mrec in ABS for geom in GEOM
       if is_ill(msrc, mrec, geom)]


def eta_zeta(res, freq, aniso, eperm):
    """Return etaH, etaV, zetaH, zetaV as computed by empymod."""
    nlay = len(res)
    _, etaH, etaV, zetaH, zetaV = check_frequency(
        freq, res, aniso, eperm, eperm, np.ones(nlay), np.ones(nlay), 0)
    return etaH, etaV, zetaH, zetaV
