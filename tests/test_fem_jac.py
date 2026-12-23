"""
Tests for `empygrad.fem_jac` and `empygrad.eta_seeds`.

`fem_jac` takes the arguments of `empymod.model.fem` plus the seeds of
`eta_seeds`, and returns the output of `fem` plus the Jacobian w.r.t. res.
The field must equal `empymod.model.fem`, and the Jacobian must match central
finite differences of it, for the DLF (field and Jacobian from the same kernel
calls), QWE and QUAD (Jacobian with the default DLF), the loops over
frequencies and offsets, the analytical direct field, and a full-space.

The model-level tests (`empymod.bipole`/`dipole(..., gradient=True)`) are in
empymod.
"""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from empymod import utils
from empymod.model import fem

from empygrad import eta_seeds, fem_jac


MODEL = dict(
    src=[0., 0., 100.],
    rec=[[1000., 2000.], [0., 500.], 200.],
    depth=[0., 500., 800.],
    res=[1e20, 1.0, 100.0, 2.0],
    aniso=[1., 1., 1.5, 2.],
    freq=[0.5, 1.0],
)


def _inp(model, ab=11, ht='dlf', htarg=None, xdirect=False, loop=None):
    """Return the input of `fem`, as computed in `empymod.dipole`."""
    depth, res, aniso, epermH, epermV, mpermH, mpermV, isfullspace = (
        utils.check_model(model['depth'], model['res'], model.get('aniso'),
                          None, None, None, None, xdirect, 0))
    freq, etaH, etaV, zetaH, zetaV = utils.check_frequency(
        model['freq'], res, aniso, epermH, epermV, mpermH, mpermV, 0)
    ht, htarg = utils.check_hankel(ht, htarg or {}, 0)
    loop_freq, loop_off = utils.check_loop(loop, ht, htarg, 0)
    ab_calc, msrc, mrec = utils.check_ab(ab, 0)
    src, nsrc = utils.check_dipole(model['src'], 'src', 0)
    rec, nrec = utils.check_dipole(model['rec'], 'rec', 0)
    off, angle = utils.get_off_ang(src, rec, nsrc, nrec, 0)
    lsrc, zsrc = utils.get_layer_nr(src, depth)
    lrec, zrec = utils.get_layer_nr(rec, depth)
    inp = (ab_calc, off, angle, zsrc, zrec, lsrc, lrec, depth, freq, etaH,
           etaV, zetaH, zetaV, xdirect, isfullspace, ht, htarg, msrc, mrec,
           loop_freq, loop_off)
    return inp, (etaH, res, aniso, freq)


def _fd(model, h=1e-4, **kwargs):
    """Fourth-order central FD of `fem` w.r.t. res, (nfreq, noff, nlayer)."""
    res = np.asarray(model['res'], dtype=float)
    cols = []
    for k in range(res.size):
        dh = h*res[k]
        em = []
        for fact in [2, 1, -1, -2]:
            r = res.copy()
            r[k] += fact*dh
            em.append(fem(*_inp({**model, 'res': r}, **kwargs)[0])[0])
        cols.append((-em[0] + 8*em[1] - 8*em[2] + em[3])/(12*dh))
    return np.stack(cols, axis=-1)


def _check(model, rtol=1e-6, **kwargs):
    """fEM, kcount, conv equal fem; jfEM matches FD. Returns jfEM."""
    inp, sinp = _inp(model, **kwargs)
    jac_etaH, jac_etaV = eta_seeds(*sinp)
    fEM, kcount, conv, jfEM = fem_jac(
        *inp, jac_etaH=jac_etaH, jac_etaV=jac_etaV)
    ref = fem(*inp)
    assert_allclose(fEM, ref[0], rtol=1e-8, atol=0)
    assert kcount == ref[1]
    assert conv == ref[2]
    assert jfEM.shape == fEM.shape + (len(model['res']), )
    fd = _fd(model, **kwargs)
    for k in range(fd.shape[-1]):
        atol = max(1e-6*np.abs(fd[..., k]).max(),
                   1e3*np.finfo(float).eps*np.abs(fEM).max() /
                   (1e-4*model['res'][k]))
        assert_allclose(jfEM[..., k], fd[..., k], rtol=rtol, atol=atol,
                        err_msg=f"Column res[{k}]")
    return jfEM


@pytest.mark.parametrize("xdirect", [False, True, None])
@pytest.mark.parametrize("ab", [11, 12, 13, 31, 33, 14, 16, 41, 66])
def test_dlf(ab, xdirect):
    """DLF: field and Jacobian from the same kernel calls."""
    _check(MODEL, ab=ab, xdirect=xdirect)


@pytest.mark.parametrize("xdirect", [False, True])
@pytest.mark.parametrize("ab", [11, 13, 33, 16, 66])
def test_laplace(ab, xdirect):
    """Laplace domain (negative frequencies): everything is real."""
    model = {**MODEL, 'freq': [-0.5, -1.0]}
    for zrec in [200., 600.]:  # Same and different layers
        model['rec'] = MODEL['rec'][:2] + [zrec]
        assert np.isrealobj(_check(model, ab=ab, xdirect=xdirect))


@pytest.mark.parametrize("htarg", [{'pts_per_dec': -1}, {'pts_per_dec': 10},
                                   {'dlf': 'key_101_2009'}])
def test_dlf_settings(htarg):
    """The Jacobian uses the same DLF as the field."""
    _check(MODEL, htarg=htarg)


@pytest.mark.parametrize("loop", ['freq', 'off'])
def test_loop(loop):
    """The loops give the same Jacobian as without loop."""
    J = _check(MODEL, loop=loop)
    assert_allclose(J, _check(MODEL), rtol=1e-14, atol=0)


@pytest.mark.parametrize("ht", ['qwe', 'quad'])
def test_qwe_quad(ht):
    """QWE/QUAD: field from fem, Jacobian with the default DLF."""
    inp, sinp = _inp(MODEL, ht=ht)
    jac_etaH, jac_etaV = eta_seeds(*sinp)
    out = fem_jac(*inp, jac_etaH=jac_etaH, jac_etaV=jac_etaV)
    for a, b in zip(out[:3], fem(*inp)):
        assert_allclose(a, b, rtol=0, atol=0)
    inp, sinp = _inp(MODEL)
    J_dlf = fem_jac(*inp, jac_etaH=jac_etaH, jac_etaV=jac_etaV)[3]
    assert_allclose(out[3], J_dlf, rtol=1e-12, atol=0)


@pytest.mark.parametrize("xdirect", [False, True])
@pytest.mark.parametrize("zrec", [200., -50.])
def test_fullspace(xdirect, zrec):
    """Full-space (all layers equal), src and rec in the same and different
    layers; with xdirect, the field comes from fem."""
    model = {**MODEL, 'res': [2.0, 2.0, 2.0, 2.0], 'aniso': None,
             'rec': [[1000., 2000.], [0., 500.], zrec]}
    _check(model, xdirect=xdirect)


def test_ab36():
    """ab=36 is zero, also its Jacobian."""
    inp, sinp = _inp(MODEL, ab=36)
    jac_etaH, jac_etaV = eta_seeds(*sinp)
    fEM, kcount, conv, jfEM = fem_jac(
        *inp, jac_etaH=jac_etaH, jac_etaV=jac_etaV)
    assert kcount == 0
    assert np.all(fEM == 0) and np.all(jfEM == 0)


def test_wrong_seeds():
    """Every parameter needs one column for each layer."""
    inp, sinp = _inp(MODEL)
    jH, jV = eta_seeds(*sinp)
    for H, V in [(jH[..., :1], jV[..., :1]), (jH, jV[..., :2]),
                 (jH[:1], jV[:1]), (jH[..., 0], jV[..., 0])]:
        with pytest.raises(ValueError, match="must have the shape"):
            fem_jac(*inp, jac_etaH=H, jac_etaV=V)


def test_eta_seeds():
    """eta_seeds returns d(etaH)/d(res) and d(etaV)/d(res), aniso fixed."""
    _, (etaH, res, aniso, freq) = _inp(MODEL)
    jac_etaH, jac_etaV = eta_seeds(etaH, res, aniso, freq)
    assert jac_etaH.shape == (freq.size, res.size, res.size)
    idx = np.arange(res.size)
    assert_allclose(jac_etaH[:, idx, idx], np.broadcast_to(-1/res**2,
                    (freq.size, res.size)))
    assert_allclose(jac_etaV[:, idx, idx], np.broadcast_to(
        -1/(res**2*aniso**2), (freq.size, res.size)))


@pytest.mark.parametrize("ab", [11, 13, 31, 33, 16, 34, 44, 66])
def test_all_layer_pairs(ab):
    """Finite and reciprocal for all layer pairs, also the outermost layers.

    The first and last layers are infinitely thick. Swapping source and
    receiver yields the same field and Jacobian; with opposite sign if one is
    electric and the other magnetic.
    """
    sign = -1 if ab in [16, 34] else 1
    res = np.array([1e8, 1, 10, 3, 20])
    model = {'depth': [0, 100, 250, 400], 'res': res,
             'aniso': [1, 1.5, 1, 2, 1], 'freq': [0.1, 1, 10]}

    def calc(src, rec, ab):
        inp, sinp = _inp({**model, 'src': src, 'rec': rec}, ab=ab)
        jac_etaH, jac_etaV = eta_seeds(*sinp)
        out = fem_jac(*inp, jac_etaH=jac_etaH, jac_etaV=jac_etaV)
        return out[0], out[3]*res

    zcoords = [-20, 40, 180, 330, 500]
    for zsrc in zcoords:
        for zrec in zcoords:
            src = [0, 0, zsrc]
            rec = [300, 200, zrec+5]
            EM1, J1 = calc(src, rec, ab)
            EM2, J2 = calc(rec, src, ab % 10*10 + ab//10)
            assert np.all(np.isfinite(EM1)) and np.all(np.isfinite(J1))
            assert_allclose(EM1, sign*EM2, rtol=1e-5)
            # Relative to the most sensitive layer (air: J ~ 0).
            assert_allclose(J1, sign*J2, rtol=1e-5, atol=1e-5*np.abs(J1).max())
