"""
The Jacobian at the level of empymod's ``fem``.

With the keyword ``gradient``, empymod's :func:`empymod.model.bipole` and
:func:`empymod.model.dipole` call :func:`eta_seeds` and :func:`fem_jac`.
Released versions of empymod rely on these two functions: changes have to be
backwards compatible (e.g., new optional keywords).
"""
# Copyright 2016 The emsig community.
#
# This file is part of empygrad.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License.  You may obtain a copy
# of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.  See the
# License for the specific language governing permissions and limitations under
# the License.


# Mandatory imports
import numpy as np

# Relative imports
from empygrad import kernel

# empymod imports
from empymod import transform
from empymod.model import fem
from empymod.utils import check_hankel


_ETA_TYPE_PARAMS = frozenset({"res"})
_ALL_JAC_PARAMS = frozenset({"res"})

__all__ = ['eta_seeds', 'fem_jac']


def __dir__():
    return __all__


def eta_seeds(etaH, res, aniso, freq, gradient=True):
    r"""Return the seeds d(etaH)/d(p) and d(etaV)/d(p) of the parameters p.

    Parameters
    ----------
    etaH : complex ndarray, shape (nfreq, nlayer)
        etaH as returned by :func:`empymod.utils.check_frequency`.

    res, aniso : 1-D float arrays, length nlayer
        Layer resistivities and anisotropy ratios (after
        :func:`empymod.utils.check_model`).

    freq : 1-D float array, length nfreq
        Frequencies (Hz).

    gradient : True, str, or list of str, default: True
        The parameter(s), as given to empymod. Currently only ``'res'``, for
        which ``aniso`` is held fixed; True is the same as ``'res'``.


    Returns
    -------
    jac_etaH, jac_etaV : complex ndarray, shape (nfreq, nlayer, nparam)
        The input for :func:`fem_jac`, with one column per layer for each
        parameter, in the order of ``gradient``: ``nparam`` is ``nlayer`` times
        the number of parameters. For ``'res'``, ``jac_etaH[:, i, k]`` is the
        derivative of ``etaH[:, i]`` with respect to ``res[k]``.

    """
    jac_etaH, jac_etaV, _ = _stacked_eta_seeds(
        _parse_jac(gradient), etaH, res, aniso, freq)
    return jac_etaH, jac_etaV


def fem_jac(ab, off, angle, zsrc, zrec, lsrc, lrec, depth, freq, etaH, etaV,
            zetaH, zetaV, xdirect, isfullspace, ht, htarg, msrc, mrec,
            loop_freq, loop_off, conv=True, *, jac_etaH, jac_etaV):
    r"""Return the frequency-domain EM field and its Jacobian.

    Takes the arguments of :func:`empymod.model.fem` plus the seeds of
    :func:`eta_seeds`, and returns the output of :func:`empymod.model.fem`
    plus the Jacobian.

    For ``ht='dlf'``, the field and the Jacobian come from one call of the
    wavenumber-domain kernel, :func:`empygrad.kernel.wavenumber`. For
    ``ht='qwe'`` and ``ht='quad'``, and for a full-space with ``xdirect``,
    the field is computed by :func:`empymod.model.fem`, and the Jacobian
    separately, with the default DLF for QWE and QUAD.


    Parameters
    ----------
    ab, off, ..., conv
        As in :func:`empymod.model.fem`.

    jac_etaH, jac_etaV : complex ndarray, shape (nfreq, nlayer, nparam)
        Seeds, as returned by :func:`eta_seeds`: one column per layer for
        each parameter. Column ``k`` can only depend on layer ``k % nlayer``;
        all other entries must be zero.


    Returns
    -------
    fEM, kcount, conv
        As in :func:`empymod.model.fem`.

    jfEM : ndarray, shape (nfreq, noff, nparam)
        Jacobian of fEM; ``jfEM[..., k]`` is the derivative of ``fEM`` with
        respect to parameter ``k``.

    """
    # The kernel relies on one column per layer for each parameter.
    if (jac_etaH.shape != jac_etaV.shape or jac_etaH.ndim != 3 or
            jac_etaH.shape[:2] != etaH.shape or
            jac_etaH.shape[2] % etaH.shape[1] != 0):
        raise ValueError(
            "`jac_etaH` and `jac_etaV` must have the shape (nfreq, nlayer, "
            f"n*nlayer), with (nfreq, nlayer)={etaH.shape}; provided: "
            f"{jac_etaH.shape}, {jac_etaV.shape}.")

    xdir = True if xdirect is None else xdirect
    inp = (ab, off, angle, zsrc, zrec, lsrc, lrec, depth, freq, etaH, etaV,
           zetaH, zetaV, xdirect)
    jinp = (msrc, mrec, loop_freq, loop_off, jac_etaH, jac_etaV)

    # QWE/QUAD, and an analytical full-space: field from empymod, Jacobian
    # separately with the (default) DLF.
    if ht != 'dlf' or (isfullspace and xdir):
        fEM, kcount, conv = fem(*inp, isfullspace, ht, htarg, *jinp[:4],
                                conv)
        if ht != 'dlf':
            _, htarg = check_hankel('dlf', {}, 0)
        jfEM = _fem_dlf_jac(*inp, htarg, *jinp)[1]
        return fEM, kcount, conv, jfEM

    # DLF: field and Jacobian from the same kernel calls.
    fEM, jfEM, kcount = _fem_dlf_jac(*inp, htarg, *jinp)
    return fEM, kcount, conv, jfEM


def _parse_jac(gradient):
    r"""Check ``gradient`` and return it as a list of parameter names.

    Parameters
    ----------
    gradient : True, str, or list of str
        The ``gradient`` argument of empymod's ``bipole``/``dipole``; True is
        the same as ``'res'``.

    Returns
    -------
    jac_params : list of str
        The parameters to differentiate with respect to, in the given order.
    """
    if isinstance(gradient, (bool, np.bool_)) and gradient:
        return ['res']

    names = [gradient] if isinstance(gradient, str) else gradient
    if (not isinstance(names, (list, tuple)) or len(names) == 0 or
            not all(isinstance(name, str) for name in names)):
        raise TypeError(
            "`gradient` must be True, a parameter name, or a list of names; "
            f"provided: {gradient!r}.")

    unknown = [name for name in names if name not in _ALL_JAC_PARAMS]
    if unknown:
        raise ValueError(
            f"`gradient` is not available for {unknown}; available: "
            f"{sorted(_ALL_JAC_PARAMS)}. "
            "See https://github.com/emsig/empygrad.")

    if len(set(names)) < len(names):
        raise ValueError(f"`gradient` contains duplicates: {gradient!r}.")

    return list(names)


def _stacked_eta_seeds(eta_params, etaH, res, aniso, freq):
    r"""Compute stacked d(etaH, etaV)/d(param) seed matrices.

    Parameters
    ----------
    eta_params : list of str
        Ordered subset of ``_ETA_TYPE_PARAMS`` to include.
    etaH : complex ndarray, shape (nfreq, nlayer)
        Primal etaH — used only to read nfreq, nlayer, and dtype.
    res, aniso : 1-D float arrays, length nlayer
        Layer resistivities and anisotropy ratios (after ``check_model``).
    freq : 1-D float array, length nfreq
        Frequencies (Hz).

    Returns
    -------
    jac_etaH, jac_etaV : complex ndarray, shape (nfreq, nlayer, n_total)
        Stacked seed matrices.  ``n_total = nlayer * len(eta_params)``.
    param_slices : dict
        Maps each parameter name to its ``slice`` in the last axis.

    Resistivity Jacobian: eq. (2.5)–(2.6) and (2.102), equations_public.pdf.
    """
    nfreq, nlayer = etaH.shape
    res = np.asarray(res, dtype=float)
    aniso = np.asarray(aniso, dtype=float)
    idx = np.arange(nlayer)

    seeds_H, seeds_V, param_slices = [], [], {}
    col = 0

    for p in eta_params:
        j_H = np.zeros((nfreq, nlayer, nlayer), dtype=etaH.dtype)
        j_V = np.zeros((nfreq, nlayer, nlayer), dtype=etaH.dtype)

        # p == 'res'; eq. (2.102), equations_public.pdf:
        # etaH = 1/res + iw*eps0*epermH  => d(etaH)/d(res) = -1/res^2
        # etaV = 1/(res*aniso^2) + iw*eps0*epermV
        #                        => d(etaV)/d(res) = -1/(res^2*aniso^2)
        j_H[:, idx, idx] = -1.0 / res**2
        j_V[:, idx, idx] = -1.0 / (res**2 * aniso**2)

        seeds_H.append(j_H)
        seeds_V.append(j_V)
        param_slices[p] = slice(col, col + nlayer)
        col += nlayer

    jac_etaH = np.concatenate(seeds_H, axis=2)
    jac_etaV = np.concatenate(seeds_V, axis=2)
    return jac_etaH, jac_etaV, param_slices


def _fem_dlf_jac(ab, off, angle, zsrc, zrec, lsrc, lrec, depth, freq, etaH,
                 etaV, zetaH, zetaV, xdirect, htarg, msrc, mrec, loop_freq,
                 loop_off, jac_etaH, jac_etaV):
    r"""Return the field and its Jacobian with the DLF.

    Mirrors :func:`empymod.model.fem` for ``ht='dlf'``, with the seeds
    ``jac_etaH`` and ``jac_etaV``, shape (nfreq, nlayer, nparam), of
    :func:`eta_seeds` as additional input. Returns ``fEM``, shape (nfreq,
    noff), ``jfEM``, shape (nfreq, noff, nparam), and the number of kernel
    calls. The derivative of the Hankel transform is the Hankel transform of
    the derivative, eq. (2.40), equations_public.pdf, for each parameter
    column.

    Differences with :func:`empymod.model.fem`: the wavenumber-domain part is
    always computed, also for a full-space, as the derivatives of the
    reflection coefficients do not vanish in a full-space; and the
    analytical direct field is only added if src and rec are in the same
    layer (for a full-space with lsrc != lrec, the wavenumber-domain part
    contains the full field). For a full-space with ``xdirect``,
    :func:`fem_jac` takes the field from :func:`empymod.model.fem`.

    """
    # Preallocate arrays
    fEM = np.zeros((freq.size, off.size), dtype=etaH.dtype)
    jfEM = np.zeros((freq.size, off.size, jac_etaH.shape[-1]),
                    dtype=etaH.dtype)
    kcount = 0

    # If <ab> = 36 (or 63), fEM-field is zero
    if ab in [36, ]:
        return fEM, jfEM, kcount

    # Get full-space-solution if xdirect=True and src and rec are in the same
    # layer.
    if xdirect and lsrc == lrec:
        out = kernel.fullspace(off, angle, zsrc, zrec, etaH[:, lrec],
                               etaV[:, lrec], zetaH[:, lrec], zetaV[:, lrec],
                               ab, msrc, mrec, jac_etaH[:, lrec, :],
                               jac_etaV[:, lrec, :])
        fEM += out[0]
        jfEM += out[1]

    # If `xdirect = None` we set it here to True, so it is NOT calculated in
    # the wavenumber domain. (Only reflected fields are returned.)
    if xdirect is None:
        xdir = True
    else:
        xdir = xdirect

    # Get angle dependent factors
    ang_fact = kernel.angle_factor(angle, ab, msrc, mrec)

    if loop_freq:
        for i in range(freq.size):
            out = _hankel_dlf_jac(
                zsrc, zrec, lsrc, lrec, off, ang_fact, depth, ab,
                etaH[None, i, :], etaV[None, i, :], zetaH[None, i, :],
                zetaV[None, i, :], xdir, htarg, msrc, mrec,
                jac_etaH[None, i], jac_etaV[None, i])
            fEM[None, i, :] += out[0]
            jfEM[None, i, :] += out[1]
            kcount += 1
    elif loop_off:
        for i in range(off.size):
            out = _hankel_dlf_jac(
                zsrc, zrec, lsrc, lrec, off[None, i], ang_fact[None, i],
                depth, ab, etaH, etaV, zetaH, zetaV, xdir, htarg, msrc, mrec,
                jac_etaH, jac_etaV)
            fEM[:, None, i] += out[0]
            jfEM[:, None, i] += out[1]
            kcount += 1
    else:
        out = _hankel_dlf_jac(
            zsrc, zrec, lsrc, lrec, off, ang_fact, depth, ab, etaH, etaV,
            zetaH, zetaV, xdir, htarg, msrc, mrec, jac_etaH, jac_etaV)
        fEM += out[0]
        jfEM += out[1]
        kcount += 1

    return fEM, jfEM, kcount


def _hankel_dlf_jac(zsrc, zrec, lsrc, lrec, off, ang_fact, depth, ab, etaH,
                    etaV, zetaH, zetaV, xdirect, htarg, msrc, mrec, jac_etaH,
                    jac_etaV):
    r"""Return :func:`empymod.transform.hankel_dlf` and its Jacobian.

    Mirrors :func:`empymod.transform.hankel_dlf`: PJ0, PJ1, PJ0b and their
    derivatives jPJ0, jPJ1, jPJ0b of :func:`empygrad.kernel.wavenumber` are
    transformed with the same DLF, the derivatives one parameter column at a
    time; eq. (2.40), equations_public.pdf. Returns ``fEM`` of shape (nfreq,
    noff) and ``jfEM`` of shape (nfreq, noff, nparam).

    """
    # Compute required lambdas for given Hankel-filter-base
    lambd, int_pts = transform.get_dlf_points(
        htarg['dlf'], off, htarg['pts_per_dec'])

    # Call the kernel
    out = kernel.wavenumber(
        zsrc, zrec, lsrc, lrec, depth, etaH, etaV, zetaH, zetaV, lambd, ab,
        xdirect, msrc, mrec, jac_etaH, jac_etaV)

    # Carry out the dlf for the field
    fEM = transform.dlf(
        out[:3], lambd, off, htarg['dlf'], htarg['pts_per_dec'],
        ang_fact=ang_fact, ab=ab, int_pts=int_pts)

    # Carry out the dlf for each parameter column
    jfEM = np.zeros((etaH.shape[0], off.size, jac_etaH.shape[-1]),
                    dtype=etaH.dtype)
    for k in range(jac_etaH.shape[-1]):
        jPJk = tuple(None if j is None else j[..., k] for j in out[3:])
        jfEM[..., k] = transform.dlf(
            jPJk, lambd, off, htarg['dlf'], htarg['pts_per_dec'],
            ang_fact=ang_fact, ab=ab, int_pts=int_pts)

    return fEM, jfEM
