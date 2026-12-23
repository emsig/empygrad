empygrad
========

Analytical gradients for `empymod <https://empymod.emsig.xyz>`_: the
electromagnetic fields of 3D sources and receivers in 1D VTI media, together
with their Jacobian with respect to the layer resistivities.

- **Website:** https://emsig.xyz
- **Source Code:** https://github.com/emsig/empygrad
- **Bug reports:** https://github.com/emsig/empygrad/issues
- **Contact:** see https://emsig.xyz
- **Zenodo:** https://doi.org/10.5281/zenodo.25420299

empygrad is an optional dependency of empymod: with ``gradient=True``,
``empymod.bipole`` and ``empymod.dipole`` return ``(EM, jac)``, where
``jac[..., k]`` is the derivative of ``EM`` with respect to ``res[k]``, in the
frequency and time domains. ``aniso`` is held fixed. Instead of True,
``gradient`` also takes the name of the parameter, or a list of names (then
``jac`` is a dict); currently only ``'res'`` is available.

empymod calls empygrad at the level of its ``fem`` function, through
``empygrad.fem_jac`` and ``empygrad.eta_seeds``; ``empygrad.kernel`` is
internal. ``empygrad.bipole`` and ``empygrad.dipole`` are empymod's,
re-exported.

This is an early release, and the API may still change.

The derivation of the analytical derivatives is in `equations_public.pdf
<https://github.com/emsig/empygrad/blob/main/docs/equations_public.pdf>`_.


Installation
------------

Install it together with empymod (v2.7 or later), through ``conda`` or
``pip``:

.. code-block:: console

   conda install -c conda-forge empymod empygrad

.. code-block:: console

   pip install "empymod[grad]"


Usage
-----

.. code-block:: python

   import empymod

   EM, jac = empymod.dipole(
       src=[0, 0, 100], rec=[2000, 0, 200], depth=[0, 300, 1000],
       res=[1e20, 0.3, 1, 50], freqtime=1, gradient=True,
   )


License
-------

Copyright 2026 The emsig community.

Licensed under the Apache License, Version 2.0. See the ``LICENSE``- and
``CREDITS``-files for more information.
