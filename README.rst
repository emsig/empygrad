.. image:: https://github.com/emsig/empygrad/actions/workflows/linux.yml/badge.svg
   :target: https://github.com/emsig/empygrad/actions/workflows/linux.yml
   :alt: GitHub Actions
.. image:: https://img.shields.io/badge/license-Apache_2.0-blue.svg
   :target: https://www.apache.org/licenses/LICENSE-2.0
   :alt: License

empygrad
========

Analytical gradients for `empymod <https://empymod.emsig.xyz>`_: the
electromagnetic fields of 3D sources and receivers in 1D VTI media, together
with their Jacobian with respect to the layer resistivities.

The functions ``empygrad.bipole`` and ``empygrad.dipole`` take the same
arguments as their empymod counterparts, plus the keyword ``gradient``. If
True, they return ``(EM, J)``, where ``J[..., k]`` is the derivative of
``EM`` with respect to ``res[k]``, in the frequency and time domains.
empymod uses empygrad for its own keyword ``gradient``, if empygrad is
installed.

The derivation of the analytical derivatives is in
``docs/equations_public.pdf``.


Installation
------------

empygrad is not yet released. Install it from GitHub:

.. code-block:: console

   pip install git+https://github.com/emsig/empygrad


Usage
-----

.. code-block:: python

   import empygrad

   EM, J = empygrad.dipole(
       src=[0, 0, 100], rec=[2000, 0, 200], depth=[0, 300, 1000],
       res=[1e20, 0.3, 1, 50], freqtime=1, gradient=True,
   )


License
-------

Copyright 2026 The emsig community.

Licensed under the Apache License, Version 2.0. See the ``LICENSE``- and
``CREDITS``-files for more information.
