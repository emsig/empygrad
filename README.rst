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

The functions ``empygrad.bipole`` and ``empygrad.dipole`` take the same
arguments as their empymod counterparts, plus the keyword ``gradient``. If
True, they return ``(EM, J)``, where ``J[..., k]`` is the derivative of
``EM`` with respect to ``res[k]``, in the frequency and time domains.
These two functions are the public API; ``empygrad.kernel`` is internal.

This is an early release, and the API will change: the gradients will become
available through empymod itself, with empygrad as an optional dependency.
This will also remove most of the code that empygrad now duplicates from
empymod.

The derivation of the analytical derivatives is in `equations_public.pdf
<https://github.com/emsig/empygrad/blob/main/docs/equations_public.pdf>`_.


Installation
------------

Available through ``conda`` and ``pip``:

.. code-block:: console

   conda install -c conda-forge empygrad

.. code-block:: console

   pip install empygrad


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
