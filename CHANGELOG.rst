Changelog
#########


Version 0
~~~~~~~~~


v0.2.x
""""""

v0.2.0: Gradients through empymod
---------------------------------

**2026-12-24**

Requires empymod v2.7. The Jacobian is now available through empymod itself:
``gradient='res'`` in ``empymod.bipole`` and ``empymod.dipole`` returns
``(EM, jac)``. empymod calls empygrad at the level of its ``fem`` function.

- New module ``empygrad.jacobian``, with

  - ``fem_jac``: the frequency-domain field and its Jacobian; takes the
    arguments of ``empymod.model.fem`` plus the seeds;
  - ``eta_seeds``: the seeds d(etaH)/d(res) and d(etaV)/d(res); checks the
    argument ``gradient`` of empymod (True, a name, or a list of names).

- ``empygrad.bipole`` and ``empygrad.dipole`` (also in ``empygrad.model``) are
  now empymod's, re-exported. The copies of empymod's ``bipole`` and ``dipole``
  (about 1000 lines) are removed, as are the re-exports ``EMArray``,
  ``get_minimum``, and ``set_minimum``.
- Bug fix (also in empymod): wrong results or crashes if the frequency and
  Laplace domains were used with the same ``numba`` cache.
- Fixed (in empymod, emsig/empymod#267): with decreasing depths (positive z
  upwards), the layer axis of the Jacobian was reversed with respect to
  ``res``.
- Faster: with the DLF, the field and the Jacobian come from the same kernel
  calls; before, the kernel was run twice (about 25 % faster).
- Tests: the model-level tests moved to empymod; empygrad tests ``fem_jac``
  against empymod's ``fem``. The kernel tests run compiled and as pure Python
  (``py_func``), so the coverage includes the numba code.


v0.1.x
""""""

v0.1.1: Fastmath everywhere
---------------------------

**2026-12-23**

- Bug fix: The Jacobian contained NaN's for a receiver in the first layer with
  empymod v2.6.3 and ``numba`` v0.68. As in empymod, all jitted functions use
  ``fastmath`` now.

- Requires now empymod v2.6.3.


v0.1.0: First release
---------------------

**2026-12-19**

``bipole`` and ``dipole`` as in empymod, with the new keyword ``gradient``. If
True, they return ``(EM, J)``, where ``J`` is the analytical Jacobian with
respect to the layer resistivities ``res``, in the frequency and time domains.

This is an early release, and the API will change: the gradients will become
available through empymod itself, with empygrad as an optional dependency.
This will also remove most of the code that empygrad now duplicates from
empymod.
