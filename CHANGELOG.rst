Changelog
#########


Version 0
~~~~~~~~~


v0.2.x
""""""

*latest*
--------

- New structure: empymod's ``bipole`` and ``dipole`` compute the Jacobian with
  ``gradient=True`` (empymod v2.7), and call empygrad at the level of ``fem``.
  empygrad provides ``fem_jac``, which returns the frequency-domain field and
  its Jacobian, and ``eta_seeds``, in the new module ``empygrad.jacobian``.
  ``bipole`` and ``dipole`` in empygrad (and ``empygrad.model``) are now
  empymod's, re-exported; the re-exports
  ``EMArray``, ``get_minimum``, and ``set_minimum`` are removed. Requires
  empymod v2.7.
- With the DLF, the field and the Jacobian come from the same kernel calls;
  before, the kernel was run twice (about 25 % faster).
- The model-level tests moved to empymod.


v0.1.x
""""""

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
