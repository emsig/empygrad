Changelog
#########


Version 0
~~~~~~~~~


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
