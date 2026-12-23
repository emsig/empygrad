"""
Modelling routines: empymod's, re-exported.

With the keyword ``gradient``, :func:`bipole` and :func:`dipole` return the
field and its Jacobian, computed by empygrad. This module keeps
``empygrad.model.bipole`` and ``empygrad.model.dipole`` (empygrad v0.1)
working.
"""
# Copyright 2026 The emsig community.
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


# Re-exported from empymod (with `gradient`, they call empygrad)
from empymod.model import bipole, dipole

__all__ = ['bipole', 'dipole']


def __dir__():
    return __all__
