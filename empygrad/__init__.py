"""
Analytical resistivity Jacobians for layered VTI media.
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


# Import all modules
from empygrad import jacobian
from empygrad import kernel
from empygrad import model
from empygrad import utils

# Import most important functions
from empygrad.jacobian import eta_seeds, fem_jac
from empygrad.model import bipole, dipole

# Re-exported from empymod
from empymod.utils import Report

__all__ = ["jacobian", "kernel", "model", "utils", "eta_seeds", "fem_jac",
           "bipole", "dipole", "Report"]

# Version defined in utils, so we can easier use it within the package itself.
__version__ = utils.__version__
