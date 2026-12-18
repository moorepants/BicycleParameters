"""
============
In The Drops
============

This example shows the eigenvalue root loci for a simple road/track bicycle
with the rider in the drops in an aerodynamic position.

"""
import pprint

import numpy as np
import matplotlib.pyplot as plt

from bicycleparameters.main import Bicycle
from bicycleparameters.io import remove_uncertainties
from bicycleparameters.parameter_sets import Meijaard2007ParameterSet
from bicycleparameters.models import Meijaard2007Model

# %%
# Load the "Yellow" bicycle which is a simple road racing frame without any
# components other than wheels and drop handlebars.
data_dir = "../../data"

bicycle = Bicycle("Yellow", pathToData=data_dir)
par = remove_uncertainties(bicycle.parameters['Benchmark'])
par['v'] = 1.0
par_set = Meijaard2007ParameterSet(par, False)
par_set

# %%
# Create the Carvallo-Whipple model.
model_without = Meijaard2007Model(par_set)
speeds = np.linspace(0.0, 20.0, num=501)

# %%
# Add the rider configured to lean forward in an aerodynamic position.
bicycle.add_rider('Jason', reCalc=True)
pprint.pprint(bicycle.human.CFG)

# %%
# Show the configuration of the rider in the aerodynamic position.
fig1 = bicycle.plot_bicycle_geometry(show=False, inertiaEllipse=False)

# %%
# The parameters with the rider are:
par = remove_uncertainties(bicycle.parameters['Benchmark'])
par['v'] = 1.0
par_set = Meijaard2007ParameterSet(par, True)
model_with = Meijaard2007Model(par_set)
model_with.parameter_set

# %%
# Plot the geometry and inertia of the bicycle with and without the rider and
# its eigenvalue root loci versus speed.
fig2, axes = plt.subplots(2, 2, sharey="row", layout='constrained',
                          figsize=(12.0, 8.0))
axes[0, 0].set_title('No Rider Inertia')
axes[0, 1].set_title('With Rider Inertia')
model_without.parameter_set.plot_all(ax=axes[0, 0])
model_without.plot_eigenvalue_parts(v=speeds, ax=axes[1, 0], hide_zeros=True)
model_with.parameter_set.plot_all(ax=axes[0, 1])
ax = model_with.plot_eigenvalue_parts(v=speeds, ax=axes[1, 1], hide_zeros=True)

# %%
# The eigenmodes at high speeds look like:
ax = model_with.plot_eigenvectors(v=10.0)

# %%
ax = model_with.plot_eigenvectors(v=20.0)
