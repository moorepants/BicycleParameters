"""
============
In The Drops
============

This example shows the eigenvalue root loci for a simple road/track bicycle
with the rider in the drops in an aerodynamic position.

"""
import numpy as np
import matplotlib.pyplot as plt

from bicycleparameters.main import Bicycle
from bicycleparameters.io import remove_uncertainties
from bicycleparameters.parameter_sets import Meijaard2007ParameterSet
from bicycleparameters.models import Meijaard2007Model

# %%
# Set Up a Model
# ==============
#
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
model = Meijaard2007Model(par_set)
model.parameter_set

# %%
# The following plot depicts the geometry and inertial parameters without the
# inertia of the rider included.
fig, axes = plt.subplots(2, 2, sharey="row", layout='constrained',
                         figsize=(10.0, 8.0))
axes[0, 0].set_title('No Rider Inertia')
axes[0, 1].set_title('With Rider Inertia')
# sphinx_gallery_defer_figures

# %%
par_set.plot_all(ax=axes[0, 0])
# sphinx_gallery_defer_figures

# %%
speeds = np.linspace(0.0, 20.0, num=501)
ax = model.plot_eigenvalue_parts(v=speeds, ax=axes[1, 0], hide_zeros=True)
ax.set_ylim((-10.0, 10.0))
# sphinx_gallery_defer_figures

# %%
# Add a Rider
# ===========
#
# If the data files for a rider are present in the data directory, you can add
# a rider and the package Yeadon will be used to configure a rider to sit on
# the bicycle. You can check if a rider is properly configured by plotting the
# geometry which will now include a stick figure depiction of the rider.
bicycle.add_rider('Jason', reCalc=True)
# sphinx_gallery_defer_figures

# %%
# The inertia representation now reflects the larger inertia of the rear frame
# due to the rigid rider addition.
par = remove_uncertainties(bicycle.parameters['Benchmark'])
par['v'] = 1.0
par_set = Meijaard2007ParameterSet(par, True)
par_set.plot_all(ax=axes[0, 1])
# sphinx_gallery_defer_figures

# %%
# The self-stable speed range begins at a higher speed and becomes wider.
model = Meijaard2007Model(par_set)
ax = model.plot_eigenvalue_parts(v=speeds, ax=axes[1, 1], hide_zeros=True)
ax.set_ylim((-10.0, 10.0))

# %%
bicycle.plot_bicycle_geometry(show=False, inertiaEllipse=False)
