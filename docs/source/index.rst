Welcome to LavAtmos's documentation!
====================================

**LavAtmos** is a code that performs gas-melt equilibrium calculations 
for a given temperature and melt composition. The thermodynamics of the 
melt are modelled by the MELTS code of Ghiorso & Sack (1995) [#cite-ghiorso1995]_
as presented in the Thermoengine package.

Check out the :doc:`installation` section for further information one 
how to install LavAtmos. Once installed, head over to :doc:`getstarted`
for some initial examples on how to use the code.

.. note::

   This project is under active development.

Contents
--------

.. toctree::

   installation
   getstarted
   api

.. [#cite-ghiorso1995] M. S. Ghiorso, R. O. Sack, |melts-paper|_,
   Contributions to Mineralogy and Petrology, 119, 197-212, 1995.
   `SciX <https://scixplorer.org/abs/1995CoMP..119..197G/abstract>`_.

.. |melts-paper| replace:: *Chemical mass transfer in magmatic processes IV. A revised and internally consistent thermodynamic model for the interpolation and extrapolation of liquid-solid equilibria in magmatic systems at elevated temperatures and pressures*
.. _melts-paper: https://doi.org/10.1007/BF00307281
