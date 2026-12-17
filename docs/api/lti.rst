philtorch.lti
=============

.. automodule:: philtorch.lti

.. currentmodule:: philtorch.lti

Filtering
---------

.. autosummary::
   :toctree: generated
   :nosignatures:

   lfilter
   latcfilt
   latcfir
   waveguide
   lfiltic
   lfilter_zi
   filtfilt
   sosfilt
   sosfilt_zi
   sosfiltfilt
   pfefilt
   fir
   comb_filter

Conversions
-----------

.. autosummary::
   :toctree: generated
   :nosignatures:

   sos2tf
   sos2ss
   wg2ss
   sos2pfe
   cascade_ss
   residuez
   invresz
   rc2poly
   poly2rc
   latc2tf
   tf2latc
   latc2ss
   unique_roots

State-space models
------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   state_space
   diag_state_space
   delay_state_space

Recurrences
-----------

.. autosummary::
   :toctree: generated
   :nosignatures:

   linear_recurrence
   state_space_recursion

Interpolation and resampling
----------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   cubic_spline
   resample
