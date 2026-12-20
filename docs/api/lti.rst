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
   tf2zpk
   zpk2tf
   sos2zpk
   zpk2sos
   tf2sos
   tf2ss
   ss2tf
   zpk2ss
   ss2zpk
   residuez
   invresz
   rc2poly
   poly2rc
   levinson
   rc2lar
   lar2rc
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
