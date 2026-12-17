"""Filters and state-space models with time-invariant coefficients.

The filtering functions follow :mod:`scipy.signal` where they share a name,
with the differences noted in each docstring.
"""

from .conversions import (
    cascade_ss,
    invresz,
    latc2ss,
    latc2tf,
    poly2rc,
    rc2poly,
    residuez,
    sos2pfe,
    sos2ss,
    sos2tf,
    tf2latc,
    unique_roots,
    wg2ss,
)
from .delay import delay_state_space
from .filtering import (
    comb_filter,
    filtfilt,
    fir,
    latcfilt,
    latcfir,
    lfilter,
    lfilter_zi,
    lfiltic,
    pfefilt,
    sosfilt,
    sosfilt_zi,
    sosfiltfilt,
    waveguide,
)
from .interp import cubic_spline, resample
from .recur import linear_recurrence
from .ssm import diag_state_space, state_space, state_space_recursion

__all__ = [
    "lfilter",
    "latcfilt",
    "latcfir",
    "waveguide",
    "lfilter_zi",
    "pfefilt",
    "sosfilt",
    "sosfilt_zi",
    "sosfiltfilt",
    "sos2tf",
    "sos2ss",
    "wg2ss",
    "sos2pfe",
    "cascade_ss",
    "residuez",
    "invresz",
    "rc2poly",
    "poly2rc",
    "latc2tf",
    "tf2latc",
    "latc2ss",
    "unique_roots",
    "lfiltic",
    "filtfilt",
    "state_space_recursion",
    "diag_state_space",
    "state_space",
    "delay_state_space",
    "fir",
    "linear_recurrence",
    "comb_filter",
    "cubic_spline",
    "resample",
]
