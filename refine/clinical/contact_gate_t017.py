"""Exploratory E013: narrow an existing E012 fallback using initial support.

The caller computes E012 using geometry only. This gate never consumes labels,
error metrics, perturbation levels, or ground truth.
"""
import math

MIN_INITIAL_CONTACT = 35


def fallback(e012_fallback, initial_contact):
    """Return whether to preserve the initial pose; invalid counts decline."""
    if not isinstance(e012_fallback, bool):
        raise TypeError("e012_fallback must be bool")
    if isinstance(initial_contact, bool) or not isinstance(initial_contact, (int, float)):
        return False
    if not math.isfinite(initial_contact) or initial_contact < 0 or initial_contact != int(initial_contact):
        return False
    return e012_fallback and initial_contact >= MIN_INITIAL_CONTACT
