"""Consider a checked translation after either kind of geometric veto."""
from . import rim_fallback_t017 as prior


def propose(mesh, upper, lower, initial, guard):
    result, action = prior.first.propose(mesh, upper, lower, initial, guard)
    if action not in ('reverse', 'rim'):
        return result, action
    translation, method = prior.translate(mesh, upper, lower, initial, guard)
    if not translation:
        return {}, action
    if prior.first.possible(upper, lower, translation['selected'], guard):
        return {}, 'rim'
    return translation, method
