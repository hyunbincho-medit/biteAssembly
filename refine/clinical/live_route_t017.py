"""E026. Run the E022 path on independent geometry, without cached decisions."""
import numpy as np
from .release import refine_pose as release
from .retain import decide
from .baseline import predict
from .motion_guard import guard as displacement,rigid
from .anchor_t017 import propose as anchor
from .route_t017 import branch
from .strong_t017 import propose as strong
from .bounded_t017 import propose as bounded
from .moderate_t017 import eligible,propose as moderate


def refine_pose(mesh,low,ln,initial,guard):
    guard()
    if not rigid(initial):
        raise ValueError('initial pose')
    candidate,log = release(mesh.up,low,mesh.un,ln,mesh.mask,mesh.lower,initial)
    if 'reason' in log:
        raise ValueError('invalid geometry')
    if log['action']=='release':
        base,_ = predict(mesh.up,low,ln,initial)
        if not decide(mesh,initial,base,candidate)[0]:
            candidate = base
    guard()
    _,motion = displacement(mesh.up,initial,candidate,1.8)
    prior,_ = anchor(mesh,initial,candidate,log['first'],motion['motion_mm'])
    a,b = mesh.evaluate(initial)[0],mesh.evaluate(prior)[0]
    route = branch(a,b)
    guard()
    if eligible(a,b):
        assert route=='keep'
        final,info = moderate(mesh,low,ln,initial,prior,guard)
        route = 'moderate'
    elif route=='keep':
        final,info = prior,dict(action='unchanged')
    else:
        final,info = (strong if route=='strong' else bounded)(mesh,low,ln,initial,prior)
    guard()
    if not rigid(final):
        raise ValueError('nonrigid result')
    return prior,final,dict(info,route=route)
