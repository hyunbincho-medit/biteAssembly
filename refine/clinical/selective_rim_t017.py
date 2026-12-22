"""E061. Inference on a verified E045 keep only, without E049 replacements."""
from .paired_veto_t017 import challenge
from .rim_rescue_t017 import rescue


def predict(mesh,initial,upper,lower,i,prior,pose,guard,seed=4105):
    guard()
    q,review = challenge(upper,lower,i,prior,pose,guard,seed)
    if not review['veto']:
        return q,dict(action='keep',review=review)
    q,info = rescue(mesh,initial,upper,lower,i,prior,pose,guard,review['trials'],seed)
    action = 'rescue' if info['reason']=='accepted' else 'rollback'
    return q,dict(action=action,review=review,info=info)
