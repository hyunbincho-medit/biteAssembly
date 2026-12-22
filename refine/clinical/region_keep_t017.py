"""E066. Post-E045 keep inference with a regional check for one winner only."""
from .paired_veto_t017 import challenge
from .rim_rescue_t017 import rescue
from .spatial_rim_t017 import evaluate


def predict(mesh,initial,upper,lower,i,prior,pose,guard):
    guard()
    q,review = challenge(upper,lower,i,prior,pose,guard)
    if not review['veto']:
        return q,dict(action='keep')
    votes = [t for t in review['trials'] if t['veto']]
    if len(votes)==1:
        q,info = evaluate(mesh,initial,upper,lower,i,prior,pose,guard,votes)
        branch = 'regions'
    else:
        q,info = rescue(mesh,initial,upper,lower,i,prior,pose,guard,votes)
        branch = 'consensus'
    action = branch if info['reason']=='accepted' else 'rollback'
    return q,dict(action=action,reason=info['reason'],votes=len(votes))
