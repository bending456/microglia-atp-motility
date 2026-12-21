"""Independent switch replay adapted from autocrine_audit for active transport."""
import numpy as np
from autocrine_audit import TOL, permission_replay

def switches(data, groups, a, check, mode):
    """Reconstruct both switches, birth eligibility, side and withdrawal."""
    d, theta, shrinking, active, signal, pip, anchor, measured = (
        data[k] for k in ("length", "angle", "shrinking", "daughter_enabled",
                          "occ", "pip", "anchor", "branch_target"))
    live = d > 0.
    before, after = live[:-1], live[1:]
    born, lost = ~before & after, before & ~after
    check(not (live[0] | shrinking[0] | active[0]).any(), "initial daughters")
    check(not ((~live) & (active | shrinking | (theta != 0.))).any(), "inactive state")
    check(np.all((d == 0.) | ((d >= 1.e-8) & (d <= 13.75+1.e-10))), "length range")
    for x in (signal, pip, anchor, measured):
        check(x.min() >= -1.e-10 and x.max() <= 1.+1.e-10, "signaling range")
    surface = data["surface12"]
    check((surface[..., :7] > 0.).all() and (surface[..., 7:] > 0.).sum() == before.sum(),
          "surface inventory")
    for x in (signal, pip, surface):
        check(np.all(x[..., 7:][~before] == 0.), "absent daughter chemistry")
    p0 = .57+(.24-.57)*a**2/(a**2+28.**2)
    gain = pip[..., 1:]/(pip[..., 1:]+.1)
    drive = np.maximum(0., signal[..., 1:]-signal[..., :1])*gain
    p = p0+(1.-p0)*drive**2/(drive**2+.02**2)
    discrepancy = float(abs(p[..., 6:]-measured).max())
    check(discrepancy < 1.e-11, "daughter activation targets")
    check(np.array_equal(permission_replay(p[..., :6], groups), data["enabled"]),
          "primary switch replay")
    draws = np.concatenate([np.random.default_rng([539177, g]).random((720, 8, 6, 4))
                            for g in groups], axis=1)
    sprout, loss = .12, 1.
    rate = .004+sprout*anchor*gain[..., :6]
    candidate = (~before) & (sprout > 0.) & (draws[..., 0] < -np.expm1(-rate/12.))
    check(not (born & ~candidate).any(), "unrequested birth")
    side = draws[..., 1]-.5
    angle = np.where(born, np.sign(side)*np.deg2rad(25.+80.*abs(side)), theta[:-1])
    check(np.allclose(angle[after], theta[1:][after], atol=1.e-12, rtol=0.), "birth or turn angle")
    strength = signal[..., 7:]*gain[..., 6:]
    rate = loss*(.05+.2*(1.-strength))
    withdraw = before & (shrinking[:-1] | (draws[..., 2] < -np.expm1(-rate/12.)))
    check(np.array_equal(withdraw & after, shrinking[1:]), "committed withdrawal")
    decay = np.exp(-5./30.)
    on = before & ~withdraw & (draws[..., 3] < decay*active[:-1]+(1.-decay)*p[..., 6:])
    check(np.array_equal(on & after, active[1:]), "daughter switch replay")
    change = np.diff(d, axis=0)
    # Independently reconstruct the original request, activity memory,
    # transit gain and 0.2 um/tick ceiling for existing daughters.
    base = np.where(candidate, .1, np.minimum(.2*(.2+.8*gain[..., 6:])*on,
                                             np.maximum(13.75-d[:-1],0.)))
    check(np.max(np.abs(base-data["original"][...,6:]))<1.e-9, "daughter proposal")
    stim = drive**2/(drive**2+.02**2)
    check(np.max(abs(stim-data["stimulus"]))<1.e-10,"activation")
    old = np.zeros_like(stim[0])
    engaged = np.empty_like(stim)
    for t in range(len(stim)):
        old = decay*old+(1.-decay)*stim[t]
        old[:,6:]*=(before[t]|candidate[t])
        engaged[t] = old*data["motors"][t]
    check(np.max(abs(engaged-data["engaged"]))<1.e-10,"engaged motor replay")
    effect = engaged/(.08+engaged)
    if mode=="bulk":
        request=data["original"]
        effect=(request*effect).sum(-1,keepdims=True)/np.maximum(request.sum(-1,keepdims=True),1.e-30)
    else:
        effect=effect[...,6:]
    g=0. if mode in ("delivery","refill") else {"weak":.5,"strong":2.}.get(mode,1.)
    upper=np.where(candidate,.1,np.minimum(.2,np.minimum(13.75-d[:-1],base*(1.+g*effect))))
    check(np.max(abs(upper-data["request"][...,6:]))<1.e-9,"transport request")
    check(np.all(change<=data["approved"][...,6:]+TOL),"daughter membrane")
    check(np.all(change <= upper+TOL) and change.min() >= -.2-TOL, "elongation or withdrawal")
    return dict(requested_births=int(candidate.sum()), births=int(born.sum()),
                pruned=int(lost.sum()), mechanical_losses=int((lost & ~withdraw).sum()),
                target_error=discrepancy)


