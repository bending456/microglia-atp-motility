"""An opt-in isolated process with paired field samples and regularized receptor odds.

The parent model supplies its receptor ODEs, BDF solver, whole-cell state and
motor. The only signaling change is how existing Gi is assigned to the two
PI3K reactions. Neither historical presets nor the morphology model use this
subclass. Concentrations in the field functions are micromolar.
"""
from dataclasses import dataclass
from math import exp, isfinite

import numpy as np

from migration_model import MicrogliaMigration, load_default, pole_excitation, tip_speed_params


@dataclass(frozen=True)
class ReceptorSignal:
    """Exploratory mix and absolute floor in fractions of total receptors."""
    alpha: float
    epsilon: float

    def __post_init__(self):
        if not 0. <= self.alpha <= 1.:
            raise ValueError("alpha must be a fraction from 0 to 1")
        if not 0. < self.epsilon <= 1.:
            raise ValueError("epsilon must be positive and at most 1")

    def weight(self, state, mp):
        # R and RA refer to total receptor fractions. The floor protects
        # the odds estimate even if desensitization depletes the available pool.
        free, active = max(0., state[0]), max(0., state[1])
        q = active / max(free + active, 1e-9)
        odds = active / (free + self.epsilon)
        h = mp.sensing_power
        return (mp.sensing_half**h + (1.-self.alpha)*q**h + self.alpha*odds**h)

    def excitation(self, front, back, gf, gb, mp):
        """Redistribute a fixed nonnegative total Gi for one two-pole cell."""
        if self.alpha == 0. or mp.sensing == "local":
            return pole_excitation(front, back, gf, gb, mp)
        gf, gb = max(gf, 0.), max(gb, 0.)
        wf = gf * self.weight(front, mp)
        wb = gb * self.weight(back, mp)
        if wf + wb == 0.:
            return 0., 0.
        scale = (gf + gb) / (wf + wb)
        return wf * scale, wb * scale


def pole_samples(r, source, radius=1., decay=200., length=5., f_adp=.3,
                 bath_atp=0., bath_adp=0.):
    """Return (ATP, ADP) at each end of a sensor centered at radial distance r."""
    if (not all(isfinite(x) for x in (r, source, radius, decay, length, f_adp,
                                       bath_atp, bath_adp))
            or min(r, source, length, f_adp, bath_atp, bath_adp) < 0.
            or min(radius, decay) <= 0.):
        raise ValueError("Expected nonnegative field inputs and positive radius and decay")

    def sample(x):
        distance = max(radius, abs(x))
        atp = source * radius / distance * exp(-(distance-radius)/decay)
        return atp + bath_atp, f_adp*atp + bath_adp

    return sample(r-length*.5), sample(r+length*.5)


def clamped_segment(front, back, atp_rel, duration):
    """Pass the sampled agonists exactly through the parent's two-pole interface."""
    af, ab = front[1] + atp_rel*front[0], back[1] + atp_rel*back[0]
    gradient = 2.*(af-ab)/(af+ab) if af+ab > 0. else 0.
    return dict(ATP=.5*(front[0]+back[0]), ADP=.5*(front[1]+back[1]),
                grad=gradient, clamp=True, dur=duration)


class ReceptorTip(MicrogliaMigration):
    def __init__(self, parent, signal):
        super().__init__(parent.m4, parent.m7, cp=parent.cp, mp=parent.mp, V=parent.V)
        self.signal = signal

    def rhs_mig(self, t, y, seg):
        dy = super().rhs_mig(t, y, seg)
        mp, ix = self.mp, self.ix
        if self.signal.alpha == 0. or mp.sensing == "local":
            return dy
        ef, eb = self.signal.excitation(y[self.sl12f], y[self.sl12b],
                                        y[ix["Gi_f"]], y[ix["Gi_b"]], mp)
        # Only replace the two PI3K drives. Same PTEN term and Ca dependence.
        act = mp.k_pi3k * self._fca(max(y[self.iCa], 1e-6)) * (1.-mp.pi3k_block)
        loss = mp.k_pten * (y[ix["I"]] + mp.i0)
        for k, drive in ((ix["PIP3_f"], ef), (ix["PIP3_b"], eb)):
            dy[k] = act * drive * (1.-y[k]) - loss*y[k]
        return dy

    def process_extension(self, C_pip, r0=40., a=1., lam=200., L_tip=5., T=1800.,
                          dt=5., r_stop=2., bath_ATP=0., f_adp=.3, *,
                          bath_ADP=0., finite=True):
        """Return time, radius, velocity and calcium at rest and each step end.

        finite=False replays the analytic gradient with this cell's signal.
        finite=True uses the two actual pole concentrations and their mean
        for the calcium module. Both bath concentrations are spatially uniform.
        """
        if not finite:
            if bath_ADP != 0.:
                raise ValueError("The historical analytic field has no ADP bath")
            return super().process_extension(C_pip, r0=r0, a=a, lam=lam, L_tip=L_tip,
                                             T=T, dt=dt, r_stop=r_stop,
                                             bath_ATP=bath_ATP, f_adp=f_adp)
        if (not all(isfinite(x) for x in (dt, T, r0, r_stop)) or
                dt <= 0. or T < 0. or not 0. <= r_stop <= r0):
            raise ValueError("Expected positive dt, nonnegative T and 0 <= r_stop <= r0")
        y = self.y_rest.copy()
        t, r = 0., r0
        rows = [(t, r, 0., y[self.iCa])]
        while t < T and r > r_stop:
            end = min(len(rows)*dt, T)
            step = end-t
            front, back = pole_samples(r, C_pip, a, lam, L_tip, f_adp, bath_ATP, bath_ADP)
            seg = clamped_segment(front, back, self.mp.atp_rel, step)
            _, state, out = self.simulate_mig([seg], y0=y, max_step=step)
            y = state[-1]
            speed = out["v_proc"][-1]
            r = max(r_stop, r - step*speed/60.)
            t = end
            rows.append((t, r, speed, y[self.iCa]))
        return np.asarray(rows).T


# Frozen retrospective selection. The public v0.7 loaders do not import this module.
SELECTED = ReceptorSignal(alpha=.005, epsilon=.002)


def load_receptor_tip(*, alpha=SELECTED.alpha, epsilon=SELECTED.epsilon, mp=None, **ca_kwargs):
    """Build a fresh isolated model. Supply alpha=0 for occupancy alone."""
    params = tip_speed_params() if mp is None else mp
    return ReceptorTip(load_default(params, **ca_kwargs), ReceptorSignal(alpha, epsilon))
