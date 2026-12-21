"""Closed-loop focal motion with no preselected, protected or ranked arm.

Use the one-hour model's pause11 *off* motor, geometry, and paired random
streams. A caller supplies the signal model, advanced once per 5 s interval.
All concentrations are in µM, all positions in µm. Use separate processes
for parallel runs, since the original motor installs scoped module patches.
"""
from contextlib import nullcontext
from dataclasses import replace

import numpy as np

import priority60 as p
from receptor_field import Patches


def _motor(equal_caps, deterministic):
    spec = p.setting("pause11", "off")
    case = spec.motor
    # A plain Profile cannot invoke Focus/Reserve logic. The remaining
    # nested priority switch controls bypass of the random pause process.
    if (type(case) is not p.pm.Profile or case.motor.priority or spec.kind != "none"
            or case.basal != 1. or case.gain != 0.):
        raise ValueError("The no-priority motor definition has changed")
    if equal_caps or deterministic:
        case = replace(case, spread=0.)
    if deterministic:
        case = replace(case, motor=replace(case.motor, low=1., high=1.))
    return replace(spec, motor=case)


def _reader(mode, dose, radius):
    """Read one time slice as often as needed, without advancing a clock."""
    if mode not in ("focal", "zero", "uniform"):
        raise ValueError("Unknown exposure mode")
    if not np.isfinite(dose) or dose < 0:
        raise ValueError("Invalid ATP source")
    if mode == "zero" or dose == 0:
        def read(step, points):
            return tuple(np.zeros(points.shape[:-1]) for _ in range(4))
    else:
        if dose not in p.D:
            raise ValueError(f"Choose a stored source concentration from {p.D}")
        field = p.load(int(dose), 100)

        def read(step, points):
            shape = points.shape[:-1]
            if mode == "uniform":
                a, b = field.sample(step, radius)
                return np.full(shape, a), np.full(shape, b), np.zeros(shape), np.zeros(shape)
            distance = np.linalg.norm(points - p.f.focal.CENTER, axis=-1)
            a, b = field.sample(step, distance)
            return a, b, np.zeros(shape), np.zeros(shape)
    return read


def _shaft_reader(read, index, soma, offsets, lengths, base):
    """Bind the *current* time and shaft positions, including pre-move tips."""
    def sample(fractions):
        f = np.asarray(fractions, dtype=float)
        if f.ndim != 1 or not np.isfinite(f).all() or np.any((f < 0.) | (f > 1.)):
            raise ValueError("Expected one-dimensional shaft fractions in [0, 1]")
        # At f=0 start just outside the soma. At f=1 reproduce the tip.
        proportion = f + (1.-f)*(base/lengths[..., None])
        points = soma[:, None, None, :] + offsets[:, :, None, :]*proportion[..., None]
        return read(index, points)[:2]
    return sample


def simulate(signal_factory, dose, groups=tuple(range(245, 253)), radius=60, steps=120,
             *, mode="focal", equal_caps=True, expected=False, ideal=False,
             deterministic=False):
    """Run a preparation-major batch of eight cells per group, returning arrays.

    signal_factory(mp, mo, expr, initial_ell, dose) returns a callable taking
    (ell, smp, shaft_sample). It returns the two (N, 6) motion inputs sa, sr.
    shaft_sample(fractions) returns ATP and ADP, each (N, 6, len(fractions)).
    Fractions run from the soma surface to the current tip. The signal sees
    no tip ranks, contacts, or source coordinates.

    mode="uniform" uses the focal ATP and ADP history at the nominal soma
    radius for every site and probe. expected=True uses noiseless receptor
    sampling. ideal=True isolates individual cells and uses regular six-arm
    arrays with independent seeded rotations. deterministic=True preserves
    the selected starting layout while eliminating all dynamical noise,
    intercell expression variation, cap variation and pauses.

    tips is (steps+1,N,6,2) and soma is (N,2), both relative to the source.
    enabled and gate (sa) are (steps,N,6). atp and adp are pre-motion
    (steps,N,7), soma first. caps is (N,6) in µm/min, expr is (N,).
    """
    groups = tuple(groups)
    if (not groups or not np.isfinite(radius) or radius <= 0 or
            not isinstance(steps, (int, np.integer)) or not 1 <= steps <= p.STEPS):
        raise ValueError("Need groups, a positive radius and 1 to 720 intervals")
    read = _reader(mode, dose, radius)
    spec = _motor(equal_caps, deterministic)
    f = p.f
    seeds = [70000 + g for g in groups]
    soma = np.vstack([f.positions(radius) for _ in groups])
    n = len(soma)
    mp = f.params("adapted")
    mo = f.projected_params(w_rep=2., allow_transitions=False, tnf_on=False,
                            ell_min=5., tau_expr=np.inf)
    poses, noise, expression = zip(*(p.initial(g) for g in groups))
    draws = np.concatenate([block[:steps] for block in noise], axis=1)
    expr = np.concatenate(expression)
    if deterministic:
        draws.fill(0.)
        expr.fill(1.)
    if ideal:
        rotations = np.vstack([np.random.default_rng([43811, s]).uniform(0., 2*np.pi, (8, 1))
                               for s in seeds])
        phi = rotations + (2*np.pi/mo.K)*np.arange(mo.K)
        initial = np.full((n, mo.K), mo.ell0[0])
    else:
        start = np.vstack(poses)
        phi = start[:, 9:]
        initial = np.maximum(start[:, 3:9], mo.ell_min)
    geometry = p.Clear(1 if ideal else 8)
    ell = geometry.start(soma, initial, phi)
    signal = signal_factory(mp, mo, expr.copy(), ell.copy(), dose)
    cfg = Patches(samples=None) if expected or deterministic else Patches()
    sensor = f.Integrated(mp, mo, seeds[0], tau=30., cfg=cfg)
    sensor.rng = [p.BlockRandom([np.random.default_rng([811, s, i]) for s in seeds])
                  for i in (0, 1)]
    l0 = np.array([[mo.ell0[0]]])
    sd = np.array([[0. if deterministic else mo.ell_sd[0]]])
    lmax, budget = mo.ell_max[0], mo.K*mo.ell0[0]*mo.Ltot_fac
    caps = np.vstack([f.limits(s, spec.motor, 8) for s in seeds])
    tips = np.empty((steps+1, n, 6, 2))
    gate = np.empty((steps, n, 6))
    atp, adp = (np.empty((steps, n, 7)) for _ in range(2))
    flags = []
    with p.streams(seeds), p.motion(f.sr, seeds[0], spec.motor, spec=spec, trace=flags), \
         (nullcontext() if deterministic else f.correlated(f.sr, seeds[0], spec.motor.motor.memory)):
        for i in range(steps):
            offsets = f.offset(ell, phi)
            xy = soma[:, None, :]+offsets
            tips[i] = xy-f.focal.CENTER
            points = np.concatenate([soma[:, None], xy], axis=1).reshape(-1, 2)
            sites = sensor.sample(points, mp.atp_rel, lambda pts: read(i, pts))
            smp = {k: v.reshape(n, 7) for k, v in sites.items()}
            atp[i], adp[i] = smp["A"], smp["B"]
            sample = _shaft_reader(read, i, soma, offsets, ell, mo.R_soma)
            sa, sr = signal(ell, smp, sample)
            for x in (sa, sr):
                if np.shape(x) != ell.shape or not np.isfinite(x).all():
                    raise ValueError("Expected finite motion signals of shape (N, 6)")
            gate[i] = sa
            goal, angle = f.sr.projected_step(ell, phi, sa, sr, smp, l0, sd, lmax,
                                              mo, mp, 5., draws[i, :, :6], draws[i, :, 6:])
            _, ell, phi = geometry.advance(soma, offsets, soma, goal, angle, budget, lmax=lmax)
            if (np.any(ell > lmax+1.e-7) or np.any(ell < mo.ell_min-1.e-7)
                    or np.any(ell.sum(axis=1) > budget+1.e-7)):
                raise ArithmeticError("Length bound exceeded")
    tips[-1] = soma[:, None]+f.offset(ell, phi)-f.focal.CENTER
    enabled = np.asarray(flags)
    speed = np.linalg.norm(np.diff(tips, axis=0), axis=-1)*12.
    if (np.any(speed > caps+1.e-7) or np.any(speed[~enabled] > 1.e-7)
            or (deterministic and not enabled.all())):
        raise ArithmeticError("Tip capacity or pause violated")
    return dict(tips=tips, soma=soma-f.focal.CENTER, enabled=enabled, gate=gate,
                caps=caps, expr=expr, atp=atp, adp=adp)
