"""Analysis-only inputs for v0.6.0. No defaults in the simulator are overwritten."""
from pathlib import Path
import csv
import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'validation' / 'sensitivity'
SEED = 61723

# nominal, low, high, active protocols. T = isolated, F = focal, W = wall.
# Independent uniform ranges for h and p. All other ranges are log-uniform.
PARAMS = {
 'sensing_power': (1.7, 1.4, 2., 'TFW'),
 'sensing_half': (.01, .005, .02, 'TFW'),
 'expression_power': (2., 1., 3., 'W'),
 'koff': (1., 2/3, 1.5, 'TFW'),
 'des': (.01, .005, .02, 'TFW'),
 'kGi': (1., 2/3, 1.5, 'TFW'),
 'k_pi3k': (.05, .05/1.5, .075, 'TFW'),
 'p_noise': (.05, .025, .1, 'TW'),
 'v_proc_max': (3., 2., 4.5, 'T'),
 'K_pol': (.05, .025, .1, 'T'),
 'f_adp': (.30, .18, .50, 'TF'),
 'L_tip': (5., 5/1.5, 7.5, 'T'),
 'v_ext_max': (3., 2., 4.5, 'FW'),
 'kappa_phi': (1., .5, 2., 'FW'),
 'sig_phi': (.25, .25/1.5, .375, 'FW'),
 'K_a': (.05, .025, .1, 'FW'),
 'Ltot_fac': (1.6, 1.28, 2., 'FW'),
 'tau_ell': (600., 400., 900., 'FW'),
 'e12_A': (.3, .15, .60, 'W'),
 'eA_A': (1., .5, 2., 'W'),
 'K_A2A': (.3, .15, .6, 'W'),
 'w_rep': (1., .5, 2., 'W'),
 'kappa': (30., 20., 45., 'W'),
 'v_ret_max': (1.5, 1., 2.25, 'W'),
 'V73': (4.5, 2.25, 9., 'W'),
 'k_ado': (1., .5, 2., 'W'),
 'Vbg_adp': (6.6, 3.3, 13.2, 'W'),
}
NOMINAL = {key:v[0] for key,v in PARAMS.items()}


def design(n, seed=SEED, width=1.):
    u = qmc.LatinHypercube(len(PARAMS), seed=seed).random(n)
    columns = {}
    for i,(name,(nom,low,high,_)) in enumerate(PARAMS.items()):
        f = .5 + width*(u[:,i] - .5)
        columns[name] = (low+(high-low)*f if name in ('sensing_power','expression_power')
                         else low*(high/low)**f)
    return [dict(zip(columns, vals)) for vals in zip(*columns.values())]


def save(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (name+'.csv')
    tmp = path.with_suffix('.partial')
    with tmp.open('w',newline='',encoding='utf8') as stream:
        w = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def read(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as stream:
        return list(csv.DictReader(stream))


def mig(p):
    from migration_model import calibrated_params, MigParams
    return calibrated_params(**{k:v for k,v in p.items() if k in MigParams.__dataclass_fields__})


def morph(p, activated):
    from morpho import MorphParams
    return MorphParams(**{k:v for k,v in p.items() if k in MorphParams.__dataclass_fields__},
                       e12=(1.,.7,p['e12_A']), eA=(.05,.3,p['eA_A']), init_phen=2 if activated else 0,
                       tnf_on=activated,allow_transitions=activated)
