"""Paired tip protocols for the broad and narrower uncertainty designs."""
import argparse
import numpy as np
from uncertainty_design import design, PARAMS, SEED, save, mig, OUT
from tip_screen import batch, load_default

DOSES = [30,100,300]
FIELDS = [k for k,v in PARAMS.items() if 'T' in v[3] and k not in ('sensing_power','sensing_half','f_adp')]


def simulate(rows, name, doses=DOSES):
    def col(k):
        return np.array([r[k] for r in rows])[:,None]
    results = batch(col('sensing_power'),col('sensing_half'),np.array(doses),
                    f_adp=col('f_adp'),varied={k:col(k) for k in FIELDS})
    out=[]
    for i,p in enumerate(rows):
        rec=dict(id=i,**p)
        for j,dose in enumerate(doses):
            hit = results['arrival_s'][i,j]
            rec[f'advance_{dose}'] = results['advance_um'][i,j]
            rec[f'arrival_{dose}'] = hit if np.isfinite(hit) else ''
            rec[f'speed_{dose}'] = results['mean_um_min'][i,j]
        out.append(rec)
    save(name,out)
    print(name,len(rows),[sum(r[f'arrival_{d}']!='' for r in out) for d in doses],flush=True)
    return out


def verify(rows):
    # Independent BDF checks on fixed indices with perturbed kinetics and geometry.
    checks=[]
    for i in range(10):
        dose = DOSES[i % len(DOSES)]
        p=rows[i]
        cell = load_default(mig({k:p[k] for k in PARAMS}))
        trace = cell.process_extension(dose,dt=10.,f_adp=p['f_adp'],L_tip=p['L_tip'])
        t,r,*_=trace[:,-1]
        assert 2. <= r <= 40. and 0. < t <= 1800.
        hit = t if r==2. else ''
        checks.append(dict(id=i,source=dose,reference_um=r,screen_um=40.-p[f'advance_{dose}'],
                           BDF_arrival_s=hit,screen_arrival_s=p[f'arrival_{dose}']))
        print(checks[-1],flush=True)
    save('tip_checks',checks)
    for row in checks:
        assert row['BDF_arrival_s']==row['screen_arrival_s']
        assert abs(row['reference_um']-row['screen_um'])<.01


if __name__ == '__main__':
    from uncertainty_wall import CHECKS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checks-only',action='store_true')
    if parser.parse_args().checks_only:
        from uncertainty_design import read
        broad = [{k:float(v) if v else '' for k,v in r.items()} for r in read('tip')]
    else:
        broad = simulate(design(512), 'tip')
        simulate(design(256,SEED+1,.5), 'tip_narrow')
        simulate(CHECKS, 'tip_coupled')
    verify(broad)
