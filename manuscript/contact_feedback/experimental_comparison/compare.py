"""Descriptive checks against published mouse hippocampal slice observations.
Run with project Python from any working directory. Original simulations are read only.
The 3 mM sign comparison follows the earlier validation/migration convention.
"""
import csv
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
RESULTS=HERE.parents[2]/'model'/'results'
cases=[
    ('Original priority','ramified','speed_original_on'),
    ('Priority removed','membrane_compare','original_off'),
    ('Dynamic membrane','membrane_compare','membrane_off'),
    ('Local P2Y12','ramified','speed_local'),
    ('Secondary branching','ramified','speed_branch'),
    ('Arm calcium','armca','speed_arm'),
    ('Vesicles','vesicle','speed_vesicle'),
    ('Competition','competition','speed_combined'),
    ('Transport','transport','speed_coupled'),
    ('Stabilisation and inhibition','stability','speed_both'),
    ('Contact feedback','contact','speed_contact')]
def save(name,rows):
    with (HERE/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def score():
    refs=None
    stats=[]
    records=[]
    for label,folder,stem in cases:
        path=RESULTS/folder/'runs'/f'{stem}_3000_40_245.npz'
        with np.load(path,allow_pickle=False) as z:
            soma=z['soma']
            tip=z['tips']
            if 'groups' in z: np.testing.assert_array_equal(z['groups'],np.arange(245,253))
        assert tip.shape==(721,64,6,2) and soma.shape==(64,2)
        np.testing.assert_allclose(np.linalg.norm(soma,axis=1),40)
        if refs is None: refs=(soma,tip[0])
        np.testing.assert_array_equal(soma,refs[0])
        np.testing.assert_array_equal(tip[0],refs[1])
        v=tip-soma[None,:,None,:]
        length=np.linalg.norm(v,axis=-1)
        proximal=(v[0]*(-soma[:,None,:])).sum(axis=-1)>0
        for direction,mask in [('toward',proximal),('away',~proximal)]:
            assert (mask.sum(1)>0).all()
            for minute in (5,10,20,30):
                d=length[minute*12]-length[0]
                cellmeans=(d*mask).sum(1)/mask.sum(1)
                g=cellmeans.reshape(8,8).mean(axis=1)
                arm=d[mask]
                stats.append(dict(stage=label,initial_orientation=direction,minute=minute,
                    processes=len(arm),shortened=int((arm<0).sum()),shortened_gt2=int((arm<-2).sum()),
                    mean_arm_um=arm.mean(),mean_cell_um=cellmeans.mean(),median_arm_um=np.median(arm),
                    preps_with_expected_sign=int(((1 if direction=='toward' else -1)*g>0).sum())))
                if minute==20:
                    for i,j in zip(*np.where(mask)):
                        records.append(dict(stage=label,source=str(path.relative_to(RESULTS)),prep=245+i//8,
                            cell=1+i%8,primary=1+j,initial_orientation=direction,initial_um=length[0,i,j],
                            final_um=length[240,i,j],delta_um=d[i,j]))
                    print(label,direction,len(arm),int((arm<0).sum()),round(arm.mean(),3),round(g.mean(),3),stats[-1]['preps_with_expected_sign'])
    save('orientation_summary.csv',stats)
    save('primary_lengths.csv',records)
def speed():
    out=[]
    for label,folder,stem in (cases[0],cases[-2],cases[-1]):
        with (RESULTS/folder/'summary.csv').open(encoding='utf-8-sig') as f:
            rows=[r for r in csv.DictReader(f) if r['cohort']=='speed' and r['case']==stem[6:] and int(r['radius'])==40]
        assert len(rows)==3
        for year,obs in [('2024',[1.54,1.22,0.97]),('2019',[1.50,2.70,5.30])]:
            error=[]
            for dose,y in zip([1,3,10],obs):
                r,=[r for r in rows if int(r['dose'])==dose*1000]
                pred=float(r[f'v{year}_arrival'])
                error.append(abs(pred-y))
                out.append(dict(stage=label,study=year,dose_mM=dose,published_um_min=y,simulated_um_min=pred,absolute_error=error[-1]))
            print(year,label,'mean absolute error',np.mean(error))
    save('approach_speeds.csv',out)
if __name__=='__main__':
    score()
    speed()
