"""Separate the joint event from the mean of eight cell-specific event times."""
from pathlib import Path
import pandas as pd
import numpy as np
MODEL=Path(__file__).resolve().parents[1]
OUT=MODEL/'results/leader_review'
OUT.mkdir(parents=True,exist_ok=True)
ROOT=OUT
data=MODEL/'results/priority60'
df=pd.read_csv(data/'preparations.csv')
f=df[(df.radius==60)&(df.dose==10000)].copy()
f['joint_restricted']=f.first_joint.fillna(60.)
assert (f.first_joint.notna()==f.joint60).all()
assert (f.joint_restricted>=f.rmst60-1.e-8).all()
u=f.groupby(['key','mode']).agg(n=('group','count'),cells=('hit60','sum'),joint30=('joint30','sum'),
    joint60=('joint60','sum'),cell_restricted=('rmst60','mean'),joint_restricted=('joint_restricted','mean'),
    late_joint_prop=('late_joint60','mean'),early_speed=('early','mean'),early_advance=('advance','mean'))
u.to_csv(ROOT/'endpoints.csv')
print(u.loc[['pause11','spare11','slow10','slow11','spare10','sensing22']].round(3).to_string())
g=f.set_index(['key','mode','group']).sort_index()
for key in ('pause11','spare11','slow10'):
    diff=g.loc[key,'off'].joint_restricted-g.loc[key,'on'].joint_restricted
    print(key,'joint off minus on (min), paired mean, min, max, n_positive:',diff.mean(),diff.min(),diff.max(),(diff>0).sum())
x=f[(f['mode']=='on')&f.key.isin(['pause11','spare11','slow10'])].pivot(index='group',columns='key',values='early')
print('Early speed signs vs. uniform',((x.T-x.slow10)<0).sum(axis=1).to_dict())
