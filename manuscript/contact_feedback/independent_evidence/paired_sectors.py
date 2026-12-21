"""Summarise the sign of paired display changes with fixed and updated centres.
No pooling across fields. Run after compare.py and wagner_pilot.py.
"""
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
p=pd.read_csv(root/'pietramale_comparison.csv').query('end_min==20')
w=pd.read_csv(root/'wagner_changes.csv').query('baseline==0 and minute==20 and inner_um==10 and outer_um==24 and half_angle==45')
s=pd.read_csv(root/'sun_comparison.csv').rename(columns={'side':'sector'})
s['mode']=s['mode'].replace({'moving':'recentered'})
s['sector']=s['sector'].replace({'front':'toward','back':'away'})
allrows=[]
for name,d,metric in [('Pietramale 2025',p,'change_pct'),('Sun 2019',s,'change_pct'),('Wagner 2026',w,'mean_pct')]:
    wide=d.pivot(index=['soma','mode'],columns='sector',values=metric)
    assert np.isfinite(wide.values).all()
    wide['field']=name
    wide['front_increase']=(wide.toward>0).astype(int)
    wide['rear_decrease']=(wide.away<0).astype(int)
    wide['paired']=wide.front_increase*wide.rear_decrease
    wide['rear_falls_more_than_lateral']=(wide.away<wide.lateral).astype(int)
    allrows.append(wide.reset_index())
out=pd.concat(allrows,ignore_index=True)
out.to_csv(root/'paired_sectors.csv',float_format='%.6g',index=False)
summary=out.groupby(['field','mode'],sort=False).agg(locations=('soma','size'),front_up=('front_increase','sum'),
    rear_down=('rear_decrease','sum'),both=('paired','sum'),lateral_down=('lateral',lambda z:int((z<0).sum())),
    rear_below_lateral=('rear_falls_more_than_lateral','sum'))
summary.to_csv(root/'paired_counts.csv')
print(summary.to_string())
con=out.assign(stricter=out.paired*out.rear_falls_more_than_lateral)
ids=con.groupby(['field','soma'])[['paired','stricter']].min()
stable=ids.groupby(level=0).agg(locations=('paired','size'),both_centres=('paired','sum'),
    both_centres_exceed_lateral=('stricter','sum'))
stable.to_csv(root/'same_locations.csv')
print(stable.to_string())

