"""Extract the original 64-cell branch time course for the ramification figure.
Re-extraction uses the two historical raw archives. The CSV suffices for plotting.
"""
from pathlib import Path
import csv
import numpy as np
D=Path(__file__).resolve().parent
r=D.parents[2]/'model'/'results'/'ramified'/'runs'
out=[]
for dose,stage in [(0,'control'),(10000,'primary')]:
    with np.load(r/f'{stage}_branch_{dose}_60_245.npz') as z:
        d=z['length']
    assert d.shape==(721,64,6)
    for t in range(len(d)):
        out.append(dict(dose=dose,seconds=t*5,total=6+(d[t]>0).sum()/64,
                         visible=6+(d[t]>=2).sum()/64))
with (D/'ramification.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print(max(row['total'] for row in out),out[-1])
