"""Export the two local trajectories used in Fig. 1 from the main archives."""
from pathlib import Path
import sys, csv
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/"model"/"tools"))
import contact as c
from ramified_geometry import endpoints
from emergence_metrics import score
def main():
    rows=[]
    for name in ("both","contact"):
        with np.load(c.path(("primary",name,10000,60,c.FIRST)), allow_pickle=False) as z:
            k=3
            s=z['soma'][k]
            xy=z['tips'][:,k]
            leader=int(score(z['tips'],z['soma'])['leader'][k])
            arm=xy-s
            d=z['length'][:,k]
            fork,tip=endpoints(arm,d,z['angle'][:,k])
            gain=np.linalg.norm(arm,axis=-1)
            gain=gain-gain[0]
            R=np.array([[-s[0],s[1]],[-s[1],-s[0]]])/60.
            np.testing.assert_allclose(-s@R,[60,0],atol=1.e-10)
            for t in range(len(arm)):
                for a in range(6):
                    x,y=arm[t,a]@R
                    u,v=fork[t,a]@R
                    m,n=tip[t,a]@R
                    rows.append(dict(case=name,group=245,cell=k+1,time_s=5*t,arm=a+1,early=int(a==leader),
                                     x=x,y=y,fx=u,fy=v,tx=m,ty=n,live=int(d[t,a]>0),gain=gain[t,a],
                                     touching=int(np.linalg.norm(xy[t,a])<=2)))
    with (HERE/"example.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=="__main__":
    main()
