"""Exploratory image-sector analysis of Wagner et al., Glia (2026).
Source https://doi.org/10.1002/glia.70207, Video S2, left grayscale overview.
Run python wagner_pilot.py --folder PATH with numpy, pandas, scipy, imageio-ffmpeg, requests.
Occupancy is in display units, not traced length or definitive cell identity.
All inferred soma locations come from a single published field. Do not treat them as independent animals.
"""
from pathlib import Path
import argparse,hashlib
import numpy as np
import pandas as pd
import imageio_ffmpeg as ff
import requests
from scipy.ndimage import gaussian_filter,maximum_filter

url='https://pmc-oa-opendata.s3.amazonaws.com/PMC13476746.1/GLIA-74-0-s004.mov'
sha='e18d37d8956026a911443d855afbf25c3d7ed198152a9a8db958976d26e463c8'
lesion=np.array([247.,269.]) # estimated lesion centre on 5 min frame
scale=33/35  # 33 pixels at y=501, x=6..38 for the 35-um scale bar
frames=list(range(1,47,3))  # 0,5,...75 min confirmed from image labels

def fetch(folder):
    path=folder/'GLIA-74-0-s004.mov'
    if not path.exists():
        r=requests.get(url,timeout=90)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest()!=sha:raise ValueError('source changed')
        path.write_bytes(r.content)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    return path

def detect(im):
    # Blind to post-lesion behaviour, select bright pre-lesion peaks in a ring outside lesion and
    # within roughly 150 um, away from image edges and labels. Prespecification not claimed.
    z=gaussian_filter(im,2.3)
    y,x=np.where((maximum_filter(z,27)==z)&(z>=200))
    d=np.hypot(x-lesion[0],y-lesion[1])
    return np.array([[i,j] for i,j,g in zip(x,y,d) if 65<=g<=140])

def track(z,xy):
    # brightest smoothed peak within a 14-pixel disk around baseline position
    v=gaussian_filter(z,2.3)
    dy,dx=np.mgrid[-14:15,-14:15]
    dx,dy=dx[np.hypot(dx,dy)<=14],dy[np.hypot(dx,dy)<=14]
    result=[]
    for x,y in xy:
        k=np.argmax(v[y+dy,x+dx])
        result.append([x+dx[k],y+dy[k]])
    return np.array(result)

def run(folder):
    stream=ff.read_frames(str(fetch(folder)))
    assert next(stream)['size']==(960,540)
    images=np.array([np.frombuffer(f,np.uint8).reshape(540,960,3)[:,:480].mean(2) for k,f in enumerate(stream) if k in frames])
    assert len(images)==16
    xy=detect(images[0])
    assert len(xy)==8
    rows=[]
    for time,img in enumerate(images):
        for mode,points in [('fixed',xy),('recentered',track(img,xy))]:
            for j,(x,y) in enumerate(points):
                Y,X=np.mgrid[y-28:y+29,x-28:x+29]
                d=np.hypot(X-x,Y-y)
                soma=img[Y[d<4],X[d<4]].mean()
                own=np.ones_like(d,dtype=bool)
                for i,(a,b) in enumerate(points):
                    if i!=j:own&=d<np.hypot(X-a,Y-b)
                a,b=lesion-[x,y]
                cosang=((X-x)*a+(Y-y)*b)/(d.clip(min=1e-6)*np.hypot(a,b))
                for r0,r1,theta in [(10,24,45),(10,24,30),(10,24,60),(8,20,45),(14,27,45)]:
                    ring=(d>=r0*scale)&(d<r1*scale)&own
                    crit=np.cos(np.deg2rad(theta))
                    for key,idx in [('toward',cosang>=crit),('away',cosang<=-crit),('lateral',abs(cosang)<crit)]:
                        arr=img[Y[ring&idx],X[ring&idx]]
                        rows.append(dict(minute=time*5,frame=frames[time],soma=j+1,x=x,y=y,
                            shift_um=np.linalg.norm(points[j]-xy[j])/scale,mode=mode,inner_um=r0,outer_um=r1,half_angle=theta,
                            sector=key,pixels=arr.size,mean=arr.mean(),soma_mean=soma,mean_over_soma=arr.mean()/soma,
                            **{'above'+str(k):np.mean(arr>=k) for k in (64,96,128,160)}))
    df=pd.DataFrame(rows)
    df.to_csv(folder/'wagner_timeseries.csv',index=False,float_format='%.8g')
    labels=['soma','mode','inner_um','outer_um','half_angle','sector']
    numeric=['mean','mean_over_soma','soma_mean','above64','above96','above128','above160']
    def get(m):
        return df[df.minute==m].set_index(labels)[numeric]
    table=[]
    for start in (0,5):
        pre=get(start)
        for t in (20,45,75):
            post=get(t)
            pct=(100*(post.iloc[:,:3]/pre.iloc[:,:3]-1)).add_suffix('_pct')
            change=(100*(post.iloc[:,3:]-pre.iloc[:,3:])).add_suffix('_point_change')
            table.append(pd.concat([pct,change],axis=1).assign(baseline=start,minute=t).reset_index())
    effects=pd.concat(table)
    effects.to_csv(folder/'wagner_changes.csv',index=False,float_format='%.8g')
    primary=effects.query('inner_um==10 and outer_um==24 and half_angle==45')
    for (_,d) in primary.groupby(['baseline','mode','minute']):
        summary=d.pivot(index='soma',columns='sector',values='mean_pct')
        print(_,summary.round(1).median().round(1).to_dict(),int(((summary.toward>0)&(summary.away<0)).sum()))
    print(primary.query('baseline==0 and mode=="recentered"').pivot(index=['soma','sector'],columns='minute',values='mean_pct').round(1))
    print(df.groupby('soma').shift_um.max())

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--folder',default='.')
    folder=Path(arg.parse_args().folder)
    folder.mkdir(parents=True,exist_ok=True)
    run(folder)
