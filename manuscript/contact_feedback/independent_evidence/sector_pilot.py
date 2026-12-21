"""Exploratory image-sector analysis of Pietramale et al., Nat Commun (2025).
Source https://doi.org/10.1038/s41467-025-66708-6, Supplementary Movie 5, first field and Fig. 9d.
Run python sector_pilot.py with numpy, pandas, openpyxl, imageio-ffmpeg, requests.
Files are retrieved only if missing and SHA-256 checked. Use --folder for the output and source directory.
This script measures display occupancy, not traced length or definitive cell identity. No biological p values.
"""
from pathlib import Path
import argparse,hashlib
import numpy as np
import pandas as pd
import openpyxl
import imageio_ffmpeg as ff
import requests

base = 'https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-025-66708-6/MediaObjects/'
excel='41467_2025_66708_MOESM10_ESM.xlsx'
video='41467_2025_66708_MOESM7_ESM.mp4'
checks={excel:'ddc8f13c275dde244779973b129fa0a81738798a3d3ff694000c0b07abfa290c',
        video:'885fc3a013a1e1de9ffe44650ef326d77c457cc03d90c9c1366bc37097ab1b9e'}
names=['left','upper_right','lower_right']
centres=np.array([[560.,720.],[1330.,379.],[1306.,760.]])
lesion=np.array([951.,515.])  # centroid of white spot at displayed minute 30, 0-indexed frame 91
scale=10.9  # 109 pixels at y=960, x=154..262 for the 10-um scale bar
# First sequence displays 30 pre-lesion time points and 45 post-lesion. Each minute label visually
# checked. A pause and lesion symbol at display minute 30 are omitted. Frame index is zero-based.
frame_map={3*m-1:m-31 for m in range(1,30)}
frame_map.update({3*t+105:t for t in range(1,46)})
# t=-30..-2 for display minutes 1..29, t=1..45 for display minutes 31..75.
# e.g. frame 86=29 min, 108=31 min, 165=50 min, 240=75 min.
assert len(frame_map)==74

def fetch(folder,f):
    path=folder/f
    if not path.exists():
        resp=requests.get(base+f,timeout=180)
        resp.raise_for_status()
        if hashlib.sha256(resp.content).hexdigest()!=checks[f]:raise ValueError('source changed')
        path.write_bytes(resp.content)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==checks[f]
    return path

def traces(folder):
    w=openpyxl.load_workbook(fetch(folder,excel),data_only=True)
    x=np.array(list(w['Fig. 9d'].values)[2:],float)[:,1:]
    assert x.shape==(75,15) and np.allclose(x[:30,1:].mean(0),0,atol=1e-5)
    y=np.array(list(w['Fig. 9e'].values)[2:],float)
    assert np.allclose(x[[30,-1],1:8].T,y[:,1:3])
    v=x[:,1:8]
    out=pd.DataFrame(dict(relative_min=x[:,0].astype(int),cytoplasm_mean=v.mean(1),cytoplasm_median=np.median(v,axis=1),
                          lesions_above_baseline=(v>0).sum(1),mitochondria_median=np.median(x[:,8:],axis=1)))
    out.to_csv(folder/'lesion_summary.csv',index=False,float_format='%.8g')
    print(out[out.relative_min.isin([1,10,20,45])].to_string(index=False))

def photo_centre(z,c):
    # Bright cytoplasm within 7 um approximates the centre. No process motion is assigned to this shift.
    x,y=c.astype(int)
    h=77
    r=z[y-h:y+h+1,x-h:x+h+1]
    Y,X=np.ogrid[-h:h+1,-h:h+1]
    g=(X**2+Y**2<=(7*scale)**2)*np.clip(r-200,0,None)
    if g.sum()<1:raise ValueError('no soma')
    return c + [np.sum(g*X)/g.sum(),np.sum(g*Y)/g.sum()]

def measure(z,origin,j,coords,settings):
    # Native RGB frame with 2-pixel grid stride, approximate 0.18 um. No smoothing or registration.
    x,y=origin
    d=330
    x0,y0=map(int,centres[j])
    yy,xx=np.mgrid[y0-d:y0+d:2,x0-d:x0+d:2]
    valid=(xx>=122)&(xx<1818)&(yy>=80)&(yy<1046)&~((xx>1550)&(yy<165))&~((xx<300)&(yy>=930))
    xx,yy=xx[valid],yy[valid]
    d2=(xx-x)**2+(yy-y)**2
    # Keep pixels nearest the designated soma among the three candidates. This does not segment dendrites.
    for i,(a,b) in enumerate(coords):
        if i!=j: valid2=d2<((xx-a)**2+(yy-b)**2);d2=d2[valid2];xx=xx[valid2];yy=yy[valid2]
    r=np.sqrt(d2)/scale
    a,b=lesion-origin
    cosang=((xx-x)*a+(yy-y)*b)/(np.sqrt(d2).clip(min=1e-6)*np.hypot(a,b))
    pix=z[yy,xx]
    soma=pix[r<3.5].mean()
    for r0,r1,theta in settings:
        ring=(r>=r0)&(r<r1)
        crit=np.cos(np.deg2rad(theta))
        for direction,idx in [('toward',cosang>=crit),('away',cosang<=-crit),('lateral',abs(cosang)<crit)]:
            arr=pix[ring&idx]
            yield dict(soma=names[j],x=x,y=y,inner_um=r0,outer_um=r1,half_angle=theta,
                       sector=direction,grid_points=arr.size,soma_mean=soma,mean=arr.mean(),
                       mean_over_soma=arr.mean()/soma,**{'above'+str(k):np.mean(arr>=k) for k in (64,96,128,160)})

def run(folder):
    v=ff.read_frames(str(fetch(folder,video)))
    info=next(v)
    assert info['size']==(1920,1080)
    rows=[]
    for k,data in enumerate(v):
        if k not in frame_map:continue
        img=np.frombuffer(data,np.uint8).reshape(1080,1920,3)
        z=(img[...,0].astype(np.float32)+img[...,2])*.5 # magenta cytoplasmic display, not Dendra2
        track=np.stack([photo_centre(z,c) for c in centres])
        for label,coords in [('fixed',centres),('recentered',track)]:
            for j,origin in enumerate(coords):
                variants=[(10,24,45),(10,24,30),(10,24,60),(8,20,45),(14,27,45)]
                for m in measure(z,origin,j,coords,variants):
                    rows.append(dict(frame=k,relative_min=frame_map[k],mode=label,
                                     shift_um=np.linalg.norm(origin-centres[j])/scale,**m))
    out=pd.DataFrame(rows)
    assert len(out)==74*2*3*5*3
    out.to_csv(folder/'movie_sector_timeseries.csv',float_format='%.8g',index=False)
    return out

def summarize(df,folder):
    group=['mode','soma','inner_um','outer_um','half_angle','sector']
    data=['mean','mean_over_soma','soma_mean','above64','above96','above128','above160']
    def take(lo,hi):
        return df[df.relative_min.between(lo,hi)].groupby(group)[data].mean()
    results=[]
    for blo,bhi in [(-6,-2),(-30,-2)]:
        pre=take(blo,bhi)
        for alo,ahi in [(-26,-22),(1,5),(6,10),(16,20),(20,20),(36,40),(41,45)]:
            post=take(alo,ahi)
            delta=(100*(post/pre-1)).add_suffix('_pct')
            delta['above96_point_change']=100*(post.above96-pre.above96)
            delta['above96_pre']=pre.above96
            delta['above96_post']=post.above96
            results.append(delta.assign(baseline_start=blo,baseline_end=bhi,window_start=alo,window_end=ahi).reset_index())
    effects=pd.concat(results)
    effects.to_csv(folder/'movie_sector_changes.csv',index=False,float_format='%.8g')
    print(effects.query('inner_um==10 and outer_um==24 and half_angle==45 and window_start==16 and baseline_start==-6').round(3).to_string(index=False))
    print('Centroid range in um')
    tracked=df.query('mode=="recentered"').groupby('soma')[['x','y']].agg(['min','max'])
    print((tracked.x['max']-tracked.x['min'])/scale,(tracked.y['max']-tracked.y['min'])/scale)

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--folder',default='.')
    folder=Path(arg.parse_args().folder)
    folder.mkdir(parents=True,exist_ok=True)
    traces(folder)
    summarize(run(folder),folder)
