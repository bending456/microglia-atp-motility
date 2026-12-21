"""Image-space test of opposite changes in the Sun et al. (2019) example movie.
DOI 10.3389/fnins.2019.00421, Supplementary Video 2. No inference across animals.
Run python sun_movie.py [path/to/Video_2.AVI] with numpy, opencv-python-headless.
"""
from pathlib import Path
import hashlib, sys, tempfile, csv, urllib.request
from itertools import product
import numpy as np
import cv2

URL = 'https://pmc-oa-opendata.s3.amazonaws.com/PMC6513965.1/Video_2.AVI'
SHA = '5107182191d9c42c435be650ab7a6d16a82862a1a7537b3aaebad10624b84ead'
OUT = Path(__file__).resolve().parent

def read():
    src = Path(sys.argv[1]) if len(sys.argv)>1 else Path(tempfile.gettempdir())/'PMC6513965_Video_2.AVI'
    if not src.exists():
        urllib.request.urlretrieve(URL,src)
    if hashlib.sha256(src.read_bytes()).hexdigest()!=SHA:
        raise ValueError('Movie hash differs from the analysed source')
    cap=cv2.VideoCapture(str(src))
    frames=[]
    while True:
        ok,bgr=cap.read()
        if not ok:break
        frames.append(bgr[:,:,1])
    cap.release()
    assert np.shape(frames)==(100,246,249)
    return np.array(frames)

def write(name,rows):
    with (OUT/name).open('w',encoding='utf-8',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def centers(im):
    # The original paper used maximum projections. Positions are in movie pixels.
    n,labels,stats,cent=cv2.connectedComponentsWithStats(np.uint8(im>210))
    return np.array([c for i,c in enumerate(cent) if i and stats[i,4]>=60])

def identify(frames):
    pts=centers(np.median(frames[:3],axis=0))
    mid=np.array([124,123])
    lesion=pts[np.argmin(np.linalg.norm(pts-mid,axis=1))]
    # Discard the ablated target and any clipped annulus.
    keep=np.linalg.norm(pts-lesion,axis=1)>35
    keep &= np.all((pts>=35)&(pts<np.array(frames.shape[1:][::-1])-35),axis=1)
    pts=pts[keep]
    assert pts.shape==(4,2)
    order=np.argsort(pts[:,1])
    return dict(zip(['North','West','East','South'],pts[order])),lesion

def follow(frames,start):
    pos=[start]
    for i in range(1,len(frames)):
        c=centers(np.median(frames[i-1:i+2],axis=0))
        # Restrict to bright, large soma candidates near the previous centre.
        dist=np.linalg.norm(c-pos[-1],axis=1)
        pos.append(c[np.argmin(dist)] if dist.min()<=7 else pos[-1])
    return np.array(pos)

def features(frames,xy,lesion,inner,outer,halfangle):
    # Use a local square for speed. Pixel angles are relative to the initial lesion.
    r=outer+1
    yy,xx=np.mgrid[-r:r+1,-r:r+1]
    dy,dx=yy[None,:,:],xx[None,:,:]
    x,y=xy.T[:,:,None,None]
    u=dx+x.round()-x
    v=dy+y.round()-y
    h=np.hypot(u,v)
    a,b=lesion[0]-x,lesion[1]-y
    dot=(u*a+v*b)/np.maximum(h*np.hypot(a,b),1e-10)
    rad=(h>=inner)&(h<=outer)
    cut=np.cos(np.deg2rad(halfangle))
    xs=(x.round()+dx).astype(int)
    ys=(y.round()+dy).astype(int)
    assert xs.min()>=0 and ys.min()>=0 and xs.max()<frames.shape[2] and ys.max()<frames.shape[1]
    g=frames[np.arange(len(frames))[:,None,None],ys,xs]
    out={}
    for name,mask in [('toward',rad&(dot>=cut)),('away',rad&(dot<=-cut)),('lateral',rad&(np.abs(dot)<cut))]:
        for t in (30,60,90,'mean'):
            z=g if t=='mean' else (g>=t)*100.
            out[name,t]=(z*mask).sum((1,2))/mask.sum((1,2))
    return out

def main():
    frames=read()
    somas,lesion=identify(frames)
    print('Target and included centres',lesion,somas)
    history=[];checks=[];pivot=[]
    epochs=[0,5,10,15,20,25,30]
    for name,start in somas.items():
        xy=follow(frames,start)
        for tracking,(lo,hi),half in product(['moving','fixed'],[(15,32),(12,28),(18,35)],[45,60]):
            loc=xy if tracking=='moving' else np.repeat(start[None,:],len(frames),axis=0)
            F=features(frames,loc,lesion,lo,hi,half)
            for t in [30,60,90,'mean']:
                primary=(tracking,lo,half,t)==('moving',15,45,60)
                mat=np.stack([F[q,t] for q in ('toward','away','lateral')],axis=1)
                if primary:
                    for i,((x,y),(fr,bk,lat)) in enumerate(zip(xy,mat)):
                        history.append(dict(soma=name,frame=i,sec=i*20,x=x,y=y,front_pct=fr,back_pct=bk,lateral_pct=lat))
                base=mat[:3].mean(0)
                for m in epochs:
                    k=m*3
                    stop=mat[max(k-1,0):max(k-1,0)+3].mean(0)
                    df,db,ds=stop-base
                    row=dict(soma=name,minute=m,front=stop[0],back=stop[1],lateral=stop[2],front_change=df,back_change=db,lateral_change=ds,
                             both=int(df>0 and db<0))
                    if primary:pivot.append(row)
                    checks.append(dict(tracking=tracking,inner=lo,outer=hi,sector_width=2*half,threshold=t,**row))
                    if primary and m==20:
                        print(name,'baseline, 20m, difference',base.round(2),stop.round(2),(stop-base).round(2))
    write('sun_timeseries.csv',history)
    write('sun_paired.csv',pivot)
    write('sun_sensitivity.csv',checks)
    for m in [10,20,30]:
        print('min',m)
        for name in somas:
            r=[i for i in checks if i['soma']==name and i['minute']==m]
            print(name,sum(i['both'] for i in r),'/',len(r),'both. Front positive',sum(i['front_change']>0 for i in r),'back negative',sum(i['back_change']<0 for i in r))
if __name__=='__main__':main()
