"""Shared planar collision filter for straight shafts with 5 µm somata."""
import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import shutil
import tempfile
import numpy as np

SOURCE = Path(__file__).with_suffix('.c')


@lru_cache(maxsize=1)
def backend():
    base = Path(os.getenv('LOCALAPPDATA', tempfile.gettempdir()))/'MicrogliaModels'/'validation-build'
    base.mkdir(exist_ok=True,parents=True)
    compiler = os.getenv("CC") or shutil.which("cc") or str(base/'ziglang/zig.exe')
    suffix = '.dll' if os.name=='nt' else '.so'
    raw = SOURCE.read_bytes()
    library = base/('clear-'+hashlib.sha256(raw).hexdigest()[:24]+suffix)
    if not library.exists():
        with tempfile.TemporaryDirectory(dir=base) as temp:
            path = Path(temp)/library.name
            (Path(temp)/'clear.c').write_bytes(raw)
            cmd = [compiler]
            env = os.environ.copy()
            if Path(compiler).stem=='zig':
                cmd.append('cc')
                env.setdefault("ZIG_GLOBAL_CACHE_DIR",str(base/'cache'))
            subprocess.run(cmd+['-std=c99','-O3','-fPIC','-shared','clear.c','-lm','-o',str(path)],
                           cwd=temp,env=env,check=True)
            try:
                os.link(path,library)
            except FileExistsError:
                pass
    lib = ct.CDLL(str(library))
    f = np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    g = np.ctypeslib.ndpointer(dtype=np.int64,flags="C_CONTIGUOUS")
    lib.prepare_clear.argtypes = [ct.c_int,f,f,f,g]
    lib.advance_clear.argtypes = [ct.c_int,ct.c_int]+[f]*7+[ct.c_int,f,ct.c_double,ct.c_double,g]
    return lib


def dense(x):
    return np.ascontiguousarray(x,dtype=float)


def v(phi):
    return np.stack([np.cos(phi),np.sin(phi)],axis=-1)


class Clear:
    def __init__(self,n,obstacles=(),extent=(0.,0.)):
        if not 1<=n<=64:
            raise ValueError('Invalid block size')
        self.n=n
        self.obs=dense(obstacles).reshape(-1,3)
        self.extent=tuple(map(float,extent))
        if (len(self.extent)!=2 or not np.isfinite(self.extent).all() or
                not np.isfinite(self.obs).all() or (self.obs[:,2]<=0.).any()):
            raise ValueError('Invalid domain or obstacles')
        self.lib=backend()
        self.ev=np.zeros(6,np.int64)

    def stats(self):
        return dict(zip(('raised','trim_disk','trim_pair','limited_translation','tip_changed','steps'),
                        map(int,self.ev),strict=True))

    def start(self,soma,ell,phi):
        soma,d=dense(soma),v(phi)
        length=np.array(ell,dtype=float,order='C',copy=True)
        if (not len(soma) or soma.shape!=(len(soma),2) or length.shape!=(len(soma),6)
                or phi.shape!=ell.shape or len(soma)%self.n
                or not all(np.isfinite(x).all() for x in (soma,d,length))):
            raise ValueError('Inconsistent starting geometry')
        for j in range(0,len(soma),self.n):
            code=self.lib.prepare_clear(self.n,soma[j:],dense(d[j:]),length[j:],self.ev)
            if code:
                raise ValueError(f'Infeasible initialization {code}')
        return length

    def advance(self,soma,offset,soma_new,ell,phi,budget,step=None,lmax=60.):
        n=len(soma)
        if (n%self.n or soma.shape!=(n,2) or soma_new.shape!=(n,2) or offset.shape!=(n,6,2)
             or ell.shape!=(n,6) or phi.shape!=ell.shape):
            raise ValueError('Inconsistent motion arrays')
        old=dense(offset)
        s=np.array(soma_new,dtype=float,order='C',copy=True)
        new=dense(ell[...,None]*v(phi))
        if step is None:
            if not np.array_equal(soma,s):
                raise ValueError('Moving cells need explicit caps')
            step=np.hypot(*(new-old).transpose(2,0,1))
        caps=dense(np.broadcast_to(step,(n,6)))
        b=dense(np.broadcast_to(np.ravel(budget),(n,)))
        mx=dense(np.broadcast_to(np.ravel(lmax),(n,)))
        if (not all(np.isfinite(x).all() for x in (soma,old,s,new,caps,b,mx)) or (caps<0).any()
                or (b<30.).any() or (mx<5.).any()):
            raise ValueError('Invalid request or budget')
        code=self.lib.advance_clear(self.n,n//self.n,dense(soma),old,s,new,caps,
                                    b,mx,len(self.obs),self.obs,*self.extent,self.ev)
        if code:
            raise ValueError(f'Infeasible shaft update {code}')
        return s,np.hypot(new[...,0],new[...,1]),np.arctan2(new[...,1],new[...,0])


if __name__=='__main__':
    print(backend())
