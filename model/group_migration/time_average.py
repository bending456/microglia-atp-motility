"""Optional temporal integration of the directional receptor contrast."""
import numpy as np
from receptor_field import PatchSensor


class Integrated(PatchSensor):
    """Exponential average of past fractional slopes in the tissue frame."""
    def __init__(self,*args,tau=30.,**kwargs):
        super().__init__(*args,**kwargs)
        if not np.isfinite(tau) or tau<=0:
            raise ValueError("Choose a finite positive time constant")
        self.retain=np.exp(-self.dt/tau)
        self.vector=None

    def sample(self,pts,w_atp,read):
        d=super().sample(np.asarray(pts,dtype=float),w_atp,read)
        scale=self.kd+d['B']+w_atp*d['A']
        slope=np.stack([d['gx'],d['gy']])/scale
        if self.vector is None:
            self.vector=slope
        else:
            self.vector=self.retain*self.vector+(1.-self.retain)*slope
        d['gx'],d['gy']=scale*self.vector
        return d
