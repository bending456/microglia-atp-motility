"""Small one-hour regression test from model/. Requires the compiled kernel."""
from unittest.mock import patch
import numpy as np
import priority60 as p
import priority60_fields as field
import leader_refit as fit
import leader_budget as budget

def check():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    field.prepare((10000,100))
    x=budget.run_controls('pause11',(245,),(60,),match=False)
    with np.load(p.BASE.parent/'mechanism/distance/pause11_245.npz') as z:
        np.testing.assert_allclose(x['tips'][0,0,:361],z['t10000_60'],atol=1.e-8,rtol=0.)
    print("Original pausing trajectory agrees with archived first half.")
    trial=fit.point('pause','off',.67,.38,'test')
    with patch.object(fit,'TEST',(245,)), patch.object(p,'RADII',(60,)):
        block,labels=fit.batch([trial],10000)
    with p.compiled() as audit, patch.object(fit,'audit',return_value=audit):
        r=fit.measure(block,0,*labels[0])
        np.testing.assert_allclose([r['v2024_arrival'],r['rmst60'],r['hit60']],
            [0.9470543534677583,44.13541666666666,6],rtol=0.,atol=1.e-8)
        print("Locked no-priority pausing endpoint, speed and geometry agree.")
        matched=budget.run_controls('pause11',(245,),(60,),match=True)
        t=matched['tips'][:,0]
        expected=np.array([38.33333333333333,36.02083333333333,57.03125,60.])
        for trace in t:
            checks=audit(p.f.positions(60)-p.f.focal.CENTER,trace)
            assert not any(v for k,v in checks.items() if k.endswith(('_frames','_intervals')))
        near=np.linalg.norm(t,axis=-1).min(-1)
        contact=near<=2.
        times=np.where(contact.any(1),contact.argmax(1)/12.,60.)
        np.testing.assert_allclose(times.mean(1),expected,rtol=0.,atol=1.e-8)
        totals=np.linalg.norm(np.diff(t,axis=1),axis=-1).sum(-1)
        err=np.ptp(totals,axis=0).max()
        assert err<1.e-8
        print("Equal-path checks passed. Largest per-cell step mismatch (µm)",err)

if __name__=='__main__':
    check()
