"""Numerical check on the released Q tables, independent of the simulation code.
Test one-step normalization, constant-input semigroup, both Kolmogorov equations
and a time-varying forward/backward recursion. No fitted values are changed.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import expm
MODEL=Path(__file__).resolve().parents[1]
OUT=MODEL/'results/leader_review'
OUT.mkdir(parents=True,exist_ok=True)
root=OUT
data=MODEL/'inputs'
src=pd.read_csv(data/'parameters/receptor_generators.csv')
test=pd.read_csv(data/'source_data/audit_receptor_matrices.csv')
rows=[]
for name,b in src.groupby('scheme'):
    def mat(c):return b.pivot(index='i',columns='j',values=c).to_numpy()
    base=mat('Q0_per_s')
    slope=mat('Q1_per_uM_s')
    np.testing.assert_allclose(slope*1e6,mat('Q1_per_M_s'),rtol=1e-12,atol=1e-10)
    n=len(base)
    seq=[]
    for L in test[test.scheme==name].ligand_uM:
        Q=base+L*slope
        assert (Q[~np.eye(n,dtype=bool)]>=0).all()
        P=expm(.5*Q)
        # Time-homogeneous forward and backward derivatives are PQ and QP.
        eqerr=abs(P@Q-Q@P).max()/max(1.,abs(Q).max())
        semigroup=abs(expm(.2*Q)@expm(.3*Q)-P).max()
        qsum=abs(Q.sum(axis=1)).max()
        mass=abs(P.sum(axis=1)-1).max()
        assert P.min()>-1e-12 and mass<1e-10 and eqerr<1e-10 and semigroup<1e-10
        ratio=np.nan
        if n==4 and L>0:
            i=np.arange(4);j=(i+1)%4
            ratio=Q[i,j].prod()/Q[j,i].prod()
        rows.append(dict(scheme=name,input_uM=L,min_P=P.min(),P_row_error=mass,Q_row_error=qsum,
                         relative_PQ_QP=eqerr,semigroup_residual=semigroup,cycle_ratio=ratio))
        seq.append(P)
    # A small synthetic probability vector and bounded terminal payoff.
    # P_i multiply the forward row on the right, or the backward column on the left.
    prob=np.arange(1,n+1,dtype=float);prob/=prob.sum()
    reward=np.linspace(0.,1.,n)
    fwd=[prob]
    for P in seq:fwd.append(fwd[-1]@P)
    bwd=[reward]
    for P in reversed(seq):bwd.append(P@bwd[-1])
    value=np.array([f@v for f,v in zip(fwd,bwd[::-1],strict=True)])
    assert np.ptp(value)<1e-12 and all(abs(x.sum()-1)<1e-10 for x in fwd)
    for rec in rows[-len(seq):]:
        rec['forward_backward_spread']=np.ptp(value)
out=pd.DataFrame(rows)
assert len(out)==56
out.to_csv(root/'probability_check.csv',index=False)
print(out.groupby('scheme').max()[['P_row_error','semigroup_residual','cycle_ratio','forward_backward_spread']].to_string())
print('Largest normalized PQ-QP residual',out.relative_PQ_QP.max(),'minimum P',out.min_P.min())
