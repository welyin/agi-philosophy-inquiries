"""Conditional return into a finite number-conserving, five-mode pump."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def creation(state,coeff):
    out={}
    for occ,amp in state.items():
        for i,v in enumerate(coeff):
            end=list(occ)
            end[i]+=1
            key=tuple(end)
            out[key]=out.get(key,0)+v*math.sqrt(end[i])*amp
    return out


def trial(n0,n,sign):
    total=6*n0
    # b_i, r_i, b_j, r_j, a coherent reserve. Identical fixed total in all rows.
    w=np.array([n,1,n,1,math.sqrt(4-2*n*n)])/math.sqrt(6)
    basis=np.linalg.qr(np.column_stack([w,np.eye(5)[:,:4]]))[0]
    basis[:,0]*=float(np.sign(basis[:,0]@w))
    arms=np.array([[sign,1,0,0,0],[1,0,1,0,0],[0,0,sign,1,0]])/(2*math.sqrt(n0))
    projected=arms@basis
    m=math.prod(arms@w)*math.sqrt(total*(total-1)*(total-2))
    limit=n*(1+sign*n)**2/4
    assert abs(m-limit*math.sqrt((1-1/total)*(1-2/total)))<1e-13
    state={(total-3,0,0,0,0):1.}
    for coeff in projected:
        state=creation(state,coeff)
    bins=[sum(abs(amp)**2 for occ,amp in state.items() if total-occ[0]==i) for i in range(4)]
    assert abs(bins[0]-m*m)<1e-12
    norm=sum(bins)
    if abs(m)<1e-13:
        return dict(N=n,sign=sign,forward_amplitude=0.,return_conditioned_on_forward="no forward event")
    dist=[v/norm for v in bins]
    return dict(N=n,sign=sign,forward_amplitude=m,ideal_infinite_pump_amplitude=limit,
                probability_bins_after_heralded_return=dist,eraser_fidelity=dist[0],
                residual_quanta=sum(i*v for i,v in enumerate(dist)),
                two_weak_click_probability_coefficient=m*m*norm,
                unconditional_heralded_work_coefficient=m*m*sum(i*v for i,v in enumerate(bins)))


def run():
    return dict(gap_per_measured_orthogonal_quantum=1.,pump_modes=5,
                finite_pumps=[dict(n0=n0,total=6*n0,rows=[trial(n0,n,s) for n in (.8,1.,1.2) for s in (1,-1)])
                              for n0 in (100,400,1600)],
                conjugate_phase_settings=[dict(cosine_visibility=v,baseline_matched_quadratic=1+1/(2*(1+v)),
                                               dark_equal_pump_amplitude=(1-v)/2) for v in (1,.99,.9,0)])


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for p,q in zip(a,b): compare(p,q)
    elif isinstance(a,str): assert a==b
    else: assert math.isclose(a,b,rel_tol=2e-9,abs_tol=4e-14),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=run()
    path=HERE/"independent_results.json"
    if args.check:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("PASS 3460 independent")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
