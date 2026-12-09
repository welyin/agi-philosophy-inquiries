"""Addition spectroscopy and neutral assembly costs for the same coincident replicas."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
A=.25
DELTA=1.
RANGE=6.


def fourier(side):
    # Two-center kernel at the original registered sites, with periodic images.
    offset=np.arange(-24,25)
    shifts=[]
    v=np.zeros((2,side,side))
    for i in offset:
        for j in offset:
            r2=A*A*(i*i+j*j)
            if r2>RANGE**2:
                continue
            weight=A*math.exp((1-r2)/2)
            v[:,i%side,j%side]+=[weight*i,weight*j]
            shifts.append((i,j))
    fk=np.fft.fft2(v)
    assert np.max(abs(fk.real))<2e-13
    for i in (0,side//2):
        for j in (0,side//2):
            fk[:,i,j]=0
    return np.sqrt(np.sum(abs(fk)**2,axis=0))


def energy(s,m):
    # The sole bright lower level per k; its numerator is stable for tiny s.
    v=m*s
    return -2*v*v/(DELTA+np.hypot(DELTA,2*v))


def cases(s,m):
    e=float(np.mean(energy(s,m)))
    add=float(np.mean(energy(s,m+1)-energy(s,m)))
    prev=float(np.mean(energy(s,m)-energy(s,m-1)))
    frequency=np.hypot(DELTA,2*m*s)
    detune=(m*s/frequency)**2
    return dict(replicas=m,fixed_carrier_remove_mu=0.,fixed_carrier_add_mu=DELTA,
                sea_energy_per_site=e,sea_energy_per_matched_unit=e/m,
                neutral_addition_per_site=add,neutral_second_difference=add-prev,
                common_detuning_unweighted_absorption=float(np.mean(detune)),
                common_detuning_total_weight_below_1p01=float(np.mean(detune*(frequency<1.01))),
                marked_dark_line_frequency=DELTA if m>=2 else None,
                marked_dark_line_weight=1. if m>=2 else None)


def single_block(m,s):
    # Complete m s roles and 2m p roles. Each matrix element is the same within its role.
    big=np.zeros((3*m,3*m))
    big[m:,m:]=np.eye(2*m)
    big[:m,m:2*m]=.6*s
    big[:m,2*m:]=.8*s
    big[m:,:m]=big[:m,m:].T
    en,vec=np.linalg.eigh(big)
    assert abs(sum(en[:m])-energy(s,m))<3e-13
    d=np.diag([0.]*m+[1.]*(2*m))
    dip=vec[:,m:].T@d@vec[:,:m]
    gap=en[m:,None]-en[None,:m]
    detune_at_gap=np.sum(abs(dip[abs(gap-DELTA)<1e-9])**2)
    out=dict(replicas=m,kernel_norm=s,mu_remove=en[m-1],mu_add=en[m],
             common_detuning_line_at_unit=detune_at_gap)
    if m>=2:
        sg=np.zeros(3*m)
        pg=np.zeros(3*m)
        sg[0:2]=[1/math.sqrt(2),-1/math.sqrt(2)]
        pg[m:m+2]=sg[:2]
        op=np.outer(sg,pg)+np.outer(pg,sg)
        amp=vec[:,m:].T@op@vec[:,:m]
        line_weight=np.sum(abs(amp[abs(gap-DELTA)<1e-9])**2)
        assert abs(line_weight-1)<2e-13 and detune_at_gap<1e-20
        out["marked_dark_line_at_unit"]=line_weight
    return out


def calculate():
    s=fourier(64)
    coef=float(np.mean(s))
    rows=[cases(s,m) for m in (1,2,8,32,256,2048)]
    assert all(r["neutral_second_difference"]<0 and r["neutral_addition_per_site"]>=-coef-1e-12 for r in rows)
    return dict(grid_spacing=A,cutoff=RANGE,side=64,torus_coefficient=coef,
                independent_mesh_coefficients={str(n):float(np.mean(fourier(n))) for n in (96,128)},
                pinned_node_kinetic_cost_per_added_pair=8*math.exp(.5-A*A/2),
                rows=rows,explicit_role_checks=[single_block(m,sk) for m in (1,2,7) for sk in (0.,.73)])


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif a is None:
        assert b is None
    else:
        assert math.isclose(a,b,rel_tol=1e-8,abs_tol=3e-10),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    result=calculate()
    if parser.parse_args().check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3570 fixed-number gap, neutral curvature, and resolved spectroscopy verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
