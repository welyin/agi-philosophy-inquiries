"""Exact fixed-total-momentum six-photon blocks; direct Taylor time evolution."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
Q=64*2*math.pi/400
M=100
J=.1
P_ARR=(math.sin(math.pi/3)**2)**3*.42925049636428
PHOTONS=6
HEAT=1/(1+math.exp(.4))-1/(1+math.exp(3))


def run(width, index, sign, t, initial_phase, link_phases=(0.,0.)):
    p0=index*2*math.pi/400
    total=p0+sign*Q*2
    basis=[(row,forward) for row in range(width) for forward in range(7)]
    kinetic=np.array([((total-sign*Q*(2*f-PHOTONS))**2-p0**2)/(2*M) for row,f in basis])
    source_momentum=np.array([total-sign*Q*(2*f-PHOTONS) for row,f in basis])
    light_momentum=np.array([sign*Q*(2*f-PHOTONS) for row,f in basis])
    H=np.diag(kinetic).astype(complex)
    for i,(row,f) in enumerate(basis):
        if row==0:
            k=basis.index((1,f))
            H[k,i]=-J*np.exp(1j*link_phases[0])
            H[i,k]=H[k,i].conjugate()
        if row==1 and width==3 and f>0:
            k=basis.index((2,f-1))
            H[k,i]=-J*np.sqrt(f*(7-f)/12)*np.exp(1j*link_phases[1])
            H[i,k]=H[k,i].conjugate()
    dims=np.array([r for r,f in basis])
    psi=np.zeros(len(basis),complex)
    psi[basis.index((0,4))]=1/math.sqrt(2)
    psi[basis.index((1,4))]=np.exp(1j*initial_phase)/math.sqrt(2)
    on=np.vdot(psi,(H-np.diag(kinetic))@psi).real
    # Independent of diagonalisation. 24 terms, ||argument|| <= .5 per slice.
    steps=max(1,math.ceil(2*t*np.linalg.norm(H,np.inf)))
    for _ in range(steps):
        increment=psi.copy()
        new=psi.copy()
        for n in range(1,25):
            increment=(-1j*t/(steps*n))*(H@increment)
            new+=increment
        psi=new
    distribution=np.abs(psi)**2
    assert abs(distribution.sum()-1)<3e-13
    impulse=distribution@(source_momentum-p0)
    other=distribution@(light_momentum-sign*2*Q)
    assert abs(impulse+other)<3e-13
    off=-np.vdot(psi,(H-np.diag(kinetic))@psi).real
    delivered=distribution@kinetic
    assert abs(on+off-delivered)<3e-13
    r=np.array([sum(distribution[dims==a]) for a in range(width)])
    ideal_basis=[(0,4),(1,4)]+([(2,3)] if width==3 else [])
    assert max(distribution[i] for i,k in enumerate(basis) if k not in ideal_basis)<1e-20
    I=source_momentum-p0
    row3=(dims==2)
    # Explicit probability over all shots and independent hot, cold records.
    eh,ec=1/(1+math.exp(.4)),1/(1+math.exp(3))
    moment=np.zeros(3)
    for hot,ph in [(0,1-eh),(1,eh)]:
        for cold,pc in [(0,1-ec),(1,ec)]:
            h3=row3*(hot-cold)
            moment+=ph*pc*P_ARR*np.array([distribution@I,distribution@h3,distribution@(I*h3)])
    return {"row_conditional":r.tolist(),"row_all_heat":list(HEAT*P_ARR*r),
            "all_source_momentum":impulse*P_ARR,"all_emitted_light_momentum":other*P_ARR,
            "all_switch_kinetic":delivered*P_ARR, "on_work":float(P_ARR*on),
            "covariance":float(moment[2]-moment[0]*moment[1])}


def compute():
    out={}
    for fraction in [.5,2/3]:
        t=fraction*math.pi/(math.sqrt(2)*J)
        rows={}
        for width,index,sign in [(2,0,1),(3,0,1),(3,0,-1),(3,640,1),(3,640,-1)]:
            a=run(width,index,sign,t,math.pi/4)
            # rephase rows (|2>,|3>) and the preparation consistently
            b=run(width,index,sign,t,math.pi/4+.47,(.47,1.13))
            for name in a:
                np.testing.assert_allclose(a[name],b[name],atol=3e-13)
            rows[f"{width}_{index}_{sign}"]=a
        width2=run(2,0,1,t,3*math.pi/4)
        wide=run(3,640,1,t,3*math.pi/4)
        np.testing.assert_allclose(width2["row_conditional"],rows["2_0_1"]["row_conditional"],atol=1e-13)
        assert abs(wide["row_conditional"][1]-rows["3_640_1"]["row_conditional"][1])>1e-2
        rows["ambiguous_phase_two_row_all_heat"]=width2["row_all_heat"]
        rows["ambiguous_phase_two_row_work_on"]=width2["on_work"]
        rows["ambiguous_phase_wide_moving_all_heat"]=wide["row_all_heat"]
        out[str(fraction)]=rows
    return {"feeder":P_ARR, "cases":out}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,atol=3e-12,rtol=3e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=HERE/"independent_results.json"
    current=compute()
    if args.check:
        compare(json.loads(path.read_text(encoding="utf-8")),current)
        print("2959 independent six-photon blocks OK")
    else:
        path.write_text(json.dumps(current,indent=2)+"\n",encoding="utf-8")
