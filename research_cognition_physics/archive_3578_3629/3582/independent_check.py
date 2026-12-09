"""A nonuniform inversion-symmetric stripe can store actual orbital work without node recoil."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
C=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
A=C["spacing"]
DELTA=C["detuning"]
TAU=C["pulse_width"]
ANGLE=np.arange(6)*math.pi/3
DIR=np.column_stack((np.cos(ANGLE),np.sin(ANGLE)))
STEP=np.array([(1,0),(0,1),(-1,1),(-1,0),(0,-1),(1,-1)])
G=math.sqrt(math.e)*A*math.exp(-A*A/2)
GP=G*(1/A-A)
H=np.diag([0.]+[float(DELTA)]*6)
H[0,1:]=H[1:,0]=G
E,V=np.linalg.eigh(H)
LOW=V[:,0]


def evol(h,u,t):
    ev,basis=np.linalg.eigh(h)
    return basis@(np.exp(-1j*ev*t)*(basis.T@u))


def local_bond_derivative(state):
    # The original t_8' is identical for both directions and cancels in the net force.
    return 2*GP*(state[0].conjugate()*state[1:]).real


def net_forces(plus,minus):
    d=np.array([local_bond_derivative(plus),local_bond_derivative(minus)])
    result=[]
    for parity in (0,1):
        f=np.zeros(2)
        for j,v in enumerate(DIR):
            neighbor=(parity+STEP[j,0])%2
            f+=v*(d[parity,j]+d[neighbor,(j+3)%6])
        result.append(float(np.linalg.norm(f)))
    return max(result)


def drive(h,channel):
    vals=np.cos(2*ANGLE) if channel=="C" else np.sin(2*ANGLE)
    op=np.diag(np.r_[0.,vals])
    records=[]
    states=[]
    for sign in (1,-1):
        hd=H+sign*h*op
        u=evol(hd,LOW,TAU)
        p=abs(V.T@u)**2
        w=float((E-E[0])@p)
        work_switch=sign*h*(LOW@(op@LOW)-np.vdot(u,op@u).real)
        assert abs(w-work_switch)<3e-13
        records.append(dict(drive_sign=sign,work=w,dark_probability=sum(p[1:-1]),upper_probability=p[-1]))
        states.append(u)
    force_samples=[]
    for time in (TAU/3,TAU,.9,2.75,6.):
        if time<=TAU:
            p=evol(H+h*op,LOW,time)
            m=evol(H-h*op,LOW,time)
        else:
            p,m=(evol(H,s,time-TAU) for s in states)
        force_samples.append(net_forces(p,m))
        for u in (p,m):
            assert np.linalg.norm(u[1:4]-u[4:])<3e-13
    assert max(force_samples)<2e-12
    contrast=records[0]["work"]-records[1]["work"]
    if channel=="S":
        assert abs(contrast)<4e-13
    return dict(h=h,channel=channel,sites=records,work_positive_minus_negative_stripe=contrast,
                mean_work_per_site=sum(r["work"] for r in records)/2,
                sampled_net_force_residual=max(force_samples))


def calculate():
    pair_weight=float(np.linalg.norm(LOW[1:])**2)/2
    for weights in (np.sin(2*ANGLE),np.cos(2*ANGLE)):
        projected=V.T@(np.r_[0.,weights]*LOW)
        assert abs(sum(projected[1:-1]**2)-pair_weight)<1e-13 and abs(projected[-1])<1e-13
    rows=[drive(h,ch) for h in (.02,.5,2.) for ch in ("C","S")]
    return dict(grid=[48,48],dimensionless_spacing=A,node_mass=1,field_width=TAU,
                equilibrium_levels=E.tolist(),pure_dark_line=DELTA-E[0],dark_weight_per_site=pair_weight,
                linear_response_work_per_squared_height=4*pair_weight*math.sin((DELTA-E[0])*TAU/2)**2/(DELTA-E[0]),
                rows=rows)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=1e-7,abs_tol=5e-11),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    out=HERE/"independent_results.json"
    result=calculate()
    if parser.parse_args().check:
        compare(result,json.loads(out.read_text(encoding="utf8")))
        print("3582 finite striped source, dark absorption, exact inversion force and source work verified")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
