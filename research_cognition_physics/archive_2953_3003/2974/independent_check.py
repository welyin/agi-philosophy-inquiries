"""Spin-sector trace in a charge-diagonal basis. Finite differences use actual hinge angles."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
X0=1.34380715029048
Q=np.diag([-1.,0,1.])
H=np.array([[1.,-math.sqrt(2)*.1,0],[-math.sqrt(2)*.1,0,-math.sqrt(2)*.1],
            [0,-math.sqrt(2)*.1,1.]])
SECTORS=list(itertools.product([0,1],repeat=3)) # 1 = singlet block


def W(x,z):
    force=0.;pot=0.
    for i,j in itertools.product([-1,1],repeat=2):
        dz=z+(j-i)/4
        rad=math.hypot(x,dz)
        force+=40*i*j*x/rad**3
        pot+=40*i*j/rad
    return pot,force


def kron(entries):
    out=np.array([[1.]])
    for e in entries:
        out=np.kron(out,e)
    return out


def make_terms():
    ans=[]
    for flags in SECTORS:
        ident=[np.eye(3 if s else 1) for s in flags]
        local=[H if s else np.eye(1)*0 for s in flags]
        charge=[Q if s else np.eye(1)*0 for s in flags]
        bare=sum(kron([local[i] if i==s else ident[i] for i in range(3)]) for s in range(3))
        edges=[kron([charge[i] if i in pair else ident[i] for i in range(3)])
               for pair in [(0,1),(0,2),(1,2)]]
        ans.append((3**(3-sum(flags)),bare,edges))
    assert sum(m*len(h) for m,h,op in ans)==216
    return ans


TERMS=make_terms()


def evaluate(r,x,T,active=True):
    w,force_scale=W(x,1)
    arm=W(r,.5)[0] if active else 0.
    sums=[]
    for multi,h,(ab,ac,bc) in TERMS:
        e,v=np.linalg.eigh(h+w*ab+arm*(ac+bc))
        weights=np.exp(-e/T)
        Z=multi*weights.sum()
        expectation=float(weights@np.diag(v.T@ab@v)/weights.sum())
        U=float(weights@e/weights.sum())
        sums.append([Z,expectation,U])
    Z,mean,u=np.asarray(sums).T
    prob=Z/Z.sum()
    ener=prob@u
    free=-T*math.log(sum(Z))
    # Condition on C in the inactive triplet. The orbital charge of C vanishes identically.
    mask=np.array([not triple[-1] for triple in SECTORS])
    frozenC=np.sum(Z[mask]*mean[mask])/np.sum(Z[mask])
    return free,ener,(ener-free)/T,float(force_scale*(prob@mean)),prob,mean,float(force_scale*frozenC)


def station(r,T):
    a=2*math.asin(X0/(2*r))
    step=2e-4
    def L(theta):
        return evaluate(r,2*r*math.sin(theta/2),T)[0]
    d=(L(a-2*step)-8*L(a-step)+8*L(a+step)-L(a+2*step))/(12*step)
    pot,eff=W(X0,1)
    f,U,S,F,probs,means,passive=evaluate(r,X0,T)
    tau=F*r*math.cos(a/2)
    assert abs(d+tau)<2e-10
    assert abs(passive)<3e-13
    # Strict spin mixture reweighting; compare thermally isolated sector fractions previously set at .7.
    fixed=evaluate(r,X0,.7)[4]
    spectator_force=float(eff*fixed@means)
    # C has two stationary charged paths. Single-leaf partition function and mean.
    l,v=np.linalg.eigh(H+W(r,.5)[0]*Q)
    w=np.exp(-l/T)
    qtr=np.sum(np.diag(v.T@Q@v)*w)
    positive=2*math.exp(-1/T+f/T)*qtr**2
    assert 0<positive<=F/eff+3e-13
    return {"canonical_force":F,"from_angle_finite_diff":-d,"angle_torque":tau,
            "C_triplet_force":passive,"thermal_sector_weights_frozen_at_0p7_force":spectator_force,
            "probability_all_three_singlets":probs[-1],"charge_correlation":F/eff,
            "strict_correlation_lower_bound":positive}


def cycle(r,on):
    hi,lo=.7,.4
    dx=.025
    corners=[(X0-dx,hi),(X0+dx,hi),(X0+dx,lo),(X0-dx,lo)]
    states=[evaluate(r,x,T,on)[:3] for x,T in corners]
    heat=[];work=[]
    for i,(u,v) in enumerate(zip(states,states[1:]+states[:1])):
        if i%2: w=0.;q=v[1]-u[1]
        else: w=u[0]-v[0];q=corners[i][1]*(v[2]-u[2])
        heat.append(q);work.append(w)
    assert abs(sum(heat)-sum(work))<3e-14
    return sum(work),heat


def calc():
    result={}
    for r in [1.8,2.3]:
        rows={str(t):station(r,t) for t in [.18,.4,.7,1.]}
        arm=W(r,.5)[0]
        highT=evaluate(r,X0,500.)[3]/W(X0,1)[1]
        ratio=highT*500**2/(arm**2/27)
        assert abs(ratio-1)<.01
        w,q=cycle(r,True);wref,_=cycle(r,False)
        hot=q[0]+q[3]; cold=q[1]+q[2]
        reservoir_entropy=-hot/.7-cold/.4
        assert reservoir_entropy>0 and cold<0<hot and w<0
        result[str(r)]={"arm":arm,"thermal_states":rows,"cycle_heats":q,
                        "hot_heat_into_device":hot,"cold_heat_into_device":cold,
                        "reservoir_entropy_gain":reservoir_entropy,
                        "cycle_work":w,"cycle_work_reference":wref,
                        "cycle_work_difference":w-wref,"T500_leading_coefficient_ratio":ratio}
    return result


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    else: np.testing.assert_allclose(a,b,rtol=1e-8,atol=2e-11)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--check",action="store_true")
    args=ap.parse_args();path=HERE/"independent_results.json";r=calc()
    if args.check:
        compare(r,json.loads(path.read_text(encoding="utf8")));print("2974 spin-sector, hinge derivative, thermal restriction and cycle OK")
    else:path.write_text(json.dumps(r,indent=2)+"\n",encoding="utf8")
