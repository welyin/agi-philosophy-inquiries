"""Rebuild the whole three-cell Gauss space; compare a dipole sum, a contact count and work."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
L,ELECTRIC,MAGNETIC,HOP=3,1.1,.8,.35
U_END,F_END=.30,.060


def physical_labels():
    states=[]
    for p,m in itertools.product(range(L+1),repeat=2):
        charge=np.arange(L+1)
        density=(charge==p).astype(int)-(charge==m).astype(int)
        for bottom in itertools.product((-1,0,1),repeat=L):
            vertical=-np.diff(np.array((0,)+bottom+(0,)))
            top_with_boundary=np.cumsum(vertical+density)
            assert int(top_with_boundary[-1])==0
            top=tuple(top_with_boundary[:-1])
            states.append((p,m,top,bottom,tuple(vertical)))
    assert len(set(states))==432
    return states


def assemble():
    states=physical_labels()
    index={row:i for i,row in enumerate(states)}
    D=np.array([p-m for p,m,*_ in states],dtype=float)
    C=np.array([float(p==m) for p,m,*_ in states])
    H=np.zeros((len(states),len(states)))
    for i,(p,m,top,bottom,vert) in enumerate(states):
        H[i,i]=ELECTRIC/4*sum(x*x for x in (*top,*bottom,*vert))+L*MAGNETIC+4*HOP
        for s in range(L):
            if bottom[s]<1:
                tp,bm,vr=list(top),list(bottom),list(vert)
                tp[s]-=1; bm[s]+=1; vr[s]-=1; vr[s+1]+=1
                j=index[(p,m,tuple(tp),tuple(bm),tuple(vr))]
                H[i,j]=H[j,i]=-MAGNETIC/2
        if p<L:
            tp=list(top); tp[p]-=1
            j=index[(p+1,m,tuple(tp),bottom,vert)]
            H[i,j]=H[j,i]=-HOP
        if m<L:
            tp=list(top); tp[m]+=1
            j=index[(p,m+1,tuple(tp),bottom,vert)]
            H[i,j]=H[j,i]=-HOP
    return H,D,C


def equilibrium(H,D,C,u,F,extra=0.):
    h=H.copy()
    h.flat[::len(h)+1]+=u*C*(1+extra*F*F)-F*D
    return np.linalg.eigh(h)


def observables(H,D,C,u,F,extra=0.):
    es,v=equilibrium(H,D,C,u,F,extra)
    ground=v[:,0]
    return float(es[0]),float(ground**2@C),float(ground**2@D)


def mixed(H,D,C):
    energy,basis=equilibrium(H,D,C,0.,0.)
    g,ex=basis[:,0],basis[:,1:]
    gaps=energy[1:]-energy[0]
    assert min(gaps)>.20
    d_trans=ex.T@(D*g)
    c_trans=ex.T@(C*g)
    x=ex@(d_trans/gaps)
    ground_u=-ex@(c_trans/gaps)
    c0=g**2@C
    alpha=2*np.sum(d_trans**2/gaps)
    derivative=4*np.dot(ground_u,D*x)-2*np.dot(x,(C-c0)*x)
    parts={}
    for f in (.002,.001,.0005):
        cp=observables(H,D,C,0.,f)[1]
        cm=observables(H,D,C,0.,-f)[1]
        parts[str(f)]=float(-(cp+cm-2*c0)/f**2)
    assert abs(parts["0.0005"]-derivative)<5e-5
    return {"ground_energy":float(energy[0]),"ground_contact_count":float(c0),
            "ground_alpha":float(alpha),"dalpha_du":float(derivative),
            "minus_second_field_derivative_of_contact":parts,"one_step_gap_floor":float(min(gaps))}


def finite(H,D,C):
    count=80
    steps=np.linspace(0.,U_END,count+1)
    c0=[]; c1=[]
    end={}
    for i,u in enumerate(steps):
        e0,z,_=observables(H,D,C,u,0.)
        e1,f,_=observables(H,D,C,u,F_END)
        c0.append(z); c1.append(f)
        if i in (0,count):
            end[str(i)]={"E_at_F0":e0,"E_at_F1":e1,"C_at_F0":z,"C_at_F1":f}
    c0=np.array(c0)
    c1=np.array(c1)
    assert max(np.diff(c0))<0 and max(np.diff(c1))<0
    du=steps[1]
    lo=du*np.sum(c1[1:]-c0[:-1])
    hi=du*np.sum(c1[:-1]-c0[1:])
    work=(end[str(count)]["E_at_F1"]-end[str(count)]["E_at_F0"]
          -end["0"]["E_at_F1"]+end["0"]["E_at_F0"])
    assert lo<work<hi
    lam=.75
    e_changed,z_changed,_=observables(H,D,C,U_END,F_END,lam)
    return {"steps":count,"endpoints_energies_excluding_applied_field_background":end,
            "lower_and_upper_from_contact_counts":[float(lo),float(hi)],"cross_work_direct":float(work),
            "if_each_count_halfwidth_0.0003_extra_work_halfwidth":2*U_END*.0003,
            "cross_control_lambda":lam,"extra_cross_work":e_changed-end[str(count)]["E_at_F1"],
            "raw_contact_at_extra_control_corner":z_changed}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,atol=8e-8,rtol=1e-9)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args=cli.parse_args()
    H,D,C=assemble()
    result={"derivatives_at_zero":mixed(H,D,C),"finite_cross_work":finite(H,D,C)}
    target=HERE/"independent_results.json"
    if args.write:
        with target.open("w",encoding="utf-8") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        compare(result,json.loads(target.read_bytes()))
        print("3020 independent: full Gauss basis, spectral derivative, contact curvature and bounded finite work verified")
