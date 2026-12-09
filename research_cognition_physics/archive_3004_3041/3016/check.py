"""Reconstruct the zero-charge plaquette; compare held-out ion measurements."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def build(x, mass, hopping):
    states=[(z,e) for z in itertools.product([-1,1],repeat=4) if sum(z)==0
            for e in [-1,0,1]]
    where={v:i for i,v in enumerate(states)}
    k1,k2,p=[np.zeros((18,18)) for _ in range(3)]
    e3,e4,number=[np.zeros(18) for _ in range(3)]
    for i,(z,e) in enumerate(states):
        z1,z2,z3,z4=z
        staggered=(z1-z2+z3-z4)/2
        number[i]=.5+staggered/4
        e3[i]=(z1*z4-4*e*z1+2*e*z2-2*e*z4)/(4*x)
        e4[i]=mass*staggered+(8*e*e-4*e+z1-z2+3)/(4*x)
        if e<1:
            j=where[(z,e+1)]
            p[i,j]=p[j,i]=.5
        for target,up,down,de,sign in [(k1,0,1,1,1),(k1,3,2,0,-1),
                                        (k2,1,2,0,1),(k2,0,3,0,-1)]:
            if z[up]==-1 and z[down]==1 and abs(e+de)<=1:
                zz=list(z)
                zz[up],zz[down]=1,-1
                j=where[(tuple(zz),e+de)]
                target[i,j]=target[j,i]=sign*hopping
    parts=[k1,k2,np.diag(e3),np.diag(e4),-x*p]
    initial=np.eye(18)[where[((-1,1,-1,1),0)]]
    return parts,p,number,initial


def ground(x, m, omega):
    terms,plaq,_,_=build(x,m,omega)
    e,u=np.linalg.eigh(sum(terms))
    return float(e[0]),float(u[:,0]@plaq@u[:,0])


def pure(x):
    return x*x/math.sqrt(4+2*x**4)


def dynamics(x,m,omega):
    term,p,n,initial=build(x,m,omega)
    def unitary(t,dec):
        w,v=dec
        return (v*np.exp(-1j*t*w))@v.conj().T
    full=np.linalg.eigh(sum(term))
    partial=[np.linalg.eigh(mat) for mat in term]
    def run(t,steps):
        if steps==0:
            state=unitary(t,full)@initial
        else:
            propagator=np.eye(18)
            for dec in partial:
                propagator=unitary(t/steps,dec)@propagator
            state=np.linalg.matrix_power(propagator,steps)@initial
        return float(np.abs(state)**2@n),float(np.vdot(state,p@state).real)
    return run


def fit_endpoints(theory, rows, widths):
    y0,y1=rows[0],rows[-1]
    predictions=[]
    for ix,(q,row) in enumerate(zip(theory[1:-1],rows[1:-1]),1):
        t=(q-theory[0])/(theory[-1]-theory[0])
        assert 0<=t<=1
        pred=(1-t)*y0[4]+t*y1[4]
        lo=pred+widths*((1-t)*y0[6]+t*y1[6])
        hi=pred+widths*((1-t)*y0[5]+t*y1[5])
        obslo,obshi=row[4]+widths*row[6],row[4]+widths*row[5]
        predictions.append({"x":row[0],"prediction":pred,"observation":row[4],
                            "prediction_box":[lo,hi],"observation_box":[obslo,obshi],
                            "disjoint_by":max(0,obslo-hi,lo-obshi)})
    return predictions


def joint_gain(theory,rows,scale):
    lows=[r[4]+scale*r[6] for r in rows]
    highs=[r[4]+scale*r[5] for r in rows]
    lower,upper = (0,None),(float("inf"),None)
    for i,j in itertools.combinations(range(len(rows)),2):
        gap=theory[j]-theory[i]
        assert gap>0
        candidate_lo=(lows[j]-highs[i])/gap
        candidate_hi=(highs[j]-lows[i])/gap
        if candidate_lo>lower[0]:lower=(candidate_lo,[i,j])
        if candidate_hi<upper[0]:upper=(candidate_hi,[i,j])
    return lower,upper


def minimum_joint_width(theory,rows):
    lo,hi=0.,8.
    for _ in range(64):
        mid=(lo+hi)/2
        a,b=joint_gain(theory,rows,mid)
        if a[0]<=b[0]:hi=mid
        else:lo=mid
    a,b=joint_gain(theory,rows,hi)
    return {"minimum_common_error_width":hi,"gain_at_contact":(a[0]+b[0])/2,
            "limiting_row_pairs":[a[1],b[1]]}


def calculate(cfg):
    f=cfg["files"]
    s=cfg["settings"]
    m,o=s["m"],s["Omega"]
    static=f["part_phys_obc.csv"]["rows"]
    assert s["training_static_row_indices"]==[0,len(static)-1]
    for x,e,p in f["part_phys_obc_exact.csv"]["rows"]:
        assert np.allclose(ground(x,m,o),(e,p),atol=2e-10)
    xdyn=s["dynamic_g_inverse_squared"]
    run=dynamics(xdyn,m,o)
    exact_error=max(abs(pred-obs) for t,n,p in f["part_phys_obc_time_evolution_exact.csv"]["rows"]
                    for pred,obs in zip(run(t,0),(n,p)))
    ideal_data=[]
    for t,n1,n10,p1,p10 in f["part_phys_obc_time_evolution_simulation.csv"]["rows"]:
        ideal_data.append([t,*np.subtract(run(t,1),(n1,p1)),*np.subtract(run(t,10),(n10,p10))])
    assert exact_error<1e-10
    assert max(abs(v) for row in ideal_data for v in row[1:]) < 1e-10
    theories={"with_matter":[ground(row[0],m,o)[1] for row in static],
              "without_matter":[pure(row[0]) for row in static]}
    static_tests={name:{str(w):fit_endpoints(ys,static,w) for w in (1,2)} for name,ys in theories.items()}
    dynamic=[]
    for t,p,phi,plo,n,nhi,nlo in f["part_phys_obc_time_evolution.csv"]["rows"]:
        rec={"t":t,"data_n_p":[n,p],"reported_minus_plus_n_p":[[nlo,nhi],[plo,phi]]}
        for name,steps in [("continuous",0),("one_step",1),("ten_steps",10)]:
            pred=run(t,steps)
            z=[(a-b)/(up if a>b else -dn) for a,b,up,dn in zip(pred,(n,p),(nhi,phi),(nlo,plo))]
            rec[name]={"n_p":pred,"signed_residual_in_reported_widths":z}
        # If the value outside the retained sector is unconstrained except by the
        # qutrit plaquette spectrum, this is a sharp worst-case acceptance threshold.
        upper_retained=p+2*phi
        target_plaq=rec["continuous"]["n_p"][1]
        ceiling=1/math.sqrt(2)
        rec["acceptance_to_exclude_unconditioned_exact_from_above"] = (
            (ceiling-target_plaq)/(ceiling-upper_retained)
            if upper_retained<target_plaq<ceiling else None)
        dynamic.append(rec)
    joint={k:minimum_joint_width(ys,static) for k,ys in theories.items()}
    assert joint["with_matter"]["minimum_common_error_width"] < 1
    assert 1 < joint["without_matter"]["minimum_common_error_width"] < 2
    assert .8315 < dynamic[4]["acceptance_to_exclude_unconditioned_exact_from_above"] < .8317
    return {"static":static_tests,"ideal_static_curves":theories,"joint_affine_diagnostic":joint,"dynamic":dynamic,
            "check_against_author_points":{"max_continuous_absolute_difference":exact_error,
                                          "one_and_ten_step_differences_by_time":ideal_data}}


def close(a,b):
    if a is None or b is None:
        return a is b
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result=json.loads(json.dumps(calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))))
    path=HERE/"results.json"
    if args.write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    elif not close(result,json.loads(path.read_text(encoding="utf8"))):
        raise SystemExit("source data / numerical results changed")
    print("3016: ion holdouts and finite Hamiltonian checks passed")
