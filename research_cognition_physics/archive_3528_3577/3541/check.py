"""Spin-independent two-path motion, parked spin exchange and finite quantum spring mechanics."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np

HERE=Path(__file__).resolve().parent


def swap(n,i):
    dim=2**(n+1)
    result=np.zeros((dim,dim))
    for k in range(dim):
        b=list(format(k,"0"+str(n+1)+"b"))
        b[0],b[i]=b[i],b[0]
        result[int("".join(b),2),k]=1.
    return result


def reduced(n,k,p):
    sigma=(k+n)/2
    chi=sigma/n
    # Even/odd dock orbitals, two bright coordinates in each; inert columns harmless at |chi|=1.
    a=np.diag([0.,0.]+[p["detuning"]]*4)
    v=-p["g"]*math.sqrt(n)
    a[0,2]=a[2,0]=v
    a[1,4]=a[4,1]=v*chi
    a[1,5]=a[5,1]=v*math.sqrt(max(0.,1-chi**2))
    a[2,4]=a[4,2]=a[3,5]=a[5,3]=p["h"]
    return a


def full_check(n,p,labels):
    d=2**(n+1)
    eye=np.eye(d)
    swaps=[swap(n,i+1) for i in range(n)]
    k0=sum(2*v-eye for v in swaps)
    eig,vec=np.linalg.eigh(k0)
    h=np.zeros(((2+2*n)*d,(2+2*n)*d))
    def block(i):
        return slice(i*d,(i+1)*d)
    for i,v in enumerate(swaps):
        for l,s in enumerate((1,-1)):
            mid=block(2+2*i+l)
            h[mid,mid]=p["detuning"]*eye+s*p["h"]*v
            for end,sign in [(0,1),(1,s)]:
                h[block(end),mid]=h[mid,block(end)]=-p["g"]*sign*eye/math.sqrt(2)
    z=.71+.23j
    gfull=np.linalg.inv(z*np.eye(len(h))-h)
    residual=0.
    for label in labels:
        sub=vec[:,np.isclose(eig,label)]
        raw=np.linalg.inv(z*np.eye(6)-reduced(n,label,p))
        for e,f in [(0,0),(0,1),(1,1)]:
            diff=gfull[block(e),block(f)]@sub-raw[e,f]*sub
            residual=max(residual,float(np.max(abs(diff))))
    assert residual<5e-13
    return residual


def run(n,k,p,cut,phase=1j):
    mass,ks,k0=p["mass"],p["spring"],p["anchor"]
    w=math.sqrt((ks+k0)/mass)
    lowering=np.diag(np.sqrt(np.arange(1,cut)),1)
    q=(lowering+lowering.T)/math.sqrt(2*mass*w)
    momentum=1j*(lowering.T-lowering)*math.sqrt(mass*w/2)
    number=np.arange(cut)+.5
    bare_osc=np.diag(w*number)
    # H_support = (p^2/2M+k0 Q^2/2) represented by H_osc-(ks/2) Q^2.
    qsq=q@q
    qsq[-1,-1]+=cut/(2*mass*w)
    support=bare_osc-ks*qsq/2
    x=np.diag(np.array([-.5,.5,0,0,0,0])*p["endpoint_distance"])
    arm=reduced(n,k,p)
    ident=np.eye(6)
    full=np.kron(arm+ks*(x@x)/2,np.eye(cut))+np.kron(ident,bare_osc)-ks*np.kron(x,q)
    values,modes=np.linalg.eigh(full)
    init=np.zeros(6*cut,complex)
    init[0],init[cut]=1,phase
    init/=np.linalg.norm(init)
    spec=modes.T@init
    energy0=np.dot(abs(spec)**2,values)
    def evolved(t):
        return (modes@(np.exp(-1j*t*values)*spec)).reshape(6,cut)
    def value(state,geom,osc):
        return float(np.vdot(state,geom@state@osc.T).real)
    unit=np.eye(cut)
    initial_support=support[0,0]
    rows=[]
    endpoints=[]
    node,weights=np.polynomial.legendre.leggauss(40)
    for t in p["times"]:
        state=evolved(t)
        xpos=value(state,x,unit)
        qpos=value(state,ident,q)
        mom=value(state,ident,momentum)
        es=value(state,ident,support)-initial_support
        ec=ks*(value(state,x@x,unit)+value(state,ident,qsq)-2*value(state,x,q))/2
        ea=value(state,arm,unit)
        assert abs(es+initial_support+ec+ea-energy0)<5e-12
        spring_imp=0.
        anchor_imp=0.
        for ti,wt in zip((node+1)*t/2,weights*t/2):
            st=evolved(ti)
            qval=value(st,ident,q)
            spring_imp+=wt*ks*(value(st,x,unit)-qval)
            anchor_imp-=wt*k0*qval
        assert abs(spring_imp+anchor_imp-mom)<1e-8
        endpoints.append(state[:2].copy())
        rows.append(dict(t=t,X=xpos,Q=qpos,momentum=mom,force_from_cursor=ks*(xpos-qpos),
                         impulse_from_cursor=spring_imp,impulse_from_anchor=anchor_imp,
                         support_energy_gain=es,arm_energy=ea,spring_energy=ec,
                         at_endpoints=float(np.sum(abs(state[:2])**2))))
    return rows,endpoints


def calc(p):
    cut1,cut2=p["oscillator_cutoffs"]
    output=[]
    ends={}
    for n,k in p["samples"]:
        rows,amplitudes=run(n,k,p,cut2)
        small,_=run(n,k,p,cut1)
        diff=max(abs(a[t]-b[t]) for a,b in zip(rows,small) for t in a)
        assert diff<8e-8
        sigma=(n+k)/2
        standard=p["endpoint_distance"]*p["g"]**2*p["h"]*sigma/6
        ends[n,k]=amplitudes
        output.append(dict(n=n,K=k,swap_sum=sigma,X_cubic=standard,
                           P_quartic=p["spring"]*standard/4,cutoff_max_difference=diff,rows=rows))
    opposite,_=run(3,1,p,cut2,phase=-1j)
    for a,b in zip(opposite,output[0]["rows"]):
        assert abs(a["X"]+b["X"])<3e-12 and abs(a["momentum"]+b["momentum"])<3e-12
    a,b=ends[(3,1)],ends[(3,-5)]
    bell=[]
    for t,x,y in zip(p["times"],a,b):
        prob=(np.vdot(x,x).real+np.vdot(y,y).real)/2
        cross=np.vdot(y,x)
        bell.append(dict(t=t,herald_end=prob,conditional_Ramsey_visibility=abs(cross)/prob,
                         phase=float(np.angle(cross)),fixed_phase_Bell_fidelity=(1+cross.real/prob)/2))
    return dict(full_dock_resolvent_errors=[full_check(n,p,[k for a,k in p["samples"] if a==n])
                                           for n in (2,3)],branches=output,Bell_cross_sector=bell)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        for x,y in zip(a,b,strict=True):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=5e-9,abs_tol=4e-11),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    val=calc(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    path=HERE/"results.json"
    if parser.parse_args().check:
        compare(val,json.loads(path.read_text(encoding="utf8")))
        print("3541 exact dock transport, finite spring recoil, energy and partner tests passed")
    else:
        path.write_text(json.dumps(val,indent=2)+"\n",encoding="utf8")
