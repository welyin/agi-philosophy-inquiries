"""Induced mechanical response of the screened ring and Pauli-blockable band."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def inertia(lines, w):
    return sum(2*weight/(gap*(gap**2-w**2)) for gap,weight in lines)


def response_lines(k,m,md,v,blocked):
    electric=[]
    fermion=[]
    for n in range(3):
        W=math.hypot(n*k,m)
        electric.append((2*W,m**4/W**2*(.5 if n==0 else 1)))
        if n:
            p=v*n*k
            E=math.hypot(md,p)
            active=1 if blocked and n==1 else 2
            fermion.append((2*E,active*(md*p/E)**2))
    return electric,fermion


def force_period(p,m,w,amp,N):
    # Sea-minus-blocked leaves exactly one filled lower spinor at +k.
    T=2*math.pi/w
    dt=T/N
    E=math.hypot(m,p)
    angle=math.atan2(p,m)/2
    a,b=-math.sin(angle)+0j,math.cos(angle)+0j
    q=0.
    for j in range(N):
        cw=math.cos(2*math.pi*(j+.5)/N)
        t=p*math.exp(-amp*(1-cw))
        level=math.hypot(m,t)
        c=math.cos(level*dt/2)
        f=-1j*math.sin(level*dt/2)/level
        a,b=c*a+f*(m*a+t*b),c*b+f*(t*a-m*b)
        force=-2*t*(a.conjugate()*b).real
        quasistatic=t*t/level
        q+=(force-quasistatic)*cw
        a,b=c*a+f*(m*a+t*b),c*b+f*(t*a-m*b)
    assert abs(abs(a)**2+abs(b)**2-1)<1e-11
    harmonic=2*q/N
    real_exc=abs(math.cos(angle)*a+math.sin(angle)*b)**2
    # Uniform midpoint/Trotter and quadrature error for this one specified pulse.
    max_p=p*math.exp(2*abs(amp))
    H=math.hypot(m,max_p)
    sd=abs(amp)*w
    sdd=abs(amp)*w*w
    H1=max_p*sd
    H2=max_p*(sd*sd+sdd)
    local_l1=H1*dt**2/4
    accumulated=N*(dt**3*(H2/24+H*H1/6)+.5*local_l1**2*math.exp(local_l1))
    mid_state=accumulated+H1*dt**2/8
    # F=dH/ds minus dE_-/ds; the latter has |d/ds|<=2*p and |d2/ds2|<=8*p.
    Q0=2*max_p
    Q1=max_p*(3*sd+2*H)
    Q2=max_p*(9*sd**2+3*sdd+4*H*sd+2*H1+4*H**2)
    harmonic_error=4*max_p*mid_state+dt**2*(Q2+2*w*Q1+w*w*Q0)/12
    return dict(inertia_ticket=harmonic/(amp*w*w),nonstatic_force_harmonic=harmonic,
                residual_excitation=real_exc,cycle_work=2*E*real_exc,
                numeric_inertia_bound=harmonic_error/(abs(amp)*w*w))


def free_susceptibility(old,c,prior,blocked,cap,n,wlist):
    labs,A,B,C,linear=old.material(c,prior,cap,blocked)
    k=2*math.pi/prior["ring_length"]
    Omega=2*math.hypot(k,prior["nominal_mass"])
    d=prior["shape_zero_point"]
    em,ep,mech=old.shapes(n,Omega,d,linear)
    ident=np.eye(len(labs))
    H=np.kron(A,em)+np.kron(B,ep)+np.kron(C,np.eye(n))+np.kron(ident,mech)
    e,V=np.linalg.eigh(H)
    s1=d*np.diag(np.sqrt(np.arange(1,n)),1)
    s=s1+s1.T
    column=(V[:,0].reshape(len(labs),n)@s).ravel()
    W=abs(V[:,1:].T@column)**2
    gaps=e[1:]-e[0]
    assert min(gaps)>max(wlist)
    static=sum(2*W/gaps)
    block=[]
    for w in wlist:
        chi=sum(2*W*gaps/(gaps**2-w**2))
        eff=sum(2*W/(gaps*(gaps**2-w**2)))/(static*chi)
        block.append(dict(inverse_position_susceptibility=float(1/chi),effective_I=float(eff)))
    return dict(static_inverse_position_susceptibility=float(1/static),
                mean_s=float(V[:,0]@column),lowest_sector_gap=float(gaps[0]),frequencies=block)


def compute(cfg):
    spec=importlib.util.spec_from_file_location("oldring",HERE/cfg["old_dirac_code"])
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    c=json.loads((HERE/cfg["old_dirac_model"]).read_bytes())
    prior=json.loads((HERE.parent/"3026"/c["parent"]).read_bytes())
    k=2*math.pi/prior["ring_length"]
    m,md,v=prior["nominal_mass"],c["dirac_mass"],c["dirac_velocity"]
    p=v*k
    gap=2*math.hypot(md,p)
    wlist=[gap/d for d in cfg["frequency_divisors_of_target_gap"]]
    amp=cfg["stroke_amplitude"]
    rows=[]
    for w in [0.,*wlist]:
        e,f=response_lines(k,m,md,v,False)
        _,fb=response_lines(k,m,md,v,True)
        row=dict(frequency=w,electric=inertia(e,w),fermion_sea=inertia(f,w),
                 fermion_blocked=inertia(fb,w),loading_difference=inertia(f,w)-inertia(fb,w))
        if w:
            cases=[force_period(p,md,w,sign*amp,cfg["one_period_steps"]) for sign in (1,-1)]
            row["finite_amplitudes"]=cases
            row["finite_mean"]=(cases[0]["inertia_ticket"]+cases[1]["inertia_ticket"])/2
            row["finite_numeric_bound"]=max(r["numeric_inertia_bound"] for r in cases)
            assert abs(row["finite_mean"]-row["loading_difference"])<.0001
        rows.append(row)
    free={}
    for cap,n in zip(c["pair_cutoffs"],c["support_cutoffs"]):
        sa,bl=[free_susceptibility(old,c,prior,b,cap,n,wlist) for b in (False,True)]
        delta=[x["effective_I"]-y["effective_I"] for x,y in zip(sa["frequencies"],bl["frequencies"])]
        free[str(cap)]=dict(sea=sa,blocked=bl,delta=delta)
    convergence=max(abs(x-y) for x,y in zip(free["3"]["delta"],free["4"]["delta"]))
    assert convergence<.0001
    residual=rows[2]["finite_mean"]-rows[1]["finite_mean"]
    certified=residual-rows[1]["finite_numeric_bound"]-rows[2]["finite_numeric_bound"]
    assert certified>2*cfg["operational_inertia_halfwidth_per_frequency"]
    E=gap/2
    return dict(ports=rows,locked_static_stiffness_difference=-p*p/E-(p*md)**2/E**3,
                finite_holdout_minus_constant_inertia=residual,
                finite_difference_after_numerics=certified,free_support=free,free_mesh_difference=convergence,
                I_bare=1/(4*math.hypot(m,k)*prior["shape_zero_point"]**2))


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            verify(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            verify(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    opts=ap.add_mutually_exclusive_group(required=True)
    opts.add_argument("--check",action="store_true")
    opts.add_argument("--write",action="store_true")
    args=ap.parse_args()
    result=compute(json.loads((HERE/"inputs.json").read_bytes()))
    saved=HERE/"results.json"
    if args.write:
        with saved.open("x",encoding="utf8") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        verify(result,json.loads(saved.read_bytes()))
        print("3030: common support, two force windows, Pauli inertia difference and mobile response verified")
