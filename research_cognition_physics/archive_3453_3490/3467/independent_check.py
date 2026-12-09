"""Finite-lock static and dynamic response from exact two-site Hilbert space and one-magnon algebra."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

BASE=Path(__file__).resolve().parent


def lock(n,t,delta):
    v=np.array([-t*n,1.])
    return delta*np.outer(v,v)


def hamiltonian(left,right,t,delta,j):
    swap=np.eye(4)[[0,2,1,3]]
    return np.kron(lock(left,t,delta),np.eye(2))+np.kron(np.eye(2),lock(right,t,delta))+j*(np.eye(4)-swap)


def stroke(n,t,delta,j,d,hold):
    init=np.array([1,t*n])/math.sqrt(1+(t*n)**2)
    psi=np.kron(init,init)
    start=hamiltonian(n,n,t,delta,j)
    center=math.sqrt(n*n-d*d/4)
    step=hamiltonian(center+d/2,center-d/2,t,delta,j)
    ev,vec=np.linalg.eigh(step)
    final=vec@(np.exp(-1j*hold*ev)*(vec.T@psi))
    return dict(step=d,hold=hold,quasistatic_work=ev[0],sudden_step_work=psi@step@psi,
                cycle_work=np.vdot(final,start@final).real,
                residual_excited_probability=1-abs(np.vdot(psi,final))**2)


def run():
    z,zp,t=2.22143903226,.22681587538,math.sqrt(3)
    need=2*z+zp
    j=need*(1+t*t)**2/(2*t*t)
    delta=j
    n=1.
    gap=delta*(1+t*t*n*n)
    angle_prime=t/(1+t*t*n*n)
    e=gap+2*j
    hold=math.pi/e
    static=j*angle_prime**2*gap/e
    sudden=gap*angle_prime**2/2
    cyclic=2*gap**2*angle_prime**2/e
    rows=[stroke(n,t,delta,j,d,hold) for d in (.1,.01,.002)]
    for key,target in (("quasistatic_work",static),("sudden_step_work",sudden),("cycle_work",cyclic)):
        a,b=[v[key]/v["step"]**2 for v in rows[-2:]]
        assert abs((25*b-a)/24-target)<8e-8
    wave=[]
    for length in (8,16,64):
        lap=4*math.sin(math.pi/length)**2
        exc=gap+j*lap
        fraction=gap/exc
        wave.append(dict(length=length,laplacian=lap,excited_energy=exc,lock_stiffness_fraction=fraction,
                         finite_stiffness=2*j*angle_prime**2*fraction,
                         finite_lock_logarithmic_slope=-4*t*t/(1+t*t)+(1-fraction)*2*t*t/(1+t*t)))
    clock=[]
    for value in (.8,1.,1.2):
        clock.append(dict(clock=value,uniform_flip_energy=delta*(1+t*t*value**2),
                          frequency_ratio_to_reference=(1+t*t*value**2)/(1+t*t)))
    return dict(original_z=z,original_derivative=zp,exchange=j,lock_strength=delta,
                long_wave_stiffness=need,tuned_total_stiffness=z+need,
                calibrated_endpoint_matrix_element=delta*t,
                two_site=dict(antisymmetric_line=e,holding_time=hold,analytic_static_coefficient=static,
                              analytic_sudden_coefficient=sudden,analytic_cycle_coefficient=cyclic,
                              static_fraction_of_infinite_lock=gap/e,strokes=rows),
                long_waves=wave,clocks=clock)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for p,q in zip(a,b): compare(p,q)
    else: assert math.isclose(a,b,rel_tol=2e-8,abs_tol=2e-12),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=run()
    path=BASE/"independent_results.json"
    if args.check:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("PASS 3467 independent")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
